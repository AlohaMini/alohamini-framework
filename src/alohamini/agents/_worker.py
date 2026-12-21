"""Persistent code cells. The controller and the worker only exchange JSON."""

import ast
import base64
import io
import json
import math
import signal
import socket
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

# -I ignores PYTHONPATH and the script directory. Import the exact package
# of the controller even when it was launched from a source checkout.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alohamini.agents._cell_robot import ERRORS, Result, Robot, RobotError, cell_help, feedback
from alohamini.agents.cells import _MESSAGE_LIMIT
from alohamini.agents.sandbox import confine


class CellTimeout(BaseException):
    """The code exceeded its CPU budget."""


class _Output(io.StringIO):
    """Bound memory during execution, even for millions of tiny writes."""

    def write(self, value):
        available = 16_000 - self.tell()
        if available > 0:
            super().write(value[:available])
        return len(value)


def _convert(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("Tool arguments must be JSON values")


def _send(channel, message):
    raw = (json.dumps(message, default=_convert, allow_nan=False) + "\n").encode()
    if len(raw) > _MESSAGE_LIMIT:
        raise ValueError("Cell request exceeds the message limit")
    channel.sendall(raw)


def _call(channel, stream, name, *args, **kwargs):
    # Keep the stream synchronized if the CPU timer fires during computation.
    remaining, _ = signal.setitimer(signal.ITIMER_PROF, 0)
    try:
        _send(channel, {"call": name, "args": args, "kwargs": kwargs})
        response = json.loads(stream.readline(), object_hook=Result)
    finally:
        if remaining:
            signal.setitimer(signal.ITIMER_PROF, remaining)
    if "error" in response:
        raise ERRORS.get(response.get("error_type"), RobotError)(response.error)
    if "array" in response:
        raw = base64.b64decode(response.array)
        return np.frombuffer(raw, dtype=response.dtype).reshape(response.shape).copy()
    return feedback(name, response.value)


def _timeout(*_):
    raise CellTimeout("Cell exceeded 10 s of CPU time")


def _failure(exc, source):
    """Keep the model's cell transcript stable without exposing host frames."""
    if isinstance(exc, CellTimeout):
        return (
            "CellTimeout: the cell used more than 10 s of computing time and was stopped "
            "(robot calls do not count). Variables defined so far are kept."
        )
    if isinstance(exc, KeyboardInterrupt):
        return "Interrupted: the cell was idle too long (sleeping or waiting) and was stopped."
    if isinstance(exc, SyntaxError):
        return "".join(traceback.format_exception_only(type(exc), exc)).rstrip()
    frames = []
    for frame, number in traceback.walk_tb(exc.__traceback__):
        name = frame.f_code.co_filename
        lines = source.get(name, ())
        if number and 1 <= number <= len(lines):
            line = lines[number - 1].strip()
            frames.append(f"  line {number}:" + (f"  {line}" if line else ""))
    summary = type(exc).__name__
    if detail := str(exc):
        summary += f": {detail}"
    if not frames:
        return summary
    return "\n".join(["Traceback (cell lines):", *frames[-6:], summary])


def _execute(code, namespace, source):
    filename = f"<cell {len(source) + 1}>"
    source[filename] = code.splitlines()
    output = _Output()
    error = None
    with redirect_stdout(output), redirect_stderr(output):
        signal.setitimer(signal.ITIMER_PROF, 10)
        try:
            tree = ast.parse(code, filename)
            expression = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                expression = ast.Expression(tree.body.pop().value)
            exec(compile(tree, filename, "exec"), namespace)
            if expression:
                value = eval(compile(expression, filename, "eval"), namespace)
                if value is not None:
                    print(repr(value))
        except BaseException as exc:
            error = _failure(exc, source)[:4000]
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
    return {"output": output.getvalue()[:16000], "error": error}


def main():
    channel = socket.socket(fileno=int(sys.argv[1]))
    with channel, channel.makefile("rb") as stream:
        try:
            signal.signal(signal.SIGPROF, _timeout)
            scope = confine()
        except Exception as exc:
            _send(channel, {"error": f"Cell isolation unavailable: {exc}"})
            return 1
        scope["help"] = cell_help
        namespace = dict(
            ERRORS,
            __name__="__cell__",
            __builtins__=scope,
            robot=Robot(lambda *a, **kw: _call(channel, stream, *a, **kw)),
            np=np,
            math=math,
        )
        _send(channel, {"ready": True})
        source = {}
        for line in stream:
            _send(channel, _execute(json.loads(line), namespace, source))
    return 0


if __name__ == "__main__":
    sys.exit(main())

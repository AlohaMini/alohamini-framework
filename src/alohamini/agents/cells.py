"""Isolated, persistent code-as-action sessions with bounded tool requests."""

import ast
import base64
import io
import json
import math
import re
import socket
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from alohamini.agents._cell_robot import ERRORS, Result, Robot, cell_help, feedback


class RobotError(ValueError):
    """Recoverable tool failure. Host faults must propagate outside the cell."""


class NotExecuted(RobotError):
    """Motion was refused before any command was sent."""


class NotFound(RobotError):
    """The requested object could not be located."""


class Blocked(RobotError):
    """Motion stopped against an obstruction."""


class Dropped(RobotError):
    """The held object slipped out during motion."""


_MESSAGE_LIMIT = 512 * 1024
_CELL_ERRORS = (NotExecuted, NotFound, Blocked, Dropped, RobotError, ValueError, TypeError)
_LOCAL_CELL_ERRORS = (*_CELL_ERRORS, *ERRORS.values())


class Cells:
    def __init__(self, dispatch):
        self.dispatch = dispatch

    def __enter__(self):
        with ExitStack() as stack:
            directory = stack.enter_context(TemporaryDirectory(prefix="alohamini-cells-"))
            parent, child = socket.socketpair()
            self.channel = stack.enter_context(parent)
            with child:
                command = [
                    sys.executable,
                    "-I",
                    "-B",
                    str(Path(__file__).with_name("_worker.py")),
                    str(child.fileno()),
                ]
                self.worker = subprocess.Popen(
                    command,
                    pass_fds=(child.fileno(),),
                    cwd=directory,
                    env={"LANG": "C.UTF-8", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            stack.callback(self._stop)
            message = self._read(30)
            if not message.get("ready"):
                raise RuntimeError(message.get("error", "Cannot start cell worker"))
            self.cleanup = stack.pop_all()
        return self

    def _stop(self):
        if self.worker.poll() is None:
            self.worker.kill()
        self.worker.wait()

    def __exit__(self, *_):
        self.cleanup.close()

    def _read(self, timeout):
        # One message per request/reply. Partial reads share one deadline.
        deadline = time.monotonic() + timeout
        data = bytearray()
        while not data.endswith(b"\n"):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Cell exceeded its deadline")
            self.channel.settimeout(remaining)
            chunk = self.channel.recv(_MESSAGE_LIMIT - len(data))
            if not chunk:
                raise RuntimeError("Cell worker stopped or exceeded the message limit")
            data.extend(chunk)
        message = json.loads(data)
        if not isinstance(message, dict):
            raise ValueError("Invalid cell response")
        return message

    def _send(self, value):
        self.channel.sendall((json.dumps(value, allow_nan=False) + "\n").encode())

    def run(self, code):
        if not isinstance(code, str) or not code.strip() or len(code) > 65536:
            raise ValueError("Expected a non-empty cell of at most 65536 characters")
        self._send(code)
        deadline = time.monotonic() + 120
        while True:
            message = self._read(deadline - time.monotonic())
            if "call" not in message:
                output = message.get("output")
                error = message.get("error")
                if (
                    not isinstance(output, str)
                    or len(output) > 16000
                    or "error" not in message
                    or (error is not None and (not isinstance(error, str) or len(error) > 4000))
                ):
                    raise RuntimeError("Invalid cell result")
                return output, error
            if not (
                isinstance(message["call"], str)
                and isinstance(message.get("args"), list)
                and isinstance(message.get("kwargs"), dict)
            ):
                raise RuntimeError("Invalid cell call")
            try:
                result = self.dispatch(message["call"], message["args"], message["kwargs"])
            except (TypeError, ValueError, PermissionError) as exc:
                error = type(exc) if type(exc) in _CELL_ERRORS else RobotError
                self._send({"error": str(exc), "error_type": error.__name__})
                continue
            if isinstance(result, np.ndarray):
                if result.dtype.hasobject:
                    raise TypeError("Cannot send object arrays to Python cells")
                self._send(
                    {
                        "array": base64.b64encode(result.tobytes()).decode(),
                        "dtype": result.dtype.str,
                        "shape": result.shape,
                    }
                )
            else:
                self._send({"value": result})


class LocalCells:
    """In-process cell runner for trusted local --program scripts when Landlock is unavailable."""

    def __init__(self, dispatch):
        self.dispatch = dispatch
        self._namespace = None
        self._source = {}

    def _convert(self, value):
        if isinstance(value, dict):
            return Result({k: self._convert(v) for k, v in value.items()})
        if isinstance(value, list):
            return [self._convert(v) for v in value]
        return value

    def _call(self, name, *args, **kwargs):
        try:
            result = self.dispatch(name, list(args), kwargs)
        except (TypeError, ValueError, PermissionError) as exc:
            error = type(exc) if type(exc) in _CELL_ERRORS else RobotError
            raise ERRORS.get(error.__name__, ERRORS["RobotError"])(str(exc)) from exc
        if isinstance(result, np.ndarray):
            return result.copy()
        return feedback(name, self._convert(result))

    def __enter__(self):
        self._source = {}
        self._namespace = dict(
            ERRORS,
            __name__="__cell__",
            help=cell_help,
            robot=Robot(self._call),
            np=np,
            math=math,
        )
        return self

    def __exit__(self, *_):
        self._namespace = None

    def run(self, code):
        if not isinstance(code, str) or not code.strip() or len(code) > 65536:
            raise ValueError("Expected a non-empty cell of at most 65536 characters")
        filename = f"<cell {len(self._source) + 1}>"
        self._source[filename] = code.splitlines()
        output = io.StringIO()
        error = None
        with redirect_stdout(output), redirect_stderr(output):
            try:
                tree = ast.parse(code, filename)
                expression = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    expression = ast.Expression(tree.body.pop().value)
                exec(compile(tree, filename, "exec"), self._namespace)
                if expression:
                    value = eval(compile(expression, filename, "eval"), self._namespace)
                    if value is not None:
                        print(repr(value))
            except Exception as exc:
                if type(exc) not in _LOCAL_CELL_ERRORS and not isinstance(exc, SyntaxError):
                    raise
                error = "".join(traceback.format_exception_only(type(exc), exc)).rstrip()[:4000]
        return output.getvalue()[:16000], error


class Program:
    """Run trusted platform examples without a model or a Fast-RUA transcript."""

    stop_on_error = True

    def __init__(self, path):
        blocks = re.split(r"^# %%.*$", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
        cells = [part.strip("\n") for part in blocks if part.strip()]
        if not cells:
            raise ValueError("Empty program")
        self.cells = iter(cells)

    def prompt(self, tools):
        return tools.describe()

    def decide(self, session):
        from alohamini.agents.runtime import Decision

        code = next(self.cells, None)
        return Decision(code) if code else None

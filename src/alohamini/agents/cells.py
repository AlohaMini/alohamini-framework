"""Isolated, persistent code-as-action sessions with bounded tool requests."""

import base64
import json
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


class Cells:
    def __init__(self, harness, dispatch):
        self.harness = harness
        self.dispatch = dispatch

    def __enter__(self):
        with ExitStack() as stack:
            directory = stack.enter_context(TemporaryDirectory(prefix="alohamini-cells-"))
            parent, child = socket.socketpair()
            self.channel = stack.enter_context(parent)
            self.stream = stack.enter_context(parent.makefile("rb"))
            with child:
                command = [
                    sys.executable,
                    "-I",
                    "-B",
                    str(Path(__file__).with_name("_worker.py")),
                    str(child.fileno()),
                    str(self.harness),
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
        if timeout <= 0:
            raise TimeoutError("Cell exceeded its deadline")
        self.channel.settimeout(timeout)
        data = self.stream.readline(512 * 1024)
        if not data.endswith(b"\n"):
            raise RuntimeError("Cell worker stopped or exceeded the message limit")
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
                return message["output"], message["error"]
            try:
                result = self.dispatch(message["call"], message["args"], message["kwargs"])
            except (TypeError, ValueError, PermissionError) as exc:
                self._send({"error": str(exc)})
                continue
            if isinstance(result, np.ndarray):
                self._send(
                    {
                        "array": base64.b64encode(result.tobytes()).decode(),
                        "dtype": result.dtype.str,
                        "shape": result.shape,
                    }
                )
            else:
                self._send({"value": result})

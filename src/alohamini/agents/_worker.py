"""Isolated Fast-RUA Python worker. Only JSON requests may reach the controller."""

import base64
import json
import resource
import socket
import sys
from pathlib import Path

import numpy as np


class Result(dict):
    """Allow both arm.xyz and arm["xyz"] in a cell."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _convert(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("Tool arguments must be JSON values")


def main():
    fd, harness = sys.argv[1:]
    sys.path.insert(0, harness)
    import cv2  # noqa: F401 - initialise native libraries before filesystem isolation
    from rua_harness.kernel.sandbox import landlock, seccomp_lockdown
    from rua_harness.kernel.worker import Worker
    from rua_harness.robot.proxy import RobotError

    channel = socket.socket(fileno=int(fd))
    stream = channel.makefile("rb")

    def send(message):
        channel.sendall((json.dumps(message, default=_convert, allow_nan=False) + "\n").encode())

    class RobotWorker(Worker):
        def _rpc(self, name, args, kwargs):
            send({"call": name, "args": args, "kwargs": kwargs})
            response = json.loads(stream.readline(), object_hook=Result)
            if "error" in response:
                raise RobotError(response.error)
            if "array" in response:
                raw = base64.b64decode(response.array)
                return np.frombuffer(raw, dtype=response.dtype).reshape(response.shape).copy()
            return response.value

    root = Path.cwd()
    worker = RobotWorker(None, root, cpu_s=10.0)
    robot = worker.ns["robot"]

    def method(name):
        return lambda *args, **kwargs: worker._rpc(name, args, kwargs)

    for name in ("run_policy", "move_arms", "set_grippers", "depth", "estimate_3d"):
        setattr(robot, name, method(name))

    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    guard = landlock(
        [sys.prefix, sys.base_prefix, harness, "/usr", "/lib", "/lib64", "/etc/ld.so.cache"],
        [str(root)],
    )
    filter_status = seccomp_lockdown()
    if not guard.startswith("landlock ABI ") or "no network" not in filter_status:
        send({"error": f"Cell isolation unavailable: {guard}, {filter_status}"})
        return
    send({"ready": True})
    for line in stream:
        code = json.loads(line)
        output, error, _ = worker.run_cell(code)
        send({"output": output[:16000], "error": error[:4000] if error else None})


if __name__ == "__main__":
    main()

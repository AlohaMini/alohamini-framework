"""Shared shutdown for ROS session processes and recorders."""

import os
import signal
import subprocess
import sys


def close(process, *, process_group=False, timeout=20):
    if process.poll() is None:
        # ros2 launch forwards signals to its children; ros2 run requires a group
        # signal. Signalling launch's group twice can interrupt node destructors.
        if process_group:
            os.killpg(process.pid, signal.SIGINT)
        else:
            process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            print("Session process exceeded shutdown timeout; inspect its log", file=sys.stderr)
    return process.returncode

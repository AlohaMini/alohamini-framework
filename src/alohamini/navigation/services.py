"""Manage only the GPU model services started by this navigation session."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
import os
import signal
import socket
import subprocess
import sys
import time

from alohamini.paths import WorkspacePaths


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


@contextmanager
def model_services(args, logs, stopping):
    if args.external_services:
        yield
        return
    paths = WorkspacePaths()
    binary = Path(args.services_env or sys.prefix) / "bin"
    jobs = {
        18642: (
            "depth",
            [
                binary / "python",
                "-m",
                "alohamini.navigation.metric_depth",
                "--openvo",
                args.openvo or paths.pretrained / "openvo",
                "--config",
                args.config,
                "--calibration",
                args.calibration,
            ],
        ),
        18643: (
            "lightnav",
            [
                binary / "lightnav-serve",
                "--task",
                "vln",
                "--backend",
                "hf",
                "--num_history_frames",
                "8",
                "--model_path",
                args.lightnav_model or paths.pretrained / "LightNav-0",
                "--host",
                "127.0.0.1",
                "--port",
                "18643",
            ],
        ),
    }
    for port in jobs:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
    logs.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        processes = {}
        for port, (name, command) in jobs.items():
            log = stack.enter_context((logs / (name + ".log")).open("wb"))
            child = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            processes[port] = child
            stack.callback(stop, child)
        pending = set(jobs)
        deadline = time.monotonic() + 120
        while pending:
            if stopping():
                raise InterruptedError("Navigation stopped during startup")
            if time.monotonic() > deadline or any(p.poll() is not None for p in processes.values()):
                raise RuntimeError(f"Model startup failed; see {logs}")
            for port in pending.copy():
                with socket.socket() as probe:
                    probe.settimeout(0.1)
                    if probe.connect_ex(("127.0.0.1", port)) == 0:
                        pending.remove(port)
            if pending:
                time.sleep(0.1)
        yield

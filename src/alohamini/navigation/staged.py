"""A local navigation session with warm model services and one operator per phase."""

import json
from pathlib import Path
import select
import socket
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

from alohamini.datasets.experience.storage import RunLock, atomic_json
from alohamini.paths import WorkspacePaths


def launch(argv):
    if not sys.platform.startswith("linux"):
        raise ValueError("Staged Host navigation requires Linux")
    session = uuid4().hex
    logs = WorkspacePaths().logs / "navigation" / session
    logs.mkdir(parents=True)
    active = logs.parent / "active.json"
    with (logs / "session.log").open("wb") as log:
        child = subprocess.Popen(
            [sys.executable, "-m", "alohamini.navigation.staged", session, *argv],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 150
        while child.poll() is None:
            if active.is_file():
                record = json.loads(active.read_text())
                if (
                    record["session"] == session
                    and record.get("socket")
                    and record["state"] not in ("ended", "failed")
                ):
                    print(json.dumps(record, ensure_ascii=False))
                    return 0
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Navigation startup timed out; see {logs / 'session.log'}")
            time.sleep(0.05)
        raise RuntimeError(f"Navigation did not start; see {logs / 'session.log'}")
    except BaseException:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        raise


def _reply(peer, kind, detail):
    try:
        peer.sendall(json.dumps([kind, detail]).encode())
    except (BrokenPipeError, ConnectionResetError):
        pass  # The control loop detects a disconnected operator and confirms the stop.


def _phase(peer, action, args, directory, stopping, state):
    from alohamini.navigation.native import run

    output = directory / (action + "-" + uuid4().hex)
    output.mkdir()
    check = action == "preflight"

    def cancelled():
        if stopping():
            return True
        if select.select([peer], [], [], 0)[0]:
            try:
                return peer.recv(16, socket.MSG_PEEK) != b"GO"
            except ConnectionResetError:
                return True
        return False

    def approved():
        return bool(select.select([peer], [], [], 0)[0]) and peer.recv(16) == b"GO"

    def update(value):
        state(value)
        _reply(peer, "state", value)

    _reply(peer, "directory", str(output))
    update(action)
    try:
        outcome = run(
            args,
            output,
            cancelled,
            update,
            check_only=check,
            approval=approved,
            wait_for_release=True,
        )
        if check and outcome != "preflight_passed":
            raise InterruptedError("Preflight cancelled")
        atomic_json(output / "result.json", {"outcome": outcome})
        _reply(peer, "done", outcome)
    except Exception as exc:
        atomic_json(output / "result.json", {"error": str(exc)})
        _reply(peer, "error", str(exc))
        if not check:
            raise


def serve(args, directory, stopping, state, record):
    # Keep the socket in a private, short directory regardless of workspace path length.
    with tempfile.TemporaryDirectory(prefix="alohamini-nav-", dir="/tmp") as ipc:
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            record["socket"] = str(Path(ipc) / "control")
            listener.bind(record["socket"])
            listener.listen(1)
            listener.settimeout(0.1)
            state("ready")
            while not stopping():
                try:
                    peer, _ = listener.accept()
                except TimeoutError:
                    continue
                with peer:
                    peer.settimeout(1)
                    try:
                        action = peer.recv(16)
                    except (TimeoutError, ConnectionResetError):
                        continue
                    if action not in (b"preflight", b"drive") or stopping():
                        _reply(
                            peer, "error", "Navigation session is stopping or request is invalid"
                        )
                        continue
                    _phase(peer, action.decode(), args, directory, stopping, state)
                    state("ready")
    return "stopped"


def operate(record, action):
    if not record.get("staged") or not record.get("socket"):
        raise ValueError("Start a staged session with 'alohamini navigate start' first")
    directory = Path(record["directory"])
    with (
        RunLock(directory / "operator.lock"),
        socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer,
    ):
        if (directory / "stop.request").exists():
            raise ValueError("Navigation session is stopping")
        peer.connect(record["socket"])
        peer.sendall(action.encode())
        prompting = False
        cancelled = 0
        while True:
            try:
                readers = [peer, sys.stdin] if prompting else [peer]
                available = select.select(readers, [], [])[0]
                if peer in available:
                    packet = peer.recv(65536)
                    if not packet:
                        raise ConnectionError("Navigation session ended without a result")
                    kind, detail = json.loads(packet)
                    if kind == "error":
                        raise RuntimeError(detail)
                    print(detail, flush=True)
                    if kind == "done":
                        return cancelled
                    if kind == "state" and detail == "awaiting_GO":
                        prompting = True
                        print("Preflight passed. Type GO to enable the base.", flush=True)
                elif prompting:
                    prompting = False
                    line = sys.stdin.readline().strip()
                    cancelled = 0 if line == "GO" else 2
                    peer.sendall(b"cancel" if cancelled else b"GO")
            except KeyboardInterrupt:
                cancelled = 130
                prompting = False
                peer.sendall(b"cancel")


if __name__ == "__main__":
    from alohamini.apps.navigation import parser
    from alohamini.navigation.session import run_session

    workspace = WorkspacePaths()
    args = parser().parse_args(sys.argv[2:])
    args.action = "run"
    run_session(
        args, workspace, workspace.logs / "navigation" / "active.json", staged_id=sys.argv[1]
    )

"""Native navigation sessions, operator requests and recorded events."""

import json
import os
import signal
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from alohamini.datasets.experience.storage import RunLock, atomic_json
from alohamini.paths import WorkspacePaths


def execute(args):
    workspace = WorkspacePaths()
    active = workspace.logs / "navigation" / "active.json"
    if args.action == "replay":
        with (args.directory / "events.jsonl").open() as events:
            for line in events:
                row = json.loads(line)
                if args.events == "all" or row["event"] == args.events:
                    print(json.dumps(row, ensure_ascii=False))
        return 0
    if args.action in ("status", "estop", "stop", "preflight", "drive"):
        record = current_record(active)
        if args.action == "status":
            print(json.dumps(record, ensure_ascii=False))
            return 0
        if args.action == "stop" and record["state"] in ("idle", "ended"):
            return 0
        if record["state"] in ("idle", "ended", "failed", "interrupted"):
            raise ValueError(f"No active navigation session (state: {record['state']})")
        if args.action in ("drive", "preflight"):
            from .staged import operate

            return operate(record, args.action)
        # Bind requests and acknowledgements to the same run across a concurrent restart.
        directory = Path(record["directory"])
        (directory / "stop.request").touch()
        if args.action == "estop":
            print("Stop requested for", record["session"])
            return 0
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            final = json.loads((directory / "manifest.json").read_text())
            if final["state"] == "ended":
                print("Stopped", record["session"])
                return 0
            if final["state"] == "failed":
                raise RuntimeError(final.get("error", "Navigation shutdown failed"))
            if current_record(active)["state"] == "interrupted":
                break
            time.sleep(0.05)
        raise RuntimeError("Navigation shutdown unconfirmed")
    return run_session(args, workspace, active)


def current_record(active):
    if not active.is_file():
        return {"state": "idle"}
    try:
        with RunLock(active.with_suffix(".lock")):
            record = json.loads(active.read_text())
            if record["state"] not in ("ended", "failed"):
                record["state"] = "interrupted"
            return record
    except RuntimeError:
        return json.loads(active.read_text())


def run_session(args, workspace, active, *, staged_id=None):
    import math

    from alohamini.navigation.native import HostClient, run
    from alohamini.navigation.services import model_services

    from .configuration import from_host, selected_cameras

    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        raise ValueError("startup timeout must be finite and positive")
    if not args.external_services and (
        args.lightnav_url != "ws://127.0.0.1:18643" or args.depth_url != "http://127.0.0.1:18642"
    ):
        raise ValueError("Custom endpoints require --external-services")
    from alohamini.navigation.lightnav import arrival_color

    args.color = arrival_color(args) if args.action == "run" else None
    args.calibration = args.calibration or workspace.calibration / "cameras"
    session = staged_id or uuid4().hex
    directory = (args.output_dir or workspace.runs / "navigation" / session).resolve()
    record = dict(
        session=session,
        staged=staged_id is not None,
        pid=os.getpid(),
        host=args.host,
        directory=str(directory),
        mode=args.action,
        dry_run=args.dry_run,
        instruction=args.instruction,
        config=str(directory / "config.json"),
        calibration=str(args.calibration),
        color=args.color,
        started=datetime.now(timezone.utc).isoformat(),
    )

    def state(value):
        record["state"] = value
        atomic_json(directory / "manifest.json", record)
        atomic_json(active, record)

    interrupted = False

    def interrupt(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    def stopping():
        return interrupted or (directory / "stop.request").exists()

    with RunLock(active.with_suffix(".lock")), ExitStack() as stack:
        directory.mkdir(parents=True, exist_ok=False)
        for sig in (signal.SIGINT, signal.SIGTERM):
            stack.callback(signal.signal, sig, signal.signal(sig, interrupt))
        state("starting")
        try:
            config = from_host(
                args.host,
                args.config,
                args.action == "follow",
                client_factory=HostClient,
                cameras=selected_cameras(args),
            )
            args.resolved_config = config
            args.config = directory / "config.json"
            atomic_json(args.config, config)
            record.update(robot_model=config["robot_model"], cameras=config["cameras"])
            with model_services(args, workspace.logs / "navigation" / session, stopping):
                if staged_id:
                    from .staged import serve

                    record["outcome"] = serve(args, directory, stopping, state, record)
                else:
                    record["outcome"] = run(args, directory, stopping, state)
        except InterruptedError as exc:
            if not stopping() or record["state"] != "starting":
                record["error"] = str(exc)
                state("failed")
                raise
            record["outcome"] = "stopped"
        except BaseException as exc:
            record["error"] = str(exc)
            state("failed")
            raise
        state("ended")
        return 0

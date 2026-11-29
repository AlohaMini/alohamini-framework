"""Workstation entry point for native RGB navigation and the optional ROS adapter."""

import argparse
import json
import os
import signal
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from alohamini.datasets.experience.storage import RunLock, atomic_json
from alohamini.errors import AlohaMiniError
from alohamini.paths import WorkspacePaths


def parser():
    cli = argparse.ArgumentParser(prog="alohamini navigate")
    actions = cli.add_subparsers(dest="action", required=True)
    for action in ("run", "follow"):
        sub = actions.add_parser(action)
        sub.add_argument("--host", required=True, help="Native Host address")
        sub.add_argument("--instruction", required=True)
        sub.add_argument(
            "--dry-run", action="store_true", help="Observe and record without sending commands"
        )
        if action == "run":
            arrival = sub.add_mutually_exclusive_group()
            arrival.add_argument("--no-color-arrival", action="store_true")
            arrival.add_argument(
                "--color", choices=("purple", "blue", "green"), help="Enable metric target arrival"
            )
        sub.add_argument("--config", type=Path)
        sub.add_argument("--calibration", type=Path)
        sub.add_argument("--output-dir", type=Path)
        sub.add_argument(
            "--services-env", type=Path, help="GPU environment with LightNav and Metric3D"
        )
        sub.add_argument(
            "--external-services", action="store_true", help="Connect to running model services"
        )
        sub.add_argument("--lightnav-url", default="ws://127.0.0.1:18643")
        sub.add_argument("--depth-url", default="http://127.0.0.1:18642")
        sub.add_argument("--lightnav-model", type=Path)
        sub.add_argument("--openvo", type=Path)
        sub.add_argument("--startup-timeout", type=float, default=30.0)
    for action in ("status", "estop"):
        actions.add_parser(action)
    sub = actions.add_parser("replay", help="Read recorded navigation events offline")
    sub.add_argument("directory", type=Path)
    sub.add_argument(
        "--events", choices=("all", "control", "reference", "grid", "shutdown"), default="control"
    )
    actions.add_parser("ros", help="Use the ROS 2 adapter")
    return cli


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["ros"]:
        from alohamini.navigation.ros_cli import main as ros

        return ros(argv[1:])
    args = parser().parse_args(argv)
    workspace = WorkspacePaths()
    active = workspace.logs / "navigation" / "active.json"
    try:
        if args.action == "replay":
            with (args.directory / "events.jsonl").open() as events:
                for line in events:
                    row = json.loads(line)
                    if args.events == "all" or row["event"] == args.events:
                        print(json.dumps(row, ensure_ascii=False))
            return 0
        if args.action in ("status", "estop"):
            if not active.is_file():
                raise ValueError("No navigation session in this workspace")
            record = json.loads(active.read_text())
            if record["state"] not in ("ended", "failed"):
                try:
                    with RunLock(active.with_suffix(".lock")):
                        record = json.loads(active.read_text())
                        if record["state"] not in ("ended", "failed"):
                            record["state"] = "interrupted"
                except RuntimeError:
                    pass
            if args.action == "estop":
                # Bind the request to this session even if another one starts concurrently.
                if record["state"] in ("ended", "failed", "interrupted"):
                    raise ValueError("Navigation session has ended")
                (Path(record["directory"]) / "stop.request").touch()
                print("Stop requested for", record["session"])
            else:
                print(json.dumps(record, ensure_ascii=False))
            return 0
        return run_session(args, workspace, active)
    except (AlohaMiniError, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"alohamini navigate: {exc}", file=sys.stderr)
        return 1


def run_session(args, workspace, active):
    import math
    from alohamini.navigation.native import run
    from alohamini.navigation.services import model_services
    from alohamini.model import get_robot_model

    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        raise ValueError("startup timeout must be finite and positive")
    if not args.external_services and (
        args.lightnav_url != "ws://127.0.0.1:18643" or args.depth_url != "http://127.0.0.1:18642"
    ):
        raise ValueError("Custom endpoints require --external-services")
    from alohamini.navigation.lightnav import arrival_color

    args.color = arrival_color(args) if args.action == "run" else None
    profile = "rgb-follow.json" if args.action == "follow" else "rgb-navigation.json"
    args.config = args.config or get_robot_model("alohamini2pro").asset_path(
        "config/navigation/" + profile
    )
    args.calibration = args.calibration or workspace.calibration / "cameras"
    session = uuid4().hex
    directory = (args.output_dir or workspace.runs / "navigation" / session).resolve()
    record = dict(
        session=session,
        pid=os.getpid(),
        host=args.host,
        directory=str(directory),
        mode=args.action,
        dry_run=args.dry_run,
        instruction=args.instruction,
        robot_model="alohamini2pro",
        config=str(args.config),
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
            stack.enter_context(
                model_services(args, workspace.logs / "navigation" / session, stopping)
            )
            record["outcome"] = run(args, directory, stopping, state)
        except BaseException as exc:
            record["error"] = str(exc)
            state("failed")
            raise
        state("ended")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line entry point for native RGB navigation and the optional ROS adapter."""

import argparse
import sys
from pathlib import Path

from alohamini.errors import AlohaMiniError
from alohamini.navigation.configuration import add_camera_arguments


def backend_parser():
    backend = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    backend.add_argument(
        "--backend", choices=("host", "ros"), help="Navigation backend (default: host)"
    )
    return backend


def parser():
    cli = argparse.ArgumentParser(prog="alohamini navigate", parents=[backend_parser()])
    actions = cli.add_subparsers(dest="action", required=True)
    for action in ("run", "follow", "start"):
        sub = actions.add_parser(
            action,
            help={
                "start": "Start a background session without driving",
                "run": "Run one navigation instruction",
                "follow": "Follow continuously",
            }[action],
        )
        sub.add_argument("--host", required=True, help="Native Host address")
        sub.add_argument("--instruction", required=True)
        sub.add_argument(
            "--dry-run", action="store_true", help="Observe and record without sending commands"
        )
        if action != "follow":
            arrival = sub.add_mutually_exclusive_group()
            arrival.add_argument("--no-color-arrival", action="store_true")
            arrival.add_argument(
                "--color", choices=("purple", "blue", "green"), help="Enable metric target arrival"
            )
        add_camera_arguments(sub)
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
    for action, description in (
        ("preflight", "Check current sensors and models once without moving"),
        ("drive", "Drive from a staged session after operator confirmation"),
        ("stop", "End the session and wait for shutdown"),
        ("status", "Show the current session"),
        ("estop", "Request an immediate stop"),
    ):
        actions.add_parser(action, help=description)
    sub = actions.add_parser("replay", help="Read recorded navigation events offline")
    sub.add_argument("directory", type=Path)
    sub.add_argument(
        "--events", choices=("all", "control", "reference", "grid", "shutdown"), default="control"
    )
    actions.add_parser("ros", help="Use the ROS 2 adapter")
    return cli


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    backend = backend_parser()
    selection, argv = backend.parse_known_args(argv)
    if argv[:1] == ["ros"] and selection.backend == "host":
        backend.error("the ros subcommand conflicts with --backend host")
    if argv[:1] == ["ros"] or selection.backend == "ros":
        from alohamini.navigation.ros_cli import main as ros

        if argv[:1] == ["ros"]:
            return ros(argv[1:])
        return ros(argv, prog="alohamini navigate --backend ros")
    args = parser().parse_args(argv)
    try:
        if args.action == "start":
            from alohamini.navigation.staged import launch

            return launch(argv)
        from alohamini.navigation.session import execute

        return execute(args)
    except (AlohaMiniError, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"alohamini navigate: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line entry point for native RGB navigation and the optional ROS adapter."""

import argparse
import sys
from pathlib import Path

from alohamini.errors import AlohaMiniError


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
    try:
        from alohamini.navigation.session import execute

        return execute(args)
    except (AlohaMiniError, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"alohamini navigate: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

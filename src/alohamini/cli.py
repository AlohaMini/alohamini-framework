"""Raspberry Pi command line."""

import argparse
import json
import sys

from alohamini.client import HostClient
from alohamini.environment import main as manage_environment
from alohamini.environment import runtime_environment
from alohamini.errors import AlohaMiniError
from alohamini.host_cli import add_device_commands, run_device_command


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["env"]:
        return manage_environment(argv[1:])
    parser = argparse.ArgumentParser(prog="alohamini", description="AlohaMini Raspberry Pi Host")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("env", help="检查或同步 Host 环境")
    add_device_commands(commands)
    inspect = commands.add_parser("inspect", help="只读查询 Host 状态")
    inspect.add_argument("--host", default="127.0.0.1")
    inspect.add_argument("--port", type=int, default=5556)
    inspect.add_argument("--model")
    inspect.add_argument("--timeout", type=float, default=1.0)
    args = parser.parse_args(argv)
    try:
        with runtime_environment(argv):
            if args.command == "inspect":
                with HostClient(
                    args.host, port=args.port, expected_model=args.model, timeout_s=args.timeout
                ) as client:
                    snapshot = client.read()
                print(json.dumps(snapshot.payload, ensure_ascii=False, indent=2, allow_nan=False))
                return 0
            return run_device_command(args)
    except (AlohaMiniError, ValueError, ImportError, OSError, RuntimeError, EOFError) as exc:
        print(f"alohamini: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130

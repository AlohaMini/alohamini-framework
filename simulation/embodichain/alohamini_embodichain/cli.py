"""Command line for the platform's default task simulator."""

import argparse
import json
from pathlib import Path

from . import TASKS


def _nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="alohamini sim", description="AlohaMini EmbodiChain tasks"
    )
    commands = parser.add_subparsers(dest="operation", required=True)
    demo = commands.add_parser("demo", help="Run a tabletop task in the viewer")
    demo.add_argument("--headless", action="store_true")
    collect = commands.add_parser("collect", help="Generate a local LeRobot v3 dataset")
    collect.add_argument("--output", type=Path, required=True)
    generate = commands.add_parser("generate", help="Print reproducible tabletop placements")
    for sub in (demo, collect):
        sub.add_argument("task", choices=TASKS)
        sub.add_argument(
            "--visual-usd", type=Path, help="USD with a visual prop in tabletop coordinates"
        )
        sub.add_argument("--visual-prim", help="Absolute source prim of the prop, e.g. /World/cup")
    for sub in (generate, collect, demo):
        sub.add_argument("--seed", type=_nonnegative, default=0)
        sub.add_argument("--ordinal", type=_nonnegative, default=0, help="Starting scene index")
    for sub in (generate, collect):
        sub.add_argument("--episodes", type=int, default=1)
    trace = commands.add_parser(
        "compare-trace", help="Compare simulated and recorded joint positions"
    )
    trace.add_argument("csv", type=Path)
    trace.add_argument("--phase", required=True)
    trace.add_argument("--output", type=Path, help="Save the report to a new JSON file")
    scene_view = commands.add_parser(
        "scene", help="Inspect a generated USD scene with the platform robot"
    )
    scene_view.add_argument("asset", type=Path, help="USD, USDZ or GenSim scene_package.zip")
    scene_view.add_argument(
        "--translate", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z")
    )
    scene_view.add_argument("--yaw-deg", type=float, default=0.0)
    scene_view.add_argument(
        "--screenshot", type=Path, help="Render one PNG instead of opening the viewer"
    )
    args = parser.parse_args(argv)
    if getattr(args, "episodes", 1) < 1:
        parser.error("--episodes must be positive")
    visual_prop = None
    if args.operation in ("demo", "collect"):
        if bool(args.visual_usd) != bool(args.visual_prim):
            parser.error("--visual-usd and --visual-prim must be supplied together")
        if args.visual_usd:
            from .scene import VisualProp

            visual_prop = VisualProp(
                args.visual_usd.expanduser().resolve(strict=True), args.visual_prim
            )
    if args.operation == "scene":
        from .scene_view import preview_scene

        result = preview_scene(args.asset, args.translate, args.yaw_deg, args.screenshot)
    elif args.operation == "compare-trace":
        from .validation import compare_trace

        result = compare_trace(args.csv, args.phase)
        if args.output:
            with args.output.open("x") as stream:
                stream.write(json.dumps(result, indent=2) + "\n")
    elif args.operation == "collect":
        from .collection import collect

        result = collect(
            args.output, args.task, args.seed, args.ordinal, args.episodes, visual_prop=visual_prop
        )
    else:
        from .scene import tabletop

        if args.operation == "generate":
            result = [
                tabletop(args.seed, args.ordinal + i).description() for i in range(args.episodes)
            ]
        else:
            from .runtime import open_world
            from .tasks import rollout

            scene = tabletop(args.seed, args.ordinal)
            with open_world(
                scene,
                viewer=not args.headless,
                show_goal=args.task == "push",
                visual_prop=visual_prop,
            ) as world:
                result = rollout(world, scene, args.task, viewer=not args.headless)
    print(json.dumps(result, indent=2))
    return int(args.operation == "demo" and not result["success"])

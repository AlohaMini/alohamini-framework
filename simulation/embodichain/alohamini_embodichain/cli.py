"""Command line for the platform's default task simulator."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from alohamini.simulation.embodichain import sdk_path

from . import PRINTED_TASKS, TASKS


def _nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer")
    return n


def main(argv=None, *, standalone=False):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["gensim"]:
        # GenSim launches its own `python -m embodichain` workers for grasp preparation.
        env = os.environ.copy()
        directory = sdk_path()
        if directory.is_dir():
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, (str(directory), env.get("PYTHONPATH")))
            )
        return subprocess.run(
            [sys.executable, "-P", "-m", "embodichain", *argv], env=env
        ).returncode
    parser = argparse.ArgumentParser(
        prog="alohamini sim", description="AlohaMini EmbodiChain tasks"
    )
    commands = parser.add_subparsers(dest="operation", required=True)
    commands.add_parser("gensim", help="Use EmbodiChain's scene generation and model services")
    prepare = commands.add_parser("prepare-assets", help="Prepare the original tabletop 3MF prints")
    prepare.add_argument("--tangram", type=Path, help="Three-slot board and three handled pieces")
    prepare.add_argument("--blocks", type=Path, help="Printed building block set")
    prepare.add_argument("--basket", type=Path, help="Large printed sorting basket")
    demo = commands.add_parser("demo", help="Run a tabletop task")
    demo.add_argument("--headless", action="store_true", help="Run without a viewer window")
    demo.add_argument("--record", type=Path, metavar="FILE.mp4", help="Save a physics demo video")
    demo.add_argument(
        "--camera",
        choices=("front_oblique_3p", "behind_3p", "head", "left_wrist", "right_wrist"),
        help="Recording view (default: front_oblique_3p)",
    )
    source = demo.add_mutually_exclusive_group()
    source.add_argument(
        "--replay", action="store_true", help="Replay the prepared recorded episode"
    )
    source.add_argument("--recording", type=Path, help="Prepared single-episode scene directory")
    source.add_argument("--scripted", action="store_true", help=argparse.SUPPRESS)
    collect = commands.add_parser("collect", help="Generate a local LeRobot v3 dataset")
    collect.add_argument("--output", type=Path, required=True)
    generate = commands.add_parser("generate", help="Print reproducible tabletop placements")
    generate.add_argument("task", nargs="?", choices=TASKS, default="push")
    for sub in (demo, collect):
        sub.add_argument("task", choices=TASKS)
        sub.add_argument(
            "--visual-usd", type=Path, help="USD with a visual prop in tabletop coordinates"
        )
        sub.add_argument("--visual-prim", help="Absolute source prim of the prop, e.g. /World/cup")
    for sub in (generate, collect, demo):
        sub.add_argument("--seed", type=_nonnegative, default=0)
        sub.add_argument("--ordinal", type=_nonnegative, default=0, help="Starting scene index")
    for sub in (prepare, generate, collect, demo):
        sub.add_argument("--asset-dir", type=Path, help="Directory for the prepared printed kits")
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
    if args.operation == "demo":
        if args.camera and not args.record:
            parser.error("--camera requires --record")
        if args.record:
            if args.replay or args.recording:
                parser.error("--record is only available for physics demos")
            if args.record.suffix.lower() != ".mp4":
                parser.error("--record requires an .mp4 filename")
            args.record = args.record.expanduser().absolute()
            if args.record.exists():
                parser.error(f"Choose a new video file: {args.record}")
            args.camera = args.camera or "front_oblique_3p"
    if args.operation == "demo" and (args.replay or args.recording is not None):
        if args.task not in PRINTED_TASKS:
            parser.error("Recorded episode replay requires a printed task")
        if args.seed or args.ordinal or args.visual_usd or args.visual_prim:
            parser.error(
                "A recorded episode has a fixed layout. Use layout options in a physics demo."
            )
        from .recorded_scene import demo_recording

        result = demo_recording(
            args.task, directory=args.recording, asset_dir=args.asset_dir, viewer=not args.headless
        )
        print(json.dumps(result, indent=2))
        return 0
    visual_prop = None
    if args.operation in ("demo", "collect"):
        if bool(args.visual_usd) != bool(args.visual_prim):
            parser.error("--visual-usd and --visual-prim must be supplied together")
        if args.visual_usd:
            from .scene import VisualProp

            visual_prop = VisualProp(
                args.visual_usd.expanduser().resolve(strict=True), args.visual_prim
            )
    if args.operation == "prepare-assets":
        from .print_assets import prepare_assets

        result = prepare_assets(
            args.asset_dir, tangram=args.tangram, blocks=args.blocks, basket=args.basket
        )
    elif args.operation == "scene":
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
            args.output,
            args.task,
            args.seed,
            args.ordinal,
            args.episodes,
            visual_prop=visual_prop,
            asset_dir=args.asset_dir,
        )
    else:
        from .scene import make_scene

        if args.operation == "generate":
            result = [
                make_scene(args.task, args.seed, args.ordinal + i, args.asset_dir).description()
                for i in range(args.episodes)
            ]
        else:
            from .runtime import open_world
            from .tasks import rollout
            from .viewer import wait_for_viewer_close

            scene = make_scene(args.task, args.seed, args.ordinal, args.asset_dir)
            camera = False
            if args.record:
                from .video import demo_camera, record_rollout

                camera = demo_camera(scene, args.camera)
            with open_world(
                scene,
                camera=camera,
                viewer=not args.headless,
                physics_only=(
                    standalone
                    and args.headless
                    and not camera
                    and visual_prop is None
                    and args.task in PRINTED_TASKS
                ),
                show_goal=args.task == "push",
                visual_prop=visual_prop,
            ) as world:
                if args.record:
                    result = record_rollout(
                        world, scene, args.task, args.record, args.camera, viewer=not args.headless
                    )
                else:
                    result = rollout(world, scene, args.task, viewer=not args.headless)
                print(json.dumps(result, indent=2), flush=True)
                if not args.headless:
                    wait_for_viewer_close(world.sim)
            return int(not result["success"])
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(standalone=True))
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"alohamini: {exc}")

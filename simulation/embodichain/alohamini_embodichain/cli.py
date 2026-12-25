"""Command line for the platform's default task simulator."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from alohamini.simulation.embodichain import sdk_path

from . import PRINTED_TASKS, SORT_REGIMES, TASKS


def _nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer")
    return n


def _load_episode_spec(path: Path, episode: int):
    target = path.expanduser()
    if target.is_dir():
        target = target / "meta" / "simulation.json"
    if not target.is_file():
        raise ValueError(f"Missing simulation metadata: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != "alohamini-embodichain-v1":
        raise ValueError(f"Expected alohamini-embodichain-v1 metadata in {target}")
    episodes = data.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"No recorded episodes in {target}")
    match = next((e for e in episodes if e.get("episode_index") == episode), None)
    if match is None:
        raise ValueError(f"Episode {episode} not found in {target} (0..{len(episodes) - 1})")
    task = match.get("task")
    if task not in TASKS:
        raise ValueError(f"Unsupported task {task!r} in {target}")
    seed, ordinal = match.get("seed"), match.get("ordinal")
    if type(seed) is not int or seed < 0 or type(ordinal) is not int or ordinal < 0:
        raise ValueError(f"Invalid seed or ordinal for episode {episode} in {target}")
    sort = None
    if task == "color-sort":
        from .color_sort import SortOptions

        options = match.get("options") or {}
        if not isinstance(options, dict):
            raise ValueError(f"Invalid color-sort options for episode {episode} in {target}")
        sort = SortOptions(**options)
    return task, seed, ordinal, sort


def _add_sort_group(sub):
    group = sub.add_argument_group("color-sort layout options")
    group.add_argument(
        "--regime",
        choices=("mix", *SORT_REGIMES),
        help="Layout regime (default: mix across all 7 regimes)",
    )
    group.add_argument(
        "--prefill", choices=("single", "mixed"), help="Basket samples (default: mixed)"
    )
    group.add_argument(
        "--basket-order",
        choices=("fixed", "swapped", "random"),
        help="Basket color assignment (default: fixed)",
    )
    group.add_argument(
        "--handover-blocks",
        type=int,
        choices=(2, 3),
        help="Block count for handover_r2l/l2r (default: 3)",
    )
    group.add_argument(
        "--vary-handover", action="store_true", help="Perturb relay position by ±2 cm"
    )
    group.add_argument("--variation", type=_nonnegative, help=argparse.SUPPRESS)


def _add_seed_args(sub):
    sub.add_argument("--seed", type=_nonnegative, help="Random seed (default: 0)")
    sub.add_argument("--ordinal", type=_nonnegative, help="Starting episode index (default: 0)")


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
    prepare.add_argument("--mug-tree", type=Path, help="Printed mug tree 3MF assembly")
    prepare.add_argument("--mug", type=Path, help="Mug mesh (STL/3MF/OBJ)")

    demo = commands.add_parser("demo", help="Run or record a tabletop task")
    demo.add_argument("task", nargs="?", choices=TASKS, help="Task name (omit with --from-dataset)")
    demo.add_argument("--headless", action="store_true", help="Run without a viewer window")
    demo.add_argument("--record", type=Path, metavar="FILE.mp4", help="Save a physics demo video")
    demo.add_argument(
        "--camera",
        choices=("front_oblique_3p", "behind_3p", "head", "left_wrist", "right_wrist"),
        help="Recording view (default: front_oblique_3p)",
    )
    replay_group = demo.add_argument_group("reproduce or replay")
    source = replay_group.add_mutually_exclusive_group()
    source.add_argument(
        "--from-dataset",
        type=Path,
        metavar="DIR_OR_JSON",
        help="Reproduce an episode from a collected dataset directory or meta/simulation.json",
    )
    source.add_argument(
        "--replay", action="store_true", help="Replay the prepared recorded episode"
    )
    source.add_argument("--recording", type=Path, help="Prepared single-episode scene directory")
    source.add_argument("--scripted", action="store_true", help=argparse.SUPPRESS)
    replay_group.add_argument(
        "--episode", type=_nonnegative, help="Episode index for --from-dataset (default: 0)"
    )

    collect = commands.add_parser("collect", help="Generate a local LeRobot v3 dataset")
    collect.add_argument("task", nargs="?", choices=TASKS, help="Task name (omit with --recipe)")
    collect.add_argument("--output", type=Path, required=True, help="New output dataset directory")
    collect.add_argument(
        "--recipe", type=Path, help="JSON or YAML batch recipe instead of a single task"
    )
    collect.add_argument("--episodes", type=int, help="Number of episodes to collect (default: 1)")
    collect.add_argument("--max-attempts", type=int, help="Attempts per episode (default: 1)")
    fmt_group = collect.add_argument_group("dataset format and cameras")
    fmt_group.add_argument(
        "--cameras",
        choices=("workspace", "alohamini4"),
        help="color-sort/mug-tree default to alohamini4, other tasks to workspace",
    )
    fmt_group.add_argument(
        "--coordinates",
        choices=("host", "urdf"),
        help="18 Host fields (color-sort/mug-tree default) or 15 physical joints",
    )
    fmt_group.add_argument(
        "--camera-rig",
        help="Calibration for alohamini4: 'default', calibration directory, or scene JSON",
    )

    generate = commands.add_parser("generate", help="Print reproducible tabletop placements")
    generate.add_argument("task", nargs="?", choices=TASKS, default="push")
    generate.add_argument("--episodes", type=int, help="Number of layouts to print (default: 1)")

    for sub in (demo, collect):
        prop_group = sub.add_argument_group("optional visual prop")
        prop_group.add_argument(
            "--visual-usd", type=Path, help="USD with a visual prop in tabletop coordinates"
        )
        prop_group.add_argument(
            "--visual-prim", help="Absolute source prim of the prop, e.g. /World/cup"
        )
    for sub in (generate, collect, demo):
        _add_seed_args(sub)
        _add_sort_group(sub)
    for sub in (prepare, generate, collect, demo):
        sub.add_argument("--asset-dir", type=Path, help="Directory for the prepared printed kits")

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
    if args.operation == "collect":
        if args.recipe is not None:
            if any(
                v is not None and v is not False
                for k, v in vars(args).items()
                if k not in {"operation", "recipe", "output"}
            ):
                parser.error("With --recipe, specify all collection options in the recipe")
            from .recipe import collect_recipe

            print(json.dumps(collect_recipe(args.recipe, args.output), indent=2))
            return 0
        if args.task is None:
            parser.error("Select a task or use --recipe")

    sort = None
    from_dataset = args.operation == "demo" and args.from_dataset is not None
    if args.operation == "demo":
        if args.episode is not None and not from_dataset:
            parser.error("--episode requires --from-dataset")
        if from_dataset:
            conflicts = (
                args.task is not None
                or args.seed is not None
                or args.ordinal is not None
                or args.regime is not None
                or args.prefill is not None
                or args.basket_order is not None
                or args.handover_blocks is not None
                or args.vary_handover
                or args.variation is not None
            )
            if conflicts:
                parser.error(
                    "With --from-dataset, the task and layout come from meta/simulation.json"
                )
            args.task, args.seed, args.ordinal, sort = _load_episode_spec(
                args.from_dataset, args.episode or 0
            )
        elif args.task is None:
            parser.error("Select a task or use --from-dataset")

    if args.operation in ("generate", "demo", "collect") and not from_dataset:
        args.seed = args.seed or 0
        args.ordinal = args.ordinal or 0
        if args.operation != "demo":
            args.episodes = 1 if args.episodes is None else args.episodes
            if args.episodes < 1:
                parser.error("--episodes must be positive")
        replay = args.operation == "demo" and (args.replay or args.recording)
        if args.task == "color-sort" and not replay:
            from .color_sort import SortOptions

            sort = SortOptions(
                regime=args.regime or SortOptions.regime,
                prefill=args.prefill or SortOptions.prefill,
                basket_order=args.basket_order or SortOptions.basket_order,
                handover_blocks=args.handover_blocks or SortOptions.handover_blocks,
                vary_handover=args.vary_handover,
                variation=args.variation or 0,
            )
        elif (
            args.regime
            or args.prefill
            or args.basket_order
            or args.handover_blocks
            or args.vary_handover
            or args.variation is not None
        ):
            parser.error("Sorting options require a generated color-sort scene")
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
            args.asset_dir,
            tangram=args.tangram,
            blocks=args.blocks,
            basket=args.basket,
            mug_tree=args.mug_tree,
            mug=args.mug,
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
            sort=sort,
            cameras=args.cameras,
            coordinates=args.coordinates,
            camera_rig=args.camera_rig,
            max_attempts=1 if args.max_attempts is None else args.max_attempts,
        )
    else:
        from .scene import make_scene

        if args.operation == "generate":
            result = [
                make_scene(
                    args.task, args.seed, args.ordinal + i, args.asset_dir, sort
                ).description()
                for i in range(args.episodes)
            ]
        else:
            from .runtime import open_world
            from .tasks import rollout
            from .viewer import wait_for_viewer_close

            scene = make_scene(args.task, args.seed, args.ordinal, args.asset_dir, sort)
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

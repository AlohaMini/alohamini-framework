"""Collect policy interactions and score sealed episodes."""

import argparse
import json
import re
from pathlib import Path

from alohamini.apps.collection.native import CollectionConfig


def _add_rlt_arguments(collect):
    collect.add_argument(
        "--config", help="Optional default collection config; CLI flags take precedence"
    )
    collect.add_argument(
        "--policy.path", "--checkpoint", dest="checkpoint", help="Base checkpoint directory"
    )
    collect.add_argument("--task", help="Policy task prompt")
    collect.add_argument("--host", help="Host address")
    collect.add_argument("--robot_model", "--robot-model", dest="robot_model", help="Robot model")
    collect.add_argument("--device", help="Inference device, e.g. cuda")
    collect.add_argument("--fps", type=float, help="Control frequency; must match checkpoint")
    collect.add_argument("--chunk-size", dest="chunk_size", type=int, help="Steps per action chunk")
    collect.add_argument(
        "--fixed-dimensions",
        nargs="+",
        metavar="DIM",
        help="Use fixed targets saved in the checkpoint, e.g. arm_right lift_axis",
    )
    collect.add_argument("--policy.n_action_steps", dest="execution_steps", type=int)
    collect.add_argument(
        "--max-joint-velocity-deg-s",
        type=float,
        help="Joint velocity limit during manual handover (default 60 deg/s)",
    )
    collect.add_argument(
        "--return-to-start",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Return controlled joints to the episode start before scoring",
    )
    collect.add_argument("--left-port", help="Left leader serial port")
    collect.add_argument("--right-port", help="Right leader serial port")
    collect.add_argument("--leader-id", help="Leader calibration ID")
    collect.add_argument("--calibration-dir", help="Leader calibration directory")
    collect.add_argument("--output-dir", help="Directory for saving episodes")
    collect.add_argument("--token-checkpoint", help="Frozen token encoder paired with AC weights")
    collect.add_argument(
        "--actor-checkpoint",
        help="Offline actor weights used when toggling residual control with 'c'",
    )
    collect.add_argument(
        "--gate-checkpoint",
        help="Phase classifier gate for automatic residual-phase entry and exit",
    )
    collect.add_argument("--gate-enter-threshold", type=float)
    collect.add_argument("--gate-exit-threshold", type=float)
    collect.add_argument("--gate-confirmations", type=int)
    collect.add_argument(
        "--gripper-exit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Exit residual control phase on gripper opening (off by default)",
    )
    collect.add_argument(
        "--gripper-exit-field", help="Gripper position field used for release exit"
    )
    collect.add_argument(
        "--gripper-exit-open-pct", type=float, help="Gripper open threshold for exit (default 24%%)"
    )
    collect.add_argument(
        "--gripper-exit-closed-pct",
        type=float,
        help="Upper bound for confirming grasp before release exit (default 18%%)",
    )
    collect.add_argument(
        "--gripper-exit-confirmations",
        type=int,
        help="Consecutive feedback samples required (default 3)",
    )
    collect.add_argument(
        "--resume", action="store_true", help="Verify collection config and append more episodes"
    )
    collect.add_argument(
        "--learned-action-names", nargs="+", help="Action coordinate names or arm groups"
    )


def main(argv):
    parser = argparse.ArgumentParser(prog="alohamini collect")
    from alohamini.apps.collection.dagger import add_dagger_arguments, pop_dagger_options
    from alohamini.apps.policy_cli import add_policy_arguments, run_policy

    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("scored", help="Collect full scored episodes with a native policy")
    run.add_argument("--policy.path", dest="checkpoint", required=True)
    from alohamini.rl.qplanning.configuration import add_planner_options

    add_planner_options(run)
    run.add_argument("--task", required=True)
    run.add_argument("--host", default=CollectionConfig.host)
    run.add_argument("--robot-model", "--robot_model", default=CollectionConfig.robot_model)
    run.add_argument("--device", default=CollectionConfig.device)
    run.add_argument(
        "--calibration-mode",
        choices=("strict", "normalized", "legacy_normalized"),
        default="strict",
    )
    run.add_argument(
        "--goal-images", type=json.loads, help="JSON mapping from camera name to goal image path"
    )
    run.add_argument(
        "--intervention",
        nargs="?",
        const="both",
        choices=("left", "right", "both"),
        help="Enable relative handover for left, right, or both arms",
    )
    run.add_argument("--left-port", default=CollectionConfig.left_port)
    run.add_argument("--right-port", default=CollectionConfig.right_port)
    run.add_argument("--leader-id")
    run.add_argument("--calibration-dir")
    run.add_argument("--resume", action="store_true")
    score = commands.add_parser("score", help="Submit a reward for a sealed episode")
    score.add_argument("--episode", required=True)
    score.add_argument("--reward", type=int, choices=(0, 1), required=True)
    for cmd in (run, score):
        cmd.add_argument("--output-dir", required=True)
    dagger = commands.add_parser(
        "dagger", help="Intervene during policy execution and save human correction segments"
    )
    add_policy_arguments(dagger, dataset_required=True)
    add_dagger_arguments(dagger)
    rlt = commands.add_parser(
        "rlt", help="Collect scored episodes with base reference actions and phase labels"
    )
    _add_rlt_arguments(rlt)
    parsed = parser.parse_args(argv)
    if parsed.command == "rlt":
        from alohamini.apps.collection.rlt import run as collect_rlt
        from alohamini.rl.rlt.config import RLTConfig

        overrides = RLTConfig.overrides(vars(parsed))
        if not parsed.config and not {"checkpoint", "task", "output_dir"} <= overrides.keys():
            rlt.error("Collection requires --policy.path, --task, and --output-dir, or --config")
        collect_rlt(RLTConfig.read(parsed.config, **overrides), resume=parsed.resume)
        return 0
    args = vars(parsed)
    if parsed.command == "dagger":
        config = pop_dagger_options(args)
        return run_policy(args, dagger=config)
    command = args.pop("command")
    root = Path(args["output_dir"]).expanduser().resolve()
    if command == "scored":
        from alohamini.apps.collection.native import worker
        from alohamini.apps.collection.scored_session import run as collect
        from alohamini.rl.qplanning.configuration import pop_planner_options

        args["planner_options"] = pop_planner_options(args)
        resume = args.pop("resume")
        args["output_dir"] = str(root)
        collect(CollectionConfig(**args), worker=worker, resume=resume)
    else:
        from alohamini.datasets.experience.storage import RunLock, commit_episode
        from alohamini.datasets.experience.v3 import export_v3
        from alohamini.datasets.v3_extensions import collection_layout

        if not re.fullmatch("[0-9a-f]{32}", args["episode"]):
            parser.error("--episode requires a 32-character hexadecimal episode ID")
        with RunLock(root / "control.lock"):
            layout = collection_layout(root)
            commit_episode(
                root / "pending" / args["episode"], args["reward"], validate=layout.validate
            )
        export_v3(root, layout=layout)
    return 0

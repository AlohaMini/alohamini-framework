"""Launch an interactive agent in the environment that owns the robot."""

import argparse
import json
import os
import sys
from contextlib import ExitStack, nullcontext
from importlib.util import find_spec
from pathlib import Path

from alohamini.agents.fast_rua import LOCAL_MODELS, add_source_argument, local_model_path
from alohamini.agents.registry import AGENTS
from alohamini.model import robot_models
from alohamini.model.cameras import CAMERA_NAMES
from alohamini.paths import WorkspacePaths


def _parser():
    parser = argparse.ArgumentParser(prog="alohamini agent")
    commands = parser.add_subparsers(dest="operation", required=True)
    score = commands.add_parser("score", help="Review one completed Host control episode")
    score.add_argument("episode", type=Path)
    score.add_argument("--outcome", choices=("success", "failure"), required=True)
    run = commands.add_parser("run", help="Run and record one episode")
    run.add_argument("--agent", choices=AGENTS, default="fast_rua")
    add_source_argument(run)
    run.add_argument("--backend", choices=("embodichain", "host"), default="embodichain")
    run.add_argument(
        "--viewer", action="store_true", help="Show the live EmbodiChain window until closed"
    )
    run.add_argument("--host", help="Native Host address")
    run.add_argument("--robot_model", choices=robot_models())
    run.add_argument(
        "--camera",
        action="append",
        metavar="ROLE=NAME",
        help="Map an agent camera to a Host camera, e.g. head=forward",
    )
    run.add_argument("--calibration", type=Path)
    run.add_argument(
        "--allow-motion", action="store_true", help="Enable calibrated Host arm control"
    )
    run.add_argument("--skills", type=Path, help="JSON mapping of permitted native checkpoints")
    run.add_argument("--task", required=True)
    run.add_argument("--instruction", help="Language instruction for the model")
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="Model served by the gateway")
    mode.add_argument(
        "--local-model",
        type=local_model_path,
        metavar="NAME_OR_PATH",
        help=(
            f"Local Fast-RUA directory or workspace preset ({', '.join(LOCAL_MODELS)}). "
            "4B, 9B and 27B select SFT. Download weights before running."
        ),
    )
    run.add_argument("--model-python", type=Path, default=Path(sys.executable))
    run.add_argument("--lora", type=Path, help="Fast-RUA LoRA directory for --local-model")
    run.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run.add_argument("--load-in-4bit", action="store_true")
    run.add_argument(
        "--vision-on-cpu", action="store_true", help="Run the local vision encoder on CPU"
    )
    mode.add_argument("--program", type=Path, help="Local demonstration with # %% cells")
    mode.add_argument(
        "--expert", action="store_true", help="Generate and replay a simulation demonstration"
    )
    run.add_argument("--episodes", type=int, default=1, help="Consecutive seeds for --expert")
    run.add_argument("--api-base")
    run.add_argument("--sam3-url")
    run.add_argument(
        "--metric3d-url", help="Enable monocular estimates in simulation or read-only Host sessions"
    )
    run.add_argument("--output-dir", type=Path)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--asset-dir", type=Path)
    run.add_argument("--max-turns", type=int, default=40)
    run.add_argument("--max-calls", type=int, default=200)
    return parser


def _backend(args):
    if args.backend == "host":
        from alohamini.agents.backends.host import Backend as Host

        return Host(
            args.host,
            args.robot_model,
            cameras=args.camera,
            calibration=args.calibration,
            allow_motion=args.allow_motion,
        )
    from alohamini_embodichain.agent import Backend

    return Backend(task=args.task, seed=args.seed, asset_dir=args.asset_dir, viewer=args.viewer)


def _run(args, *, demonstration=None):
    from alohamini.agents.cells import Cells
    from alohamini.agents.fast_rua.adapter import Program
    from alohamini.agents.runtime import run_episode
    from alohamini.agents.session import record_episode
    from alohamini.agents.tools import RobotTools
    from alohamini.agents.vision import Vision

    harness = args.source.expanduser().resolve() / "harness" / "src"
    if not (harness / "rua_harness" / "kernel" / "worker.py").is_file():
        raise ValueError(
            f"Fast-RUA harness unavailable at {harness}. Set --source to the Fast-RUA checkout."
        )
    root = (args.output_dir or WorkspacePaths().runs / "agents").expanduser().resolve()
    instruction = args.instruction or args.task
    metadata = {
        "bench": args.backend,
        "task": args.task,
        "seed": args.seed,
        "instruction": instruction,
        "agent": args.agent,
        "model": str(args.local_model) if args.local_model else args.model,
        "program": args.program.name if args.program else None,
    }
    if demonstration is not None:
        metadata["expert"] = True
    if args.lora:
        metadata["lora"] = str(args.lora.expanduser().resolve())
    if args.backend == "host":
        metadata.update(
            robot_model=args.robot_model, cameras=args.camera, allow_motion=args.allow_motion
        )
    with ExitStack() as display, ExitStack() as stack:
        sys.path.insert(0, str(harness))
        stack.callback(sys.path.remove, str(harness))
        if demonstration is not None:
            agent = Program(cells=demonstration)
        elif args.program:
            agent = Program(args.program.expanduser())
        elif args.local_model:
            from alohamini.agents.fast_rua.local import LocalFastRua

            agent = LocalFastRua(
                args.local_model.expanduser().resolve(),
                python=args.model_python.expanduser().absolute(),
                device=args.device,
                load_in_4bit=args.load_in_4bit,
                vision_on_cpu=args.vision_on_cpu,
                lora=args.lora,
            )
            stack.callback(agent.close)
        else:
            agent = AGENTS[args.agent](args.api_base, args.model)
            stack.callback(agent.close)
        estimator = None
        if args.metric3d_url:
            from alohamini.perception.depth_service import Metric3DClient

            estimator = Metric3DClient(args.metric3d_url)
            metadata["depth_estimator"] = estimator.source
        vision = Vision(args.sam3_url, estimator=estimator)
        stack.callback(vision.close)
        with record_episode(root, metadata) as (session, result):
            with ExitStack() as episode:
                # Keep only the displayed world alive after recording and model teardown.
                backend = (display if args.viewer else episode).enter_context(_backend(args))
                if not args.instruction and args.backend == "embodichain":
                    instruction = result["instruction"] = getattr(backend, "instruction", args.task)
                if hasattr(backend, "action_contract"):
                    result["action_contract"] = backend.action_contract()
                skills = None
                if args.skills:
                    from alohamini.agents.skills import PolicySkills

                    skills = PolicySkills(
                        args.skills, backend, robot_model=args.robot_model, device=args.device
                    )
                    stack.callback(skills.close)
                tools = RobotTools(
                    backend,
                    vision,
                    instruction,
                    max_calls=args.max_calls,
                    skills=skills,
                    observe=session.observe,
                )
                worker = (
                    Cells(harness, tools.dispatch) if args.agent == "fast_rua" else nullcontext()
                )
                with worker as cells:
                    result.update(
                        run_episode(agent, tools, cells, session, max_turns=args.max_turns)
                    )
        if args.viewer:
            sys.stdout.flush()
            display.callback(backend.wait_for_viewer_close)
        return 2 if result["success"] is False else 0


def _demonstrate(args):
    from alohamini_embodichain.demonstrations import DemonstrationFailed, demonstration

    successes = 0
    for seed in range(args.seed, args.seed + args.episodes):
        try:
            cells = demonstration(args.task, seed, args.asset_dir)
        except DemonstrationFailed as exc:
            print(f"Seed {seed}: {exc}", file=sys.stderr)
            continue
        episode = argparse.Namespace(**vars(args))
        episode.seed = seed
        if _run(episode, demonstration=cells) == 0:
            successes += 1
    print(json.dumps({"attempted": args.episodes, "successful": successes}))
    return 0 if successes == args.episodes else 2


def main(argv, *, in_simulator=False):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.operation == "score":
        from alohamini.agents.session import score_episode

        score_episode(args.episode, args.outcome)
        return 0
    if args.expert and (args.backend != "embodichain" or args.agent != "fast_rua"):
        parser.error("--expert requires Fast-RUA simulation")
    if args.expert and args.task != "tangram":
        parser.error("--expert requires --task tangram")
    if args.episodes < 1 or (args.episodes != 1 and not args.expert):
        parser.error("Use --expert with a positive --episodes count for batch collection")
    if args.expert and (args.seed < 0 or args.seed + args.episodes > 2**32):
        parser.error("Expert seeds must be between 0 and 4294967295")
    if args.lora and (not args.local_model or args.load_in_4bit):
        parser.error("--lora requires --local-model without --load-in-4bit")
    if args.skills and (args.backend != "host" or not args.allow_motion):
        parser.error("Policy execution requires --backend host --allow-motion")
    if args.metric3d_url and args.allow_motion:
        parser.error("Monocular estimates are available only in simulation or read-only sessions")
    if args.backend == "host":
        if args.viewer:
            parser.error("--viewer requires --backend embodichain")
        if not args.host or not args.robot_model:
            parser.error("Host sessions require --host and --robot_model")
        if args.allow_motion and not args.calibration:
            parser.error("Host motion requires --calibration")
        cameras = {}
        for mapping in args.camera or ["head=forward"]:
            role, _, name = mapping.partition("=")
            if not role.isidentifier() or name not in CAMERA_NAMES:
                parser.error(f"Invalid --camera {mapping!r}, expected ROLE=NAME")
            if role in cameras or name in cameras.values():
                parser.error("Each camera and role must be unique")
            cameras[role] = name
        if "head" not in cameras:
            parser.error("Map a head camera with --camera head=NAME")
        args.camera = cameras
    elif args.host or args.robot_model or args.allow_motion or args.camera or args.calibration:
        parser.error("Host options require --backend host")
    if not 1 <= args.max_turns <= 1000 or not 1 <= args.max_calls <= 10000:
        parser.error("Expected 1–1000 turns and 1–10000 tool calls")
    if bool(args.model) != bool(args.api_base):
        parser.error("Supply both --model and --api-base for model inference")
    if (args.local_model or args.program) and args.agent != "fast_rua":
        parser.error("Use --model and --api-base for structured agents")
    if (args.load_in_4bit or args.vision_on_cpu) and (
        not args.local_model or args.device != "cuda"
    ):
        parser.error("4-bit loading and CPU vision offload require --local-model and CUDA")
    if (
        args.backend == "embodichain"
        and not in_simulator
        and (
            os.environ.get("ALOHAMINI_EMBODICHAIN_PYTHON")
            or find_spec("alohamini_embodichain") is None
        )
    ):
        from alohamini.simulation.cli import run_in_simulator

        if args.local_model:
            argv = [*argv, "--model-python", str(args.model_python.expanduser().absolute())]
        return run_in_simulator("alohamini.agents.cli", argv)
    return _demonstrate(args) if args.expert else _run(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:], in_simulator=True))
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        sys.exit(f"alohamini agent: {exc}")

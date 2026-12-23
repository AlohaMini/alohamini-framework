"""Launch an interactive agent in the environment that owns the robot."""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path

from alohamini.agents import fast_rua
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
    mcp = commands.add_parser(
        "mcp",
        help="Start a persistent single-step MCP stdio server for external agents (e.g. Skydive)",
    )
    mcp.add_argument("--backend", choices=("host", "embodichain"), default="host")
    mcp.add_argument("--viewer", action="store_true", help="Show the live EmbodiChain window")
    mcp.add_argument("--host", help="Native Host address")
    mcp.add_argument("--robot_model", choices=robot_models())
    mcp.add_argument(
        "--camera",
        action="append",
        metavar="ROLE[=NAME]",
        help="EmbodiChain: add left_wrist or right_wrist to head. Host: map ROLE=NAME. Repeatable.",
    )
    mcp.add_argument(
        "--calibration",
        help="Calibration YAML path, or 'default' for workspace/bundled model calibration",
    )
    mcp.add_argument(
        "--allow-motion",
        action="store_true",
        help="Enable physical Host whole-body control (--calibration is optional)",
    )
    mcp.add_argument("--skills", type=Path, help="JSON mapping of permitted native checkpoints")
    mcp.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    mcp.add_argument("--sam3-url")
    mcp.add_argument("--task", default="reach")
    mcp.add_argument("--seed", type=int, default=42)
    mcp.add_argument("--asset-dir", type=Path)
    mcp.add_argument("--max-calls", type=int, default=2000)

    run = commands.add_parser("run", help="Run and record one episode")
    run.add_argument("--agent", choices=AGENTS, default="fast_rua")
    run.add_argument("--backend", choices=("embodichain", "host"), default="embodichain")
    run.add_argument(
        "--viewer", action="store_true", help="Show the live EmbodiChain window until closed"
    )
    run.add_argument("--host", help="Native Host address")
    run.add_argument("--robot_model", choices=robot_models())
    run.add_argument(
        "--camera",
        action="append",
        metavar="ROLE[=NAME]",
        help="EmbodiChain: add left_wrist or right_wrist to head. Host: map ROLE=NAME. Repeatable.",
    )
    run.add_argument(
        "--calibration",
        help="Calibration YAML path, or 'default' for workspace/bundled model calibration",
    )
    run.add_argument(
        "--allow-motion",
        action="store_true",
        help="Enable physical Host arm control (operator supervision; --calibration is optional)",
    )
    run.add_argument("--skills", type=Path, help="JSON mapping of permitted native checkpoints")
    run.add_argument("--task", required=True)
    run.add_argument("--instruction", help="Language instruction for the model")
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="Model served by the gateway")
    mode.add_argument(
        "--local-model",
        type=fast_rua.local_model_path,
        metavar="NAME_OR_PATH",
        help=(
            f"Local Fast-RUA directory or workspace preset ({', '.join(fast_rua.LOCAL_MODELS)}). "
            "4B, 9B and 27B select SFT. Download weights before running."
        ),
    )
    run.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    mode.add_argument("--program", type=Path, help="Run a custom Python script with # %%%% cells")
    run.add_argument(
        "--no-sandbox",
        action="store_true",
        help="Run a trusted --program script in-process without Linux Landlock isolation",
    )
    mode.add_argument(
        "--expert",
        action="store_true",
        help="Run a bundled script for reach, push or color-sort (no model)",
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

    rua = run.add_argument_group("Fast-RUA")
    rua.add_argument("--model-python", type=Path, default=Path(sys.executable))
    rua.add_argument("--lora", type=Path, help="Fast-RUA LoRA directory for --local-model")
    rua.add_argument("--load-in-4bit", action="store_true")
    rua.add_argument(
        "--vision-on-cpu", action="store_true", help="Run the local vision encoder on CPU"
    )
    rua.add_argument(
        "--no-chat-template-kwargs",
        action="store_true",
        help="Omit the vLLM chat_template_kwargs field for strict Fast-RUA gateways",
    )
    rua.add_argument("--source", type=Path, help="Fast-RUA source checkout")
    rua.add_argument("--temperature", type=float, help="Sampling temperature (0 for greedy)")
    rua.add_argument("--top-p", type=float, help="Nucleus sampling probability")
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

    return Backend(
        task=args.task,
        seed=args.seed,
        asset_dir=args.asset_dir,
        viewer=args.viewer,
        cameras=args.camera,
    )


def _run(args):
    root = (args.output_dir or WorkspacePaths().runs / "agents").expanduser().resolve()
    instruction = args.instruction or args.task
    metadata = {
        "bench": args.backend,
        "task": args.task,
        "seed": args.seed,
        "instruction": instruction,
        "agent": "program" if args.program else args.agent,
        "model": str(args.local_model) if args.local_model else args.model,
        "program": args.program.name if args.program else None,
    }
    if args.expert:
        metadata["expert"] = True
    if args.lora:
        metadata["lora"] = str(args.lora.expanduser().resolve())
    if args.backend == "host":
        metadata.update(
            robot_model=args.robot_model, cameras=args.camera, allow_motion=args.allow_motion
        )
    if not args.program and args.agent == "fast_rua":
        return AGENTS[args.agent].run(args, _backend, root, metadata)

    from alohamini.agents.cells import Cells, LocalCells, Program
    from alohamini.agents.runtime import run_episode
    from alohamini.agents.session import record_episode
    from alohamini.agents.tools import RobotTools
    from alohamini.agents.vision import Vision

    with ExitStack() as display, ExitStack() as stack:
        vision = Vision(args.sam3_url)
        stack.callback(vision.close)
        vision.check_ready()
        metadata["segmentation"] = "sam3" if args.sam3_url else "colour"
        if args.program:
            agent = Program(args.program.expanduser())
        else:
            agent = AGENTS[args.agent](args.api_base, args.model)
            stack.callback(agent.close)
        if args.metric3d_url:
            from alohamini.perception.depth_service import Metric3DClient

            vision.estimator = Metric3DClient(args.metric3d_url)
            metadata["depth_estimator"] = vision.estimator.source
        with record_episode(root, metadata) as (session, result):
            with ExitStack() as episode:
                # Keep only the displayed world alive after recording and model teardown.
                backend = (display if args.viewer else episode).enter_context(_backend(args))
                if not args.instruction and args.backend == "embodichain":
                    instruction = result["instruction"] = getattr(backend, "instruction", args.task)
                if args.backend == "embodichain" and hasattr(backend, "camera_sources"):
                    result["cameras"] = backend.camera_sources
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
                if args.program:
                    if args.no_sandbox:
                        worker = LocalCells(tools.dispatch)
                    else:
                        worker = Cells(tools.dispatch)
                        try:
                            worker = episode.enter_context(worker)
                        except RuntimeError as exc:
                            if "Cell isolation unavailable" not in str(exc):
                                raise
                            print(
                                f"alohamini agent: {exc}; running trusted --program in-process.",
                                file=sys.stderr,
                            )
                            worker = episode.enter_context(LocalCells(tools.dispatch))
                        else:
                            pass
                        result.update(
                            run_episode(agent, tools, worker, session, max_turns=args.max_turns)
                        )
                        worker = None
                    if worker is not None:
                        with worker as cells:
                            result.update(
                                run_episode(agent, tools, cells, session, max_turns=args.max_turns)
                            )
                else:
                    result.update(
                        run_episode(agent, tools, None, session, max_turns=args.max_turns)
                    )
        if args.viewer:
            sys.stdout.flush()
            display.callback(backend.wait_for_viewer_close)
        return 2 if result["success"] is False else 0


def _demonstrate(args):
    from alohamini_embodichain.demonstrations import demonstration

    program = demonstration(args.task)
    successes = 0
    for seed in range(args.seed, args.seed + args.episodes):
        episode = argparse.Namespace(**vars(args))
        episode.program = program
        episode.seed = seed
        if _run(episode) == 0:
            successes += 1
    print(json.dumps({"attempted": args.episodes, "successful": successes}))
    return 0 if successes == args.episodes else 2


def _mcp(args):
    from alohamini.agents.mcp_server import AlohaMiniMcpServer, serve_stdio
    from alohamini.agents.tools import RobotTools
    from alohamini.agents.vision import Vision

    with ExitStack() as stack:
        vision = Vision(args.sam3_url)
        stack.callback(vision.close)
        vision.check_ready()
        backend = stack.enter_context(_backend(args))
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
            getattr(backend, "instruction", args.task),
            max_calls=args.max_calls,
            skills=skills,
        )
        tools.refresh()
        allow_motion = bool(args.allow_motion) if args.backend == "host" else True
        server = AlohaMiniMcpServer(
            tools, backend_name=args.backend, allow_motion=allow_motion
        )
        return serve_stdio(server)


def _validate_backend_args(parser, args, *, rua=False):
    if args.skills and (args.backend != "host" or not args.allow_motion):
        parser.error("Policy execution requires --backend host --allow-motion")
    if args.backend == "host":
        if args.viewer:
            parser.error("--viewer requires --backend embodichain")
        if not args.host or not args.robot_model:
            parser.error("Host sessions require --host and --robot_model")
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
    elif args.host or args.robot_model or args.allow_motion or args.calibration:
        parser.error("Host options require --backend host")
    else:
        roles = args.camera or (fast_rua.SIM_CAMERAS if rua else ("head",))
        if len(set(roles)) != len(roles) or set(roles) - {"head", "left_wrist", "right_wrist"}:
            parser.error("Use each EmbodiChain camera at most once: head, left_wrist, right_wrist")
        args.camera = tuple(dict.fromkeys(["head", *roles]))


def main(argv, *, in_simulator=False):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.operation == "score":
        from alohamini.agents.session import score_episode

        score_episode(args.episode, args.outcome)
        return 0
    if args.operation == "mcp":
        _validate_backend_args(parser, args, rua=False)
        if not 1 <= args.max_calls <= 100000:
            parser.error("Expected 1–100000 MCP tool calls")
        if (
            args.backend == "embodichain"
            and not in_simulator
            and (
                os.environ.get("ALOHAMINI_EMBODICHAIN_PYTHON")
                or find_spec("alohamini_embodichain") is None
            )
        ):
            from alohamini.simulation.cli import run_in_simulator

            return run_in_simulator("alohamini.agents.cli", argv)
        return _mcp(args)
    rua = args.agent == "fast_rua" and not (args.program or args.expert)
    if args.no_sandbox and not args.program:
        parser.error("--no-sandbox is only allowed with trusted --program scripts")
    if args.no_chat_template_kwargs and not (rua and args.model and args.api_base):
        parser.error(
            "--no-chat-template-kwargs requires a Fast-RUA gateway (--model and --api-base)"
        )
    if not rua and any(x is not None for x in (args.source, args.temperature, args.top_p)):
        parser.error("--source, --temperature and --top-p require a Fast-RUA model")
    if rua and (args.skills or args.metric3d_url):
        parser.error("Use --skills and --metric3d-url with scripts, structured agents or MCP")
    if args.temperature is not None and not 0 <= args.temperature <= 2:
        parser.error("--temperature must be between 0 and 2")
    if args.top_p is not None and not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    if args.expert and (args.backend != "embodichain" or args.agent != "fast_rua"):
        parser.error("--expert requires EmbodiChain script mode")
    if args.episodes < 1 or (args.episodes != 1 and not args.expert):
        parser.error("Use --expert with a positive --episodes count for batch collection")
    if args.expert and (args.seed < 0 or args.seed + args.episodes > 2**32):
        parser.error("Expert seeds must be between 0 and 4294967295")
    if args.lora and (not args.local_model or args.load_in_4bit):
        parser.error("--lora requires --local-model without --load-in-4bit")
    if args.metric3d_url and args.allow_motion:
        parser.error("Monocular estimates are available only in simulation or read-only sessions")
    _validate_backend_args(parser, args, rua=rua)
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

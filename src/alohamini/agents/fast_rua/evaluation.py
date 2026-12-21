"""Launch the official Fast-RUA benchmarks and validate the simulator verdict."""

import json
import os
import subprocess

from . import IMAGES_LOW, IMAGES_MAX, MAX_TURNS, upstream_entry


def evaluate_benchmark(args, root, python, out, env):
    """Run an upstream benchmark in its own interpreter and check the recorded verdict."""
    upstream_entry(root, "evaluation")
    env["OPENAI_API_KEY"] = env.pop("FAST_RUA_API_KEY", "local")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(root / "harness/src"), env.get("PYTHONPATH")])
    )
    cmd = [
        str(python),
        "-u",
        "-m",
        "rua_harness.benches.run",
        "--bench",
        args.bench,
        "--task",
        args.task,
        "--seed",
        str(args.seed),
        "--out",
        str(out),
        "--python",
        str(args.sim_python.expanduser().absolute()),
    ]
    if args.profile:
        cmd += ["--profile", args.profile]
    # Match examples/eval/eval_<bench>.sh. RoboCasa sets limits per task.
    settings = [
        "api=openai",
        f"api_base={args.api_base}",
        f"model={args.model}",
        f"sam3_url={args.sam3_url}",
        "api_key_file=",
        "responses=false",
        "stream=false",
        "reasoning_effort=",
        "skills=false",
        f"images_max={IMAGES_MAX}",
        f"images_low={IMAGES_LOW}",
        "depth=false" if args.bench == "robotwin" else "depth=true",
    ]
    if args.bench in ("libero", "robolab"):
        settings += ["max_turns=60", "budget_s=1800"]
    elif args.bench == "robotwin":
        settings += [f"max_turns={MAX_TURNS}", "budget_s=7200"]
    for option in settings:
        cmd += ["--set", option]

    # Only RoboLab reports task failure via the subprocess exit code.
    record = None
    with subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE, text=True) as runner:
        for line in runner.stdout:
            print(line, end="", flush=True)
            if line.lstrip().startswith("{"):
                try:
                    summary = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(summary.get("record"), str):
                    record = summary["record"]
        status = runner.wait()
    if status:
        return status
    if not record:
        raise RuntimeError("Fast-RUA did not report an episode directory")
    result_path = (root / record / "result.json").resolve()
    if not result_path.is_relative_to(out):
        raise RuntimeError(f"Unexpected Fast-RUA result path: {result_path}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or type(result.get("success")) is not bool:
        raise ValueError(f"Invalid Fast-RUA verdict in {result_path}")
    valid = result.get("infrastructure_valid", args.bench != "robolab")
    return 0 if valid is True and result["success"] else 2

"""Fast-RUA language-agent training and simulator evaluation."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from alohamini.agents.fast_rua import add_source_argument, local_model_path
from alohamini.paths import WorkspacePaths


def _parse_args(argv, evaluate):
    parser = argparse.ArgumentParser(
        prog=f"alohamini {'evaluate' if evaluate else 'train'} fast_rua"
    )
    add_source_argument(parser)
    parser.add_argument(
        "--python", type=Path, default=Path(sys.executable), help="Harness or SFT interpreter"
    )
    parser.add_argument("--output_dir", type=Path, required=not evaluate)
    if evaluate:
        parser.add_argument(
            "--bench", required=True, choices=["libero", "robocasa", "robotwin", "robolab"]
        )
        parser.add_argument("--task", required=True)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--sim-python", required=True, type=Path)
        parser.add_argument("--api-base", required=True)
        parser.add_argument("--model", required=True)
        parser.add_argument("--sam3-url", required=True)
        parser.add_argument("--profile", choices=["libero", "libero_robotiq"])
    else:
        stage = parser.add_subparsers(dest="stage", required=True)
        export = stage.add_parser("export", help="Convert successful tool calls to SFT decisions")
        export.add_argument("--episodes-dir", type=Path, action="append", required=True)
        export.add_argument("--val-ratio", type=float, default=0.01)
        export.add_argument("--seed", type=int, default=42)
        index = stage.add_parser("index", help="Index the training split in --output_dir")
        index.add_argument(
            "--model", type=local_model_path, required=True, help="Local training processor"
        )
        index.add_argument("--max-length", type=int, default=139264)
        lora = stage.add_parser("lora", help="Fine-tune a local Fast-RUA 4B with LoRA")
        lora.add_argument("--model", type=local_model_path, default="4B")
        lora.add_argument("--dataset", type=Path, required=True)
        lora.add_argument("--steps", type=int, default=100)
        lora.add_argument("--grad-accum", type=int, default=8)
        lora.add_argument("--lr", type=float, default=1e-4)
        lora.add_argument("--rank", type=int, default=16)
        lora.add_argument("--alpha", type=float, default=32.0)
        lora.add_argument("--max-length", type=int, default=16384)
        lora.add_argument("--eval-steps", type=int, default=0, help="Also validate every N updates")
        lora.add_argument("--seed", type=int, default=42)
        lora.set_defaults(device="cuda")
        sft = stage.add_parser("sft")
        sft.add_argument("--size", type=str.upper, choices=["4B", "9B", "27B"], default="27B")
        sft.add_argument("--model", type=Path, required=True)
        sft.add_argument("--dataset", type=Path, required=True)
        sft.add_argument("--teacher", type=Path)
        sft.add_argument("--reference-processor", type=Path)
        sft.add_argument("--config", type=Path)
        sft.add_argument("--check-data", action="store_true")
        rl = stage.add_parser("grpo")
        rl.add_argument("--model", type=Path, required=True)
        rl.add_argument("--work-dir", type=Path, required=True)
        profile = rl.add_mutually_exclusive_group()
        profile.add_argument("--bench", choices=["libero", "libero_robotiq", "embodichain"])
        profile.add_argument("--config", type=Path, help="Upstream LIBERO YAML recipe")
        rl.add_argument("--gpu", choices=["b200", "h100", "gb300"])
        rl.add_argument("--dry-run", action="store_true", help="Print the verl command and exit")
        rl.add_argument("--sam3-url")
        sim = rl.add_argument_group("EmbodiChain")
        sim.add_argument("--sim-python", type=Path)
        sim.add_argument("--sim-gpu", help="Dedicated rendering GPU on each simulator node")
        sim.add_argument("--asset-dir", type=Path)
        sim.add_argument("--tasks", nargs="+", choices=["reach", "push", "color-sort", "tangram"])
        sim.add_argument("--train-seeds", help="Comma-separated seeds and inclusive ranges")
        sim.add_argument("--val-seeds", help="Comma-separated seeds and inclusive ranges")
        sim.add_argument("--server-n", type=int, help="Number of Ray simulator slots")
    args = parser.parse_args(argv)
    if evaluate and args.profile and args.bench != "libero":
        parser.error("--profile requires --bench libero")
    if not evaluate and args.stage == "grpo":
        if args.bench == "embodichain":
            if not args.sim_python:
                parser.error("--bench embodichain requires --sim-python")
        elif any(
            value is not None
            for value in (
                args.sim_python,
                args.sim_gpu,
                args.asset_dir,
                args.tasks,
                args.train_seeds,
                args.val_seeds,
                args.server_n,
            )
        ):
            parser.error("EmbodiChain options require --bench embodichain")
    return args


def _evaluate(args, root, python, out, env):
    _entry(root, "harness/src/rua_harness/benches/run.py")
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
        "images_max=20",
        "images_low=14",
        "depth=false" if args.bench == "robotwin" else "depth=true",
    ]
    if args.bench in ("libero", "robolab"):
        settings += ["max_turns=60", "budget_s=1800"]
    elif args.bench == "robotwin":
        settings += ["max_turns=40", "budget_s=7200"]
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


def _entry(root, path):
    entry = root / path
    if not entry.is_file():
        raise FileNotFoundError(f"Fast-RUA source entry missing: {entry}. Check --source.")
    return entry


def _check_episodes(sources):
    """Keep Python tool targets on one robot action contract across all input roots."""
    reference = None
    expert_seeds = set()
    for source in sources:
        for path in source.rglob("result.json"):
            if not path.with_name("transcript.json").is_file():
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            agent, bench = record.get("agent"), record.get("bench")
            if agent in ("ora", "neso"):
                raise ValueError(f"Cannot export {agent} structured actions as Fast-RUA: {path}")
            if agent != "fast_rua" or bench not in ("host", "embodichain"):
                continue
            if bench == "embodichain" and record.get("expert") and record.get("success"):
                key = (record["task"], record["seed"])
                if key in expert_seeds:
                    raise ValueError(f"Duplicate expert task and seed {key} in {path}")
                expert_seeds.add(key)
            contract = record.get("action_contract")
            if "action_contract" in record and not isinstance(contract, dict):
                raise ValueError(f"Expected an action_contract mapping in {path}")
            if reference is None:
                reference = (path, bench, contract)
                continue
            previous, prior_bench, prior_contract = reference
            if bench != prior_bench:
                raise ValueError(
                    f"Different Fast-RUA benches: {prior_bench} ({previous}), {bench} ({path})"
                )
            if contract != prior_contract:
                raise ValueError(
                    f"Different Fast-RUA action_contract values in {previous} ({prior_contract}) "
                    f"and {path} ({contract})"
                )


def _export(args, root, python, out, env):
    if not 0 < args.val_ratio < 1:
        raise ValueError("--val-ratio must be between 0 and 1")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use an empty export directory: {out}")
    script = _entry(root, "sft/scripts/export_episodes_to_sft.py")
    cmd = [str(python), str(script), "--seed", str(args.seed), "--val-ratio", str(args.val_ratio)]
    sources = []
    for source in args.episodes_dir:
        source = source.expanduser().resolve()
        if not source.is_dir():
            raise FileNotFoundError(f"Episode directory missing: {source}")
        if any(source.is_relative_to(other) or other.is_relative_to(source) for other in sources):
            raise ValueError(
                "Overlapping episode directories could duplicate train/validation data"
            )
        sources.append(source)
        cmd += ["--episodes-dir", str(source)]
    _check_episodes(sources)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish both splits together, never leaving an old index beside new rows.
    with TemporaryDirectory(dir=out.parent) as temp:
        dataset = Path(temp) / "dataset"
        cmd += ["--output-dir", str(dataset)]
        status = subprocess.run(cmd, cwd=root, env=env, check=False).returncode
        if status:
            return status
        if any((dataset / name).stat().st_size == 0 for name in ("train.jsonl", "val.jsonl")):
            raise ValueError(
                "SFT requires nonempty splits. Check successful episodes and --val-ratio"
            )
        dataset.replace(out)
    return 0


def _index(args, root, python, out, env):
    _entry(root, "sft/action_index.py")
    if args.max_length <= 0:
        raise ValueError("--max-length must be positive")
    cmd = [
        str(python),
        "-m",
        "sft.action_index",
        "--data-dir",
        str(out),
        "--model",
        str(args.model.expanduser().resolve()),
        "--max-length",
        str(args.max_length),
    ]
    return subprocess.run(cmd, cwd=root, env=env, check=False).returncode


def _sft(args, root, python, out, env):
    env.update(
        MODEL_PATH=str(args.model.expanduser().resolve()),
        DATA_DIR=str(args.dataset.expanduser().resolve()),
        OUTPUT_DIR=str(out),
        PYTHON_BIN=str(python),
    )
    if args.teacher:
        env["TEACHER_DATA"] = str(args.teacher.expanduser().resolve())
    if args.config:
        env["CONFIG"] = str(args.config.expanduser().resolve())
    if args.size == "27B":
        cmd = ["bash", str(_entry(root, "sft/scripts/run_sft_qwen27b.sh"))]
        if args.reference_processor:
            cmd += ["--reference-processor", str(args.reference_processor.expanduser().resolve())]
    else:
        cmd = ["bash", str(_entry(root, "sft/scripts/run_sft_qwen35.sh")), args.size]
        if args.reference_processor:
            env["REFERENCE_PROCESSOR"] = str(args.reference_processor.expanduser().resolve())
    if args.check_data:
        cmd.append("--check-data")
    return subprocess.run(cmd, cwd=root, env=env, check=False).returncode


def main(argv=None, *, evaluate=False):
    args = _parse_args(argv, evaluate)
    root = args.source.expanduser().resolve()
    env = os.environ.copy()
    # Keep the environment's executable name: resolving a venv symlink can
    # silently run its base interpreter without the simulator dependencies.
    python = args.python.expanduser().absolute()
    out = (args.output_dir or WorkspacePaths().runs / "fast_rua").expanduser().resolve()
    if evaluate:
        return _evaluate(args, root, python, out, env)
    if args.stage == "export":
        return _export(args, root, python, out, env)
    if args.stage == "index":
        return _index(args, root, python, out, env)
    if args.stage == "lora":
        if python != Path(sys.executable).absolute() and __name__ != "__main__":
            options = sys.argv[1:] if argv is None else argv
            command = [str(python), "-m", __name__, *options]
            return subprocess.run(command, env=env, check=False).returncode
        from .lora import train_lora

        print(json.dumps(train_lora(args), ensure_ascii=False))
        return 0
    if args.stage == "sft":
        return _sft(args, root, python, out, env)
    if args.dry_run:
        launcher = _entry(root, "rl/scripts/_launch_grpo.sh")
        if 'if [ "${DRY_RUN:-0}" = 1 ]' not in launcher.read_text(encoding="utf-8"):
            raise ValueError("Fast-RUA launcher lacks the expected DRY_RUN guard")
        env["DRY_RUN"] = "1"
    env.update(
        MODEL=str(args.model.expanduser().resolve()),
        RUN=str(out),
        WORK_DIR=str(args.work_dir.expanduser().resolve()),
        RUA_HARNESS_PYTHON=str(python),
        YAML_PYTHON=str(python),
    )
    if args.gpu:
        env["GPU"] = args.gpu
    if args.sam3_url:
        env["RUA_HARNESS_SAM3_URL"] = args.sam3_url
    if args.bench == "embodichain":
        from .grpo import prepare_embodichain

        entry = _entry(root, "rl/scripts/_launch_grpo.sh")
        cmd = ["bash", str(entry), *prepare_embodichain(args, root, out, env)]
    else:
        entry = _entry(root, "rl/scripts/run_rl_libero.sh")
        if args.config:
            env["CONFIG"] = str(args.config.expanduser().resolve())
            env.pop("RUA_HARNESS_BENCH", None)
        else:
            env.pop("CONFIG", None)
            env["RUA_HARNESS_BENCH"] = args.bench or "libero"
        cmd = ["bash", str(entry)]
    return subprocess.run(cmd, cwd=root, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

"""Fast-RUA language-agent training and simulator evaluation."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from alohamini.paths import WorkspacePaths
from alohamini.simulation.tasks import EMBODICHAIN_TASKS

from . import local_model_path, source_root


def _parse_args(argv, evaluate):
    parser = argparse.ArgumentParser(
        prog=f"alohamini {'evaluate' if evaluate else 'train'} fast_rua"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=source_root(),
        help="Fast-RUA checkout for upstream training, export and benchmarks",
    )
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
        sim.add_argument("--tasks", nargs="+", choices=EMBODICHAIN_TASKS)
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


def main(argv=None, *, evaluate=False):
    args = _parse_args(argv, evaluate)
    root = args.source.expanduser().resolve()
    env = os.environ.copy()
    # Keep the environment's executable name: resolving a venv symlink can
    # silently run its base interpreter without the simulator dependencies.
    python = args.python.expanduser().absolute()
    out = (args.output_dir or WorkspacePaths().runs / "fast_rua").expanduser().resolve()
    if evaluate:
        from .evaluation import evaluate_benchmark

        return evaluate_benchmark(args, root, python, out, env)
    if args.stage == "grpo":
        from .training.grpo import launch_grpo

        return launch_grpo(args, root, python, out, env)
    if args.stage == "lora":
        if python != Path(sys.executable).absolute() and __name__ != "__main__":
            options = sys.argv[1:] if argv is None else argv
            command = [str(python), "-m", __name__, *options]
            return subprocess.run(command, env=env, check=False).returncode
        from .training.lora import train_lora

        print(json.dumps(train_lora(args), ensure_ascii=False))
        return 0
    from .training.sft import export_episodes, index_decisions, launch_sft

    stage = {"export": export_episodes, "index": index_decisions, "sft": launch_sft}[args.stage]
    return stage(args, root, python, out, env)


if __name__ == "__main__":
    raise SystemExit(main())

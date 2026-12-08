"""Fast-RUA language-agent training and simulator evaluation."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from alohamini.paths import WorkspacePaths


def main(argv=None, *, evaluate=False):
    parser = argparse.ArgumentParser(
        prog=f"alohamini {'evaluate' if evaluate else 'train'} fast_rua"
    )
    parser.add_argument(
        "--source", type=Path, required=True, help="Local roboterax/Fast-RUA checkout"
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
    else:
        stage = parser.add_subparsers(dest="stage", required=True)
        sft = stage.add_parser("sft")
        sft.add_argument("--model", type=Path, required=True)
        sft.add_argument("--dataset", type=Path, required=True)
        sft.add_argument("--teacher", type=Path)
        sft.add_argument("--check-data", action="store_true")
        rl = stage.add_parser("grpo")
        rl.add_argument("--model", type=Path, required=True)
        rl.add_argument("--work-dir", type=Path, required=True)
        rl.add_argument("--bench", choices=["libero", "libero_robotiq"], default="libero")
    args = parser.parse_args(argv)
    root = args.source.expanduser().resolve()
    env = os.environ.copy()
    # Keep the environment's executable name: resolving a venv symlink can
    # silently run its base interpreter without the simulator dependencies.
    python = args.python.expanduser().absolute()
    out = (args.output_dir or WorkspacePaths().runs / "fast_rua").expanduser().resolve()
    if evaluate:
        env["OPENAI_API_KEY"] = env.pop("FAST_RUA_API_KEY", "local")
        entry = root / "harness/src/rua_harness/benches/run.py"
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(root / "harness/src"), env.get("PYTHONPATH")])
        )
        cmd = [
            str(python),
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
        for option in (
            f"api_base={args.api_base}",
            f"model={args.model}",
            f"sam3_url={args.sam3_url}",
            "api_key_file=",
            "responses=false",
            "stream=false",
        ):
            cmd += ["--set", option]
    elif args.stage == "sft":
        entry = root / "sft/scripts/run_sft_qwen27b.sh"
        env.update(
            MODEL_PATH=str(args.model.expanduser().resolve()),
            DATA_DIR=str(args.dataset.expanduser().resolve()),
            OUTPUT_DIR=str(out),
            PYTHON_BIN=str(python),
        )
        if args.teacher:
            env["TEACHER_DATA"] = str(args.teacher.expanduser().resolve())
        cmd = ["bash", str(entry), *(["--check-data"] if args.check_data else [])]
    else:
        entry = root / "rl/scripts/run_rl_libero.sh"
        env.update(
            MODEL=str(args.model.expanduser().resolve()),
            RUN=str(out),
            WORK_DIR=str(args.work_dir.expanduser().resolve()),
            RUA_HARNESS_PYTHON=str(python),
            RUA_HARNESS_BENCH=args.bench,
        )
        cmd = ["bash", str(entry)]
    if not entry.is_file():
        raise FileNotFoundError(f"Fast-RUA source entry missing: {entry}")
    return subprocess.run(cmd, cwd=root, env=env, check=False).returncode

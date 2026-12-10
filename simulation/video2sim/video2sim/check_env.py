"""Check the dependencies for a geometry run or optional Isaac Sim export."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-python", default=sys.executable)
    parser.add_argument("--lingbot-backend", choices=("v1", "v2"), default="v2")
    parser.add_argument("--lingbot-repo", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--nurec-python", help="also check the NuRec interpreter")
    parser.add_argument("--isaac-python", help="also check the Isaac Sim interpreter")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--min-vram-gib", type=float, default=0.0)
    args = parser.parse_args(argv)
    failures = []
    for program in ("ffprobe", "ffmpeg"):
        if not shutil.which(program):
            failures.append(f"{program} was not found on PATH")
    if args.model and not args.model.is_file():
        failures.append(f"checkpoint not found: {args.model}")
    env = os.environ.copy()
    if args.lingbot_repo:
        env["PYTHONPATH"] = os.pathsep.join(
            (str(args.lingbot_repo.resolve()), env.get("PYTHONPATH", ""))
        )
    checks = [(args.main_python, "import open3d, torch, numpy, PIL, yaml, filelock")]
    if args.lingbot_backend == "v2":
        checks.append((args.main_python, "import flashinfer; from lingbot_map2 import load_model"))
    elif not args.lingbot_repo or not (args.lingbot_repo / "scripts/predict_stream.py").is_file():
        failures.append("Map 1 needs --lingbot-repo with scripts/predict_stream.py")
    checks.append(
        (
            args.main_python,
            "import torch, sys; available = torch.cuda.is_available(); "
            f"threshold = {args.min_vram_gib!r} * 2**30; "
            "ok = available and torch.cuda.get_device_properties(0).total_memory >= threshold; "
            + (
                "ok = ok and torch.cuda.is_bf16_supported(); "
                if args.lingbot_backend == "v2"
                else ""
            )
            + "sys.exit(0 if ok else 'GPU does not meet the selected backend requirements')",
        )
    )
    if args.nurec_python or args.isaac_python:
        checks.append((args.main_python, "import gsplat, pycolmap, scipy"))
    if args.nurec_python:
        checks.append((args.nurec_python, "from pxr import Usd"))
    if args.isaac_python:
        checks.append((args.isaac_python, "from isaacsim import SimulationApp"))
    for python, code in checks:
        try:
            subprocess.run([str(python), "-c", code], env=env, timeout=args.timeout, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            failures.append(str(exc))
    for message in failures:
        print(message, file=sys.stderr)
    if not failures:
        print("Environment checks passed.")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())

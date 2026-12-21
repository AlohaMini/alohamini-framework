"""Shared Fast-RUA assets and defaults. Load the optional harness only for an episode."""

import json
from functools import cache
from pathlib import Path

from alohamini.paths import WorkspacePaths

LOCAL_MODELS = ("4B-SFT", "9B-SFT", "27B-SFT", "27B-RL", "27B-Real")
SIM_CAMERAS = ("head", "left_wrist", "right_wrist")
MAX_TURNS = 40
IMAGES_MAX = 20
IMAGES_LOW = 14


@cache
def _source():
    return json.loads(Path(__file__).parents[1].joinpath("SOURCE.json").read_text())["fast_rua"]


def upstream_entry(root: Path, key: str) -> Path:
    """Resolve a training or benchmark entry without importing the simulator."""
    entry = root / _source()["entries"][key]
    if not entry.is_file():
        raise FileNotFoundError(f"Fast-RUA source entry missing: {entry}. Check --source.")
    return entry


def local_model_path(value: str) -> Path:
    """Resolve a Fast-RUA preset. Explicit paths such as ./9B stay literal."""
    name = f"{value}-SFT" if value in ("4B", "9B", "27B") else value
    if name in LOCAL_MODELS:
        return WorkspacePaths().pretrained / f"Fast-RUA-{name}"
    return Path(value).expanduser()


def source_root():
    import os

    path = os.environ.get("ALOHAMINI_FAST_RUA_SOURCE")
    return Path(path).expanduser() if path else WorkspacePaths().root / "tools" / "Fast-RUA"


def load_harness(source=None):
    """Use the tested upstream runtime, also for a checkout deployed without .git."""
    import hashlib
    import importlib
    import sys

    root = (source or source_root()).expanduser().resolve()
    package = root / "harness/src/rua_harness"
    spec = _source()
    if not (package / "runtime/episode.py").is_file():
        raise FileNotFoundError(
            f"Fast-RUA harness unavailable at {root}. Install {spec['revision']} or set --source."
        )
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != spec["harness_sha256"]:
        raise ValueError(f"Unexpected Fast-RUA harness in {root}. Use revision {spec['revision']}.")
    loaded = sys.modules.get("rua_harness")
    if loaded and Path(loaded.__file__).resolve().parent != package:
        raise RuntimeError("Another Fast-RUA runtime is already loaded. Start a fresh process.")
    if not loaded:
        sys.path.insert(0, str(package.parent))
        importlib.import_module("rua_harness")
    return spec["revision"]


def run(args, backend_factory, root, metadata):
    """Resolve the checkout before importing the optional runtime or opening a robot."""
    if args.local_model and not args.local_model.expanduser().is_dir():
        raise FileNotFoundError(f"Expected a local Fast-RUA model directory: {args.local_model}")
    metadata["harness_revision"] = load_harness(args.source)
    from .episode import run_episode

    return run_episode(args, backend_factory, root, metadata)

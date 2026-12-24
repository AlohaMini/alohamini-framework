"""Reproducible simulation batches. Source weights stay separate from physical episodes."""

import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from . import SORT_REGIMES, TASKS
from .collection import collect
from .color_sort import SortOptions
from .scene import VisualProp

_COMMON = {"name", "split", "weight"}
_SORT = {"regimes", "prefill", "basket_order", "vary_handover", "handover_blocks"}


def _fields(row, allowed, required):
    if not isinstance(row, dict) or not required <= row.keys() <= allowed:
        raise ValueError(f"Expected {sorted(required)}, optional {sorted(allowed - required)}")


def _weight(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Weights must be positive finite numbers")
    return value


def schedule(weights, episodes, seed):
    """Largest remainders give exact quotas. Randomize order without changing counts."""
    if not isinstance(weights, dict) or not weights or weights.keys() - set(SORT_REGIMES):
        raise ValueError("regimes must map known color-sort layouts to positive weights")
    names = [r for r in SORT_REGIMES if r in weights]
    values = np.asarray([_weight(weights[r]) for r in names], dtype=float)
    expected = episodes * (values / values.max()) / (values / values.max()).sum()
    counts = np.floor(expected).astype(int)
    order = np.argsort(counts - expected, kind="stable")
    counts[order[: episodes - counts.sum()]] += 1
    pool = np.repeat(names, counts)
    return np.random.default_rng([seed, 5]).permutation(pool).tolist()


def _plan(recipe):
    path = Path(recipe).expanduser().resolve(strict=True)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    _fields(
        data,
        {
            "schema_version",
            "jobs",
            "asset_dir",
            "cameras",
            "camera_rig",
            "coordinates",
            "real_sources",
            "max_attempts",
        },
        {"schema_version", "jobs"},
    )
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Expected collection schema_version 1")
    jobs = data["jobs"]
    sources = data.get("real_sources", [])
    if not isinstance(jobs, list) or not jobs or not isinstance(sources, list):
        raise ValueError("Specify a nonempty jobs list and optional real_sources list")

    def resolve(value):
        if not isinstance(value, str) or not value:
            raise ValueError("Expected a file or directory path")
        return (path.parent / Path(value).expanduser()).resolve(strict=True)

    def integer(value, name, minimum=0):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
        return value

    labels, spans = set(), {}

    def reserve(row, key, start, stop):
        name, split = row["name"], row.get("split", "train")
        for label in (name, split):
            if not isinstance(label, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", label):
                raise ValueError("Use letters, digits, underscores or hyphens for name and split")
        if name in labels:
            raise ValueError(f"Duplicate source name: {name}")
        labels.add(name)
        for lo, hi, previous in spans.setdefault(key, []):
            if start < hi and lo < stop:
                raise ValueError(f"Overlapping episode ranges for {previous} and {name}")
        spans[key].append((start, stop, name))
        return dict(name=name, split=split, weight=_weight(row.get("weight", 1)))

    cameras = data.get("cameras")
    coordinates = data.get("coordinates")
    if cameras not in (None, "workspace", "alohamini4") or coordinates not in (
        None,
        "host",
        "urdf",
    ):
        raise ValueError("Invalid camera or coordinate preset")
    rig = (
        "default"
        if data.get("camera_rig") == "default"
        else (resolve(data["camera_rig"]) if "camera_rig" in data else None)
    )
    assets = resolve(data["asset_dir"]) if "asset_dir" in data else None
    planned = []
    for row in jobs:
        _fields(
            row,
            _COMMON
            | _SORT
            | {"task", "seed", "ordinal", "episodes", "max_attempts", "visual_usd", "visual_prim"},
            {"task", "name", "seed", "episodes"},
        )
        task = row["task"]
        if not isinstance(task, str) or task not in TASKS:
            raise ValueError(f"Unknown task: {task}")
        seed = integer(row["seed"], "seed")
        episodes = integer(row["episodes"], "episodes", 1)
        ordinal = integer(row.get("ordinal", 0), "ordinal")
        attempts = integer(row.get("max_attempts", data.get("max_attempts", 1)), "max_attempts", 1)
        span = episodes if task == "color-sort" else episodes * attempts
        entry = reserve(row, (task, seed), ordinal, ordinal + span)
        sort = regimes = prop = None
        if task == "color-sort":
            sort = SortOptions(**{k: row[k] for k in _SORT - {"regimes"} if k in row})
            if "regimes" in row:
                regimes = schedule(row["regimes"], episodes, seed)
        elif row.keys() & _SORT:
            raise ValueError("Only color-sort jobs accept sorting options")
        if "visual_usd" in row or "visual_prim" in row:
            if "visual_usd" not in row or not str(row.get("visual_prim", "")).startswith("/"):
                raise ValueError("Provide visual_usd and an absolute visual_prim")
            prop = VisualProp(resolve(row["visual_usd"]), row["visual_prim"])
        planned.append(
            (
                entry,
                dict(
                    task=task,
                    seed=seed,
                    ordinal=ordinal,
                    episodes=episodes,
                    max_attempts=attempts,
                    cameras=cameras,
                    camera_rig=rig,
                    asset_dir=assets,
                    visual_prop=prop,
                    sort=sort,
                    regimes=regimes,
                    coordinates=coordinates,
                ),
            )
        )

    real = []
    for row in sources:
        _fields(row, _COMMON | {"path", "episode_range"}, {"name", "path"})
        directory = resolve(row["path"])
        info = json.loads((directory / "meta/info.json").read_text())
        count = integer(info["total_episodes"], "total_episodes", 1)
        start, stop = row.get("episode_range", [0, count])
        if not integer(start, "start") < integer(stop, "stop") <= count:
            raise ValueError("Invalid real episode range [start, stop)")
        entry = reserve(row, directory, start, stop)
        real.append(dict(**entry, path=str(directory), episode_range=[start, stop]))
    return planned, real


def collect_recipe(recipe, output):
    """Publish one independent LeRobot root per job and a split/weight index."""
    output = Path(output).expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"Choose a new batch directory: {output}")
    jobs, real = _plan(recipe)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".alohamini-batch-", dir=output.parent) as tmp:
        root = Path(tmp) / "batch"
        root.mkdir()
        datasets = []
        for entry, options in jobs:
            name = entry["name"]
            result = collect(root / name, **options)
            datasets.append(
                {
                    **entry,
                    **result,
                    "dataset": name,
                    "task": options["task"],
                    "seed": options["seed"],
                    "ordinal": options["ordinal"],
                    "prompt": TASKS[options["task"]],
                }
            )
        manifest = dict(schema_version=1, simulation=datasets, real_sources=real)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        if output.exists():
            raise FileExistsError(f"Batch directory appeared during collection: {output}")
        root.rename(output)
    return {"batch": str(output), "datasets": datasets}

"""Bind a scored episode selection to its source and the trainer's existing split."""

import hashlib
import json
from pathlib import Path

from alohamini.datasets.tools import dataset_info


def source_identity(root):
    root = Path(root).expanduser().resolve()
    metadata = json.dumps(dataset_info(root), allow_nan=False, sort_keys=True).encode()
    result = {"root": str(root), "info_sha256": hashlib.sha256(metadata).hexdigest()}
    for name in ("meta/tasks.parquet", "meta/alohamini.json"):
        if (root / name).is_file():
            with (root / name).open("rb") as stream:
                result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def episode_ids(values, name):
    if (
        not isinstance(values, list)
        or not values
        or any(type(i) is not int or i < 0 for i in values)
    ):
        raise ValueError(f"{name} must be a nonempty list of nonnegative episode IDs")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} contains duplicate episodes")
    return values


def _check_held_out(cfg, exposed, info):
    held_out = set(cfg.get("val_episodes") or ())
    if held_out & exposed:
        raise ValueError("Validation episodes were used to fit or select the training data")
    groups = info.get("episode_groups")
    if groups:
        if any(type(i) is not int or not 0 <= i < len(groups) for i in held_out | exposed):
            raise ValueError("Episode index outside dataset groups")
        if {groups[i] for i in held_out} & {groups[i] for i in exposed}:
            raise ValueError("Validation groups were used to fit or select the training data")


def _load_selection(cfg, path):
    if cfg.get("resume") or cfg.get("train_episodes") is not None:
        raise ValueError("--dataset.selection requires a new run without --dataset.episodes")
    payload = Path(path).expanduser().read_bytes()
    report = json.loads(payload)
    if report.get("format") != "alohamini.episode-selection.v1":
        raise ValueError("Unsupported dataset selection format")
    source = source_identity(cfg["dataset"])
    if report.get("dataset") != source:
        raise ValueError("Dataset selection source differs from --dataset.root")
    selected = episode_ids(report.get("episodes"), "Selected episodes")
    candidates = episode_ids(report.get("candidate_episodes"), "Candidate episodes")
    if not set(selected).issubset(candidates):
        raise ValueError("Selected episodes are missing from the scored pool")
    exposed = set(candidates)
    tables = dict(report["table_sha256"])
    for entry in report.get("exposure", ()):
        if entry["dataset"]["root"] == source["root"]:
            if entry["dataset"] != source:
                raise ValueError("Data used for selection changed")
            exposed.update(episode_ids(entry["episodes"], "Previously observed episodes"))
            for name, fingerprint in entry.get("table_sha256", {}).items():
                if tables.setdefault(name, fingerprint) != fingerprint:
                    raise ValueError("Conflicting selection source fingerprints")
    root = Path(source["root"])
    for name, fingerprint in tables.items():
        file = (root / name).resolve()
        if not file.is_relative_to(root) or not file.is_file():
            raise ValueError(f"Selection source file missing: {name}")
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != fingerprint:
                raise ValueError(f"Selection source file changed: {name}")
    cfg["train_episodes"] = selected
    cfg["episode_selection"] = {
        "method": report["method"],
        "report_sha256": hashlib.sha256(payload).hexdigest(),
        "report": str(Path(path).expanduser().resolve()),
        "seed": report["seed"],
        "checkpoint": report["checkpoint"],
        "dataset": source,
        "episodes": selected,
        "exposed_episodes": sorted(exposed),
    }


def resolve_episode_selection(cfg):
    """Resolve a report and optional equal-sampling pools; checkpoint configs are self-contained."""
    if file := cfg.pop("selection_file", None):
        _load_selection(cfg, file)
    replay = cfg.pop("replay_episodes", None)
    if replay is not None:
        if cfg.get("episode_pools"):
            raise ValueError("Replay episode pools are already defined")
        primary = episode_ids(cfg.get("train_episodes"), "Selected training episodes")
        cfg["episode_pools"] = [primary, episode_ids(replay, "Replay episodes")]
        cfg["train_episodes"] = sorted(set(primary).union(replay))
    pools = cfg.get("episode_pools")
    if pools is not None:
        if not isinstance(pools, list) or len(pools) != 2:
            raise ValueError("Expected two equal-sampling episode pools")
        combined = set().union(*(episode_ids(pool, "Training pool") for pool in pools))
        if combined != set(cfg["train_episodes"]):
            raise ValueError("Training episodes differ from the saved episode pools")
        if cfg.get("num_epochs") is not None or cfg.get("dataset_streaming"):
            raise ValueError(
                "Equal sampling with replacement uses --steps and global window sampling"
            )
    if selection := cfg.get("episode_selection"):
        if source_identity(cfg["dataset"]) != selection["dataset"]:
            raise ValueError("Saved episode selection source differs from --dataset.root")
        if selection["episodes"] != (pools[0] if pools else cfg.get("train_episodes")):
            raise ValueError("Training episodes differ from the saved episode selection")
        _check_held_out(cfg, set(selection["exposed_episodes"]), dataset_info(cfg["dataset"]))

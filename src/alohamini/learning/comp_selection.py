"""Offline CoMP demonstration selection (arXiv:2611.26855v1, Appendix A.10)."""

import argparse
import json
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from alohamini.analysis.provenance import digest
from alohamini.datasets.selection import episode_ids, source_identity
from alohamini.learning.checkpoint import read_checkpoint, validate_pretrained
from alohamini.learning.comp import UKF_BETA, UKF_RELATIVE_RIDGE, fit_precision, propagate
from alohamini.learning.evaluate import checkpoint_dataset
from alohamini.learning.loading import collate_samples
from alohamini.learning.policy import NativePolicy
from alohamini.learning.streaming import episode_ranges
from alohamini.policies.registry import algorithm


@contextmanager
def _new_artifact(output):
    """Publish a complete file without overwriting an existing result on a race."""
    output = Path(output).expanduser()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "result"
        yield stage
        os.link(stage, output)


def _inputs(checkpoint, dataset, episodes, device):
    path, manifest = read_checkpoint(checkpoint)
    if not callable(getattr(algorithm(manifest["kind"]), "flow_observation", None)):
        raise ValueError(f"{manifest['kind']} has no CoMP velocity-head adapter")
    policy = NativePolicy(path, device=device, offline=True)
    samples = checkpoint_dataset(policy, dataset, episodes)
    validate_pretrained({"pretrained_path": str(policy.checkpoint_path)}, samples)
    policy.model.requires_grad_(False)
    identity = {
        "kind": policy.manifest["kind"],
        "manifest_sha256": policy.checkpoint_manifest_sha256,
        "weights_sha256": digest(policy.checkpoint_path / "model.safetensors"),
    }
    assets = {}
    for asset in policy.manifest.get("assets", {}).values():
        base = policy.checkpoint_path / asset["path"]
        for path in sorted(base.rglob("*") if base.is_dir() else [base]):
            if path.is_file():
                assets[str(path.relative_to(base.parent))] = digest(path)
    identity["assets_sha256"] = assets
    return policy, samples, identity


def stratified_windows(ranges, budget, rng):
    """Balance the fit over episodes, redistributing exhausted quotas without replacement."""
    if budget < 1:
        raise ValueError("Frame budget must be positive")
    sizes = np.asarray([end - start for start, end in ranges])
    counts = np.zeros_like(sizes)
    remaining = min(budget, int(sizes.sum()))
    while remaining:
        available = np.flatnonzero(sizes > counts)
        if remaining < len(available):
            counts[rng.choice(available, remaining, replace=False)] += 1
            break
        increment = np.minimum(sizes[available] - counts[available], remaining // len(available))
        counts[available] += increment
        remaining -= int(increment.sum())
    return [
        start + int(offset)
        for (start, end), count in zip(ranges, counts, strict=True)
        for offset in np.sort(rng.choice(end - start, count, replace=False))
    ]


def _nonempty_episode_ranges(samples):
    ranges = episode_ranges(samples)
    available = {samples.locations[samples.sample_indices[start]][0] for start, _ in ranges}
    missing = set(samples.episodes) - available
    if missing:
        raise ValueError(f"No valid sample windows for episodes {sorted(missing)}")
    return ranges


def _noise_seed(seed, stage, episode, frame):
    # Independent CPU streams keep draws fixed across batch sizes, devices, and candidate ordering.
    value = np.random.SeedSequence([seed, stage, episode, frame]).generate_state(1, dtype=np.uint64)
    return int(value[0])


@torch.no_grad()
def fit(checkpoint, dataset, episodes, output, *, device, head, frames, seed, batch_size):
    episodes = episode_ids(episodes, "Posterior fit episodes")
    if head not in ("plain", "augmented") or batch_size < 1:
        raise ValueError("Invalid CoMP head or fit batch size")
    with _new_artifact(output) as path:
        policy, samples, identity = _inputs(checkpoint, dataset, episodes, device)
        indices = stratified_windows(
            _nonempty_episode_ranges(samples), frames, np.random.default_rng(seed)
        )
        tokens = 0

        def designs():
            nonlocal tokens
            for start in range(0, len(indices), batch_size):
                anchors = indices[start : start + batch_size]
                batch = policy.processor(
                    collate_samples([policy.fixed_input(samples[i]) for i in anchors])
                )
                seeds = [
                    _noise_seed(seed, 0, *samples.locations[samples.sample_indices[i]])
                    for i in anchors
                ]
                with policy.inference_context():
                    observation = policy.algorithm.flow_observation(
                        policy.model, batch, augmented=head == "augmented"
                    )
                    rows = observation.fit_rows(batch["action"], batch["action_is_pad"], seeds)
                tokens += len(rows)
                yield rows

        factor = fit_precision(designs())
        metadata = {
            "format": "alohamini.comp-posterior.v1",
            "paper": "arXiv:2611.26855v1",
            "checkpoint": identity,
            "head": head,
            "prior_precision": 1.0,
            "design_width": factor.shape[0],
            "seed": seed,
            "dataset": source_identity(dataset),
            "episodes": list(episodes),
            "frames": len(indices),
            "valid_tokens": tokens,
            "batch_size": batch_size,
            "table_sha256": samples.table_sha256,
            "device": str(device),
            "torch": str(torch.__version__),
        }
        save_file(
            {"precision_chol": factor.cpu().contiguous()},
            path,
            metadata={"comp": json.dumps(metadata, allow_nan=False)},
        )
    return metadata


def select_demos(scores, budget, seed):
    """Eq. 35: draw a task, then take its highest remaining first-frame score."""
    if type(budget) is not int or not 1 <= budget <= len(scores):
        raise ValueError("Selection budget must be between 1 and the candidate count")
    episode_ids([row["episode"] for row in scores], "Scored episodes")
    groups = defaultdict(list)
    for row in scores:
        value = row["endpoint"]
        if not np.isfinite(value) or value < 0:
            raise ValueError("Nonfinite or negative CoMP score")
        groups[row["task"]].append((value, row["episode"]))
    means = {task: np.mean([x for x, _ in group]) for task, group in groups.items()}
    for group in groups.values():
        group.sort(key=lambda item: (item[0], -item[1]))
    rng = np.random.default_rng(seed)
    selected = []
    for _ in range(budget):
        tasks = sorted(groups)
        weights = np.array([means[task] for task in tasks])
        if weights.max() > 0:
            weights = (weights / weights.max()) ** 2.5
            weights /= weights.sum()
        else:
            weights = None  # uniform on the tasks that still have demonstrations
        task = tasks[rng.choice(len(tasks), p=weights)]
        selected.append(groups[task].pop()[1])
        if not groups[task]:
            del groups[task]
    return selected


def score(
    checkpoint, dataset, episodes, output, *, posterior, budget, device, method, seed, batch_size
):
    episodes = episode_ids(episodes, "Candidate episodes")
    if not 1 <= budget <= len(episodes) or batch_size < 1:
        raise ValueError("Invalid CoMP selection budget or point batch size")
    with _new_artifact(output) as path:
        policy, samples, identity = _inputs(checkpoint, dataset, episodes, device)
        with safe_open(posterior, framework="pt", device="cpu") as file:
            info = json.loads((file.metadata() or {}).get("comp", "{}"))
            if (
                info.get("format") != "alohamini.comp-posterior.v1"
                or info.get("checkpoint") != identity
            ):
                raise ValueError("CoMP posterior belongs to a different checkpoint or format")
            factor = file.get_tensor("precision_chol").to(device)
        if info["head"] not in ("plain", "augmented"):
            raise ValueError("Unrecognized CoMP posterior head")
        if (
            factor.dtype != torch.float64
            or factor.ndim != 2
            or not factor.numel()
            or factor.shape[0] != factor.shape[1]
            or not torch.isfinite(factor).all()
            or (factor.diagonal() <= 0).any()
            or factor.triu(1).count_nonzero()
        ):
            raise ValueError("Invalid CoMP posterior Cholesky factor")
        scores = []
        for start, _ in _nonempty_episode_ranges(samples):
            episode, frame = samples.locations[samples.sample_indices[start]]
            if frame != 0:
                raise ValueError(f"CoMP requires the first recorded frame of episode {episode}")
            sample = policy.fixed_input(samples[start])
            task = sample["task"]
            # A selection score may use the observation and task, never the demonstrated action.
            batch = policy.processor(
                collate_samples(
                    [
                        {
                            k: v
                            for k, v in sample.items()
                            if k not in ("action", "action_is_pad", "_recorded_action")
                        }
                    ]
                )
            )
            with torch.no_grad(), policy.inference_context():
                observation = policy.algorithm.flow_observation(
                    policy.model, batch, augmented=info["head"] == "augmented"
                )
                # Common initial noise across estimators and independent of candidate ordering.
                noise_seed = _noise_seed(seed, 1, episode, frame)
                noise = torch.randn(
                    observation.horizon,
                    observation.width,
                    generator=torch.Generator(device="cpu").manual_seed(noise_seed),
                    device="cpu",
                    dtype=torch.float32,
                ).to(device)
                times = observation.time_grid()
                moments = propagate(
                    observation,
                    noise,
                    times,
                    factor,
                    action_dim=observation.action_dim,
                    method=method,
                    batch_size=batch_size,
                )
            scores.append(
                {"episode": episode, "task": task, **moments.scores(observation.action_dim)}
            )
        source = source_identity(dataset)
        exposure = [{key: info[key] for key in ("dataset", "episodes", "table_sha256")}]
        training = policy.manifest.get("training", {})
        if training.get("dataset") == source["root"] and training.get("train_episodes"):
            exposure.append(
                {
                    "dataset": source,
                    "episodes": training["train_episodes"],
                    "table_sha256": policy.manifest["table_sha256"],
                }
            )
        report = {
            "format": "alohamini.episode-selection.v1",
            "method": method,
            "estimator": method,
            "score_seed": seed,
            "checkpoint": identity,
            "fit": info,
            "posterior_sha256": digest(posterior),
            "dataset": source,
            "table_sha256": samples.table_sha256,
            "candidate_episodes": list(episodes),
            "exposure": exposure,
            "budget": budget,
            "seed": seed,
            "time_grid": times,
            "head": info["head"],
            "device": str(device),
            "torch": str(torch.__version__),
            "batch_size": batch_size,
            "latent_width": observation.width,
            "action_dim": observation.action_dim,
            "horizon": observation.horizon,
            "score": "endpoint",
            "scores": scores,
            "episodes": select_demos(scores, budget, seed),
        }
        if method == "comp_ukf":
            report["sigma_points"] = {
                "alpha": 1.0,
                "kappa": 0.0,
                "beta": UKF_BETA,
                "relative_ridge": UKF_RELATIVE_RIDGE,
            }
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return report


def resample(scores, output, *, budget, seed, strategy):
    """Select another budget or a random control from the same scored candidate pool."""
    with _new_artifact(output) as path:
        report = json.loads(Path(scores).read_text())
        if report.get("format") != "alohamini.episode-selection.v1" or "estimator" not in report:
            raise ValueError("Expected an offline CoMP score report")
        candidates = episode_ids(report["candidate_episodes"], "Candidate episodes")
        if set(candidates) != {row["episode"] for row in report["scores"]}:
            raise ValueError("Candidate and scored episode IDs differ")
        if not 1 <= budget <= len(candidates):
            raise ValueError("Selection budget must be between 1 and the candidate count")
        if strategy == "uniform":
            rng = np.random.default_rng(seed)
            selected = rng.choice(sorted(candidates), budget, replace=False).tolist()
            method = "uniform"
        elif strategy == "uncertainty":
            selected = select_demos(report["scores"], budget, seed)
            method = report["estimator"]
        else:
            raise ValueError("Unknown episode selection strategy")
        report.update(
            method=method,
            budget=budget,
            seed=seed,
            episodes=selected,
            scored_report_sha256=digest(scores),
        )
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="alohamini dataset select", description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    fitting = stages.add_parser("fit", help="Fit a frozen flow policy's last-layer posterior")
    scoring = stages.add_parser("score", help="Score first frames and select demonstrations")
    sampling = stages.add_parser(
        "sample", help="Reuse scores for another budget or a random control"
    )
    sampling.add_argument("--scores", type=Path, required=True)
    sampling.add_argument("--budget", type=int, required=True)
    sampling.add_argument("--strategy", choices=("uncertainty", "uniform"), default="uncertainty")
    sampling.add_argument("--seed", type=int, default=0)
    sampling.add_argument("--output", type=Path, required=True)
    for stage in (fitting, scoring):
        stage.add_argument("--policy.path", dest="checkpoint", required=True)
        stage.add_argument("--dataset.root", dest="dataset", required=True)
        stage.add_argument("--dataset.episodes", dest="episodes", type=json.loads, required=True)
        stage.add_argument("--output", type=Path, required=True)
        stage.add_argument("--device", default="cpu")
        stage.add_argument("--seed", type=int, default=0)
        stage.add_argument("--batch-size", type=int, default=8)
    fitting.add_argument("--head", choices=("plain", "augmented"), default="augmented")
    fitting.add_argument("--frames", type=int, default=30000)
    scoring.add_argument("--posterior", type=Path, required=True)
    scoring.add_argument("--budget", type=int, required=True)
    scoring.add_argument("--method", choices=("comp_ukf", "comp_ekf"), default="comp_ukf")
    args = vars(parser.parse_args(argv))
    stage = args.pop("stage")
    {"fit": fit, "score": score, "sample": resample}[stage](**args)
    print(args["output"])
    return 0

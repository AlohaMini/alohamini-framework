"""Offline checkpoint evaluation using the shared dataset and policy interfaces."""

import argparse
import json
from pathlib import Path

from alohamini.learning.data import AlohaMiniDataset
from alohamini.learning.data_fields import prepare_fields
from alohamini.learning.loading import resolve_data_pipeline
from alohamini.learning.logging import training_logging
from alohamini.learning.policy import NativePolicy
from alohamini.learning.train import offline_evaluate
from alohamini.learning.train_config import boolean


def checkpoint_dataset(
    policy, dataset, episodes, *, video_cache_size=8, video_backend="pyav",
    camera_workers=0, return_uint8=False, allow_unannotated=None,
):
    """Build the same offline windows and field transforms as the saved policy."""
    manifest = policy.manifest
    sampling = getattr(policy.algorithm, "evaluation_sample_spec", policy.algorithm.sample_spec)
    sample_spec = sampling(manifest["config"], cameras=manifest["cameras"])
    sample_spec["exclude_fixed_state"] = manifest.get("fixed_state_excluded", False)
    sample_spec["fixed_dimensions"] = manifest.get("action_fields", {}).get("extra_fixed") or None
    if manifest.get("data_fields"):
        sample_spec["context_fields"] = ["observation.state"]
    samples = AlohaMiniDataset(
        dataset,
        episodes=episodes,
        **sample_spec,
        **manifest.get("temporal_sampling", {}),
        state=manifest["state"],
        cameras=manifest["cameras"],
        image_size=tuple(manifest["image_size"]),
        image_resize_mode=manifest.get("image_resize_mode", "stretch"),
        image_pad_value=manifest.get("image_pad_value", 0.0),
        video_cache_size=video_cache_size,
        video_backend=video_backend,
        camera_workers=camera_workers,
        return_uint8=return_uint8,
        allow_unannotated=(
            bool(manifest["source_info"].get("training_only"))
            if allow_unannotated is None
            else allow_unannotated
        ),
    )
    samples.action_fields = getattr(policy, "action_fields", None)
    return prepare_fields(
        samples,
        {"data": manifest.get("data_fields", {})},
        policy.algorithm,
        options=manifest["config"],
    )


def evaluate_checkpoint(
    checkpoint,
    dataset,
    *,
    episodes,
    device="cpu",
    batch_size=8,
    num_workers=0,
    prefetch_factor=4,
    persistent_workers=True,
    log_freq=50,
    video_cache_size=None,
    video_backend=None,
    camera_workers=None,
    return_uint8=None,
    allow_unannotated=None,
    goal_images=None,
):
    """Compare predicted chunks with recorded actions; never connect to a robot."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    policy = NativePolicy(checkpoint, device=device, offline=True, goal_images=goal_images)
    read_options = {
        "video_cache_size": video_cache_size,
        "video_backend": video_backend,
        "camera_workers": camera_workers,
        "return_uint8": return_uint8,
    }
    pipeline = resolve_data_pipeline({k: v for k, v in read_options.items() if v is not None})
    samples = checkpoint_dataset(
        policy,
        dataset,
        episodes,
        **{key: pipeline[key] for key in read_options},
        allow_unannotated=allow_unannotated,
    )
    return {
        "checkpoint": str(Path(checkpoint).expanduser().resolve()),
        "dataset": str(samples.root),
        "episodes": samples.episodes,
        "samples": len(samples),
        "excluded_samples": samples.excluded,
        "sample_filter": samples.sample_filter,
        "dataset_check": samples.report,
        **offline_evaluate(
            policy,
            samples,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            log_freq=log_freq,
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline policy evaluation; no robot access")
    parser.add_argument("--policy.path", dest="checkpoint", required=True)
    parser.add_argument("--dataset.root", dest="dataset", required=True)
    parser.add_argument("--dataset.episodes", dest="episodes", type=json.loads, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--goal-images", dest="goal_images", type=json.loads)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--persistent_workers", type=boolean, default=True)
    parser.add_argument("--log_freq", type=int, default=50)
    parser.add_argument("--video_cache_size", type=int)
    parser.add_argument("--video_backend", choices=("pyav", "torchcodec"))
    parser.add_argument("--camera_workers", type=int)
    parser.add_argument("--return_uint8", type=boolean)
    parser.add_argument("--dataset.allow_unannotated", dest="allow_unannotated", type=boolean)
    parser.add_argument("--output", type=Path, help="Optional new JSON report; never overwrites")
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    if output is not None:
        output = output.expanduser()
        if output.exists():
            raise FileExistsError(output)
    with training_logging(True):
        report = evaluate_checkpoint(**args)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output is not None:
        with output.open("x") as stream:
            stream.write(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    main()

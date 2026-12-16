"""Run LingBot-Map 2.0 and prepare its RGB-D output for video2sim."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .artifacts import MAP2_FRAMES, MAP2_OUTPUT, MAP2_PREDICTIONS, ordered_frames

ORIENTATIONS = ("landscape", "portrait")


def normalize_predictions(prediction, frame_count: int, height: int, width: int):
    """Convert one streaming result to the shapes and pose convention used by fusion."""
    import numpy as np
    import torch

    depth = np.asarray(prediction["depth"], dtype=np.float32)
    confidence = np.asarray(prediction["depth_conf"], dtype=np.float32)
    poses = np.asarray(prediction["poses_c2w"], dtype=np.float32)
    intrinsics = np.asarray(prediction["intrinsics"], dtype=np.float32)
    image_shape = (frame_count, height, width)
    if depth.shape == image_shape:
        depth = depth[..., None]
    if confidence.shape == (*image_shape, 1):
        confidence = confidence[..., 0]
    if (
        depth.shape != (*image_shape, 1)
        or confidence.shape != image_shape
        or poses.shape != (frame_count, 4, 4)
        or intrinsics.shape != (frame_count, 3, 3)
    ):
        raise ValueError(f"Unexpected LingBot-Map 2.0 output shapes for {image_shape}")

    # The model exports camera-to-world poses. Fusion, refinement and COLMAP
    # all consume the inverse transform in the same OpenCV camera axes.
    return {
        "depth": torch.from_numpy(depth),
        "depth_conf": torch.from_numpy(confidence),
        "extrinsic": torch.from_numpy(np.linalg.inv(poses)[:, :3, :].copy()),
        "intrinsic": torch.from_numpy(intrinsics),
    }


def infer(
    workdir: Path,
    checkpoint: Path,
    model_config: Path | None = None,
    lingbot_repo: Path | None = None,
    *,
    width: int | None = None,
    height: int | None = None,
    orientation: str | None = None,
    keyframe_interval: int | None = None,
    offload_kv: bool = False,
    device: str = "cuda:0",
    force: bool = False,
) -> Path:
    import torch
    from PIL import Image

    workdir = workdir.expanduser().resolve()
    target = workdir / MAP2_OUTPUT
    if target.exists() and not force:
        raise FileExistsError(f"{target} already exists. Use --force or a new workdir.")
    if lingbot_repo is not None:
        repo = lingbot_repo.expanduser().resolve()
        if not (repo / "lingbot_map2" / "__init__.py").is_file():
            raise FileNotFoundError(f"Expected a LingBot-Map 2.0 checkout at {repo}")
        sys.path.insert(0, str(repo))

    from lingbot_map2 import load_model
    from lingbot_map2.utils.checkpoint import CheckpointConfig, checkpoint_paths
    from lingbot_map2.utils.load_fn import uniform_keyframe_ids

    frames = ordered_frames((workdir / "frames").glob("f_*.jpg"))
    if model_config is None:
        sibling_config = checkpoint.expanduser().with_name("config.json")
        if sibling_config.is_file():
            model_config = sibling_config
    weights, config = checkpoint_paths(checkpoint, model_config)
    spec = CheckpointConfig.read(config)
    if orientation is not None:
        if orientation not in ORIENTATIONS:
            raise ValueError("orientation must be landscape or portrait")
        sides = (spec.width if width is None else width, spec.height if height is None else height)
        width, height = sorted(sides, reverse=orientation == "landscape")
    if len(frames) < spec.scale_frames:
        raise ValueError(f"LingBot-Map 2.0 needs at least {spec.scale_frames} extracted frames")
    keyframes = set(
        uniform_keyframe_ids(len(frames), prefix=spec.scale_frames, interval=keyframe_interval)
    )
    capacity = len(keyframes) + int(len(frames) - 1 not in keyframes)
    if capacity > spec.max_frames:
        raise ValueError(f"The keyframe plan needs {capacity} slots. Increase --keyframe-interval.")

    print(
        f"[map2] {len(frames)} frames, {len(keyframes)} keyframes, checkpoint {weights}", flush=True
    )
    model = load_model(
        weights,
        config=config,
        device=device,
        width=width,
        height=height,
        compile=False,
        max_frames=capacity,
        backbone_bf16=True,
    )

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".map2-", dir=target.parent) as temporary:
        staging = Path(temporary) / "output"
        rgb = staging / MAP2_FRAMES.name
        rgb.mkdir(parents=True)
        written = 0
        predictions = {}
        with model.create_stream(
            output_device="cpu", offload_kv=offload_kv, depth_chunk_size=1
        ) as stream:
            for index, path in enumerate(frames):
                frame = model.prepare(path)
                image = frame[0, 0].permute(1, 2, 0).mul(255).round().clamp(0, 255).to(torch.uint8)
                # Use the exact crop passed to the network for fusion and Gaussian training.
                Image.fromarray(image.cpu().numpy()).save(
                    rgb / f"f_{index + 1:06d}.jpg", quality=95, subsampling=0
                )
                batch = stream.online(frame, persistent=index in keyframes)
                if batch is None:
                    continue
                end = index + 1
                tensors = normalize_predictions(batch, end - written, model.height, model.width)
                if not predictions:
                    predictions = {
                        key: torch.from_file(
                            str(Path(temporary) / f"{key}.bin"),
                            shared=True,
                            size=len(frames) * value[0].numel(),
                            dtype=value.dtype,
                        ).reshape(len(frames), *value.shape[1:])
                        for key, value in tensors.items()
                    }
                for key, value in tensors.items():
                    predictions[key][written:end].copy_(value)
                written = end
                if written == spec.scale_frames or written % 25 == 0 or written == len(frames):
                    print(f"[map2] inferred {written}/{len(frames)} frames", flush=True)
        if written != len(frames):
            raise RuntimeError(
                f"LingBot-Map 2.0 produced {written} predictions for {len(frames)} frames"
            )

        torch.save({"predictions": predictions}, staging / MAP2_PREDICTIONS.name)
        del predictions
        previous = Path(temporary) / "previous"
        if force and target.exists():
            target.rename(previous)
        try:
            staging.rename(target)
        except OSError:
            if previous.exists() and not target.exists():
                previous.rename(target)
            raise

    result = workdir / MAP2_PREDICTIONS
    print(f"[map2] predictions saved to {result}", flush=True)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path, help="LingBot-Map 2.0 checkpoint")
    parser.add_argument("--model-config", type=Path, help="paired checkpoint JSON")
    parser.add_argument("--lingbot-repo", type=Path, help="optional LingBot-Map 2.0 checkout")
    parser.add_argument("--width", type=int, help="inference width, a multiple of 16")
    parser.add_argument("--height", type=int, help="inference height, a multiple of 16")
    parser.add_argument(
        "--orientation", choices=ORIENTATIONS, help="orient the configured input size"
    )
    parser.add_argument(
        "--keyframe-interval", type=int, help="persistent frame interval after initialization"
    )
    parser.add_argument("--offload-kv", action="store_true", help="offload KV pages to system RAM")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        infer(
            args.workdir,
            args.model,
            args.model_config,
            args.lingbot_repo,
            width=args.width,
            height=args.height,
            orientation=args.orientation,
            keyframe_interval=args.keyframe_interval,
            offload_kv=args.offload_kv,
            device=args.device,
            force=args.force,
        )
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"[map2] {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

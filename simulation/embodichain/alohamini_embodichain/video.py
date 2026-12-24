"""Capture one native RGB view on the physics demo's control clock."""

from dataclasses import replace
from math import radians, tan
from pathlib import Path
from tempfile import TemporaryDirectory

import av

from alohamini.datasets.recording_video import encoder_settings
from alohamini.datasets.video import inspect_video, video_frame_writer

from . import black_studio, tasks
from .runtime import FPS, WorkspaceCamera, workspace_camera


def demo_camera(scene, name: str) -> WorkspaceCamera | str:
    """Preserve each view's field of view at the recording resolution."""
    if name in ("left_wrist", "right_wrist"):
        return name
    if name == "head":
        view = workspace_camera(scene)
        scale = 1280 / view.size[0]
        return replace(
            view, size=(1280, round(view.size[1] * scale)), focal_px=view.focal_px * scale
        )
    spec = black_studio.recommended_camera(name)
    size = (1920, 1080)
    focal = size[1] / (2 * tan(radians(spec["fovy_deg"]) / 2))
    return WorkspaceCamera(size, focal, tuple(spec["eye"]), tuple(spec["target"]))


def record_rollout(world, scene, task, path: Path, camera: str, *, viewer):
    cfg = world.camera.cfg
    shape = [cfg.height, cfg.width, 3]
    codec, options = encoder_settings("cpu")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".alohamini-demo-", dir=path.parent) as staging:
        temporary = Path(staging) / "video.mp4"
        with video_frame_writer(
            temporary, FPS, shape, codec=codec, options=options, strict_shape=True
        ) as write:

            def capture(_state, _target, rgb):
                write(av.VideoFrame.from_ndarray(rgb, format="rgb24"))

            result = tasks.rollout(world, scene, task, capture=capture, viewer=viewer)
        video = inspect_video(temporary)
        if video != {"fps": FPS, "frames": result["frames"], "shape": shape}:
            raise RuntimeError("Encoded video does not match the simulation frames")
        # Publish only after the encoder has closed, without replacing a concurrent output.
        path.hardlink_to(temporary)
    return {**result, "video": {"path": str(path), "camera": camera, **video}}

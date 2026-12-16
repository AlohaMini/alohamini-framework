"""Stage dependencies and the files shared by the video2sim command-line tools."""

from pathlib import Path

MAP2_OUTPUT = Path("lingbot/map2")
MAP2_FRAMES = MAP2_OUTPUT / "frames"
MAP2_PREDICTIONS = MAP2_OUTPUT / "pred-map2.pt"

# In execution order. Both the collider and the optional visual scene use the
# same reconstruction, but the collider does not require a Gaussian model.
DEPENDENCIES = {
    "extract": (),
    "lingbot_infer": ("extract",),
    "fuse": ("lingbot_infer",),
    "refine": ("fuse",),
    "scene_prep": ("refine",),
    "to_colmap": ("fuse",),
    "train": ("to_colmap",),
    "export": ("train", "fuse"),
    "scene": ("scene_prep", "export"),
}


def prerequisites(stage):
    required = {stage}
    for name in reversed(DEPENDENCIES):
        if name in required:
            required.update(DEPENDENCIES[name])
    return required


def ordered_frames(paths):
    """FFmpeg uses a minimum field width, so f_10000 follows f_9999."""
    paths = list(map(Path, paths))
    if all(p.stem.startswith("f_") and p.stem[2:].isdigit() for p in paths):
        return sorted(paths, key=lambda p: int(p.stem[2:]))
    return sorted(paths)


def default_prediction(workdir):
    map2 = workdir / MAP2_PREDICTIONS
    legacy = list((workdir / "lingbot").glob("pred-*.pt"))
    if map2.is_file() and legacy:
        raise ValueError("Both LingBot backends have predictions here. Select --pred explicitly.")
    if map2.is_file():
        return map2
    if legacy:
        return max(legacy, key=lambda p: p.stat().st_mtime_ns)
    raise FileNotFoundError(f"No LingBot predictions in {workdir / 'lingbot'}")


def stage_outputs(stage, workdir, backend):
    """Paths published by a successful stage. An empty list is incomplete."""
    if stage == "extract":
        return ordered_frames((workdir / "frames").glob("f_*.jpg"))
    if stage == "lingbot_infer":
        if backend == "v2":
            frames = ordered_frames((workdir / MAP2_FRAMES).glob("f_*.jpg"))
            return [workdir / MAP2_PREDICTIONS, *frames] if frames else []
        predictions = list((workdir / "lingbot").glob("pred-*.pt"))
        return [max(predictions, key=lambda p: p.stat().st_mtime_ns)] if predictions else []
    names = {
        "fuse": ("fuse/mvtsdf.ply", "fuse/mvtsdf_mesh.ply"),
        "refine": ("final_align.npz", "final_mesh.ply", "final_cloud.ply"),
        "to_colmap": ("sparse/0/cameras.txt", "sparse/0/images.txt", "sparse/0/points3D.txt"),
        "train": ("splat.pt",),
        "export": ("export/scene.usdz",),
        "scene_prep": ("collider.npz",),
        "scene": ("scene/scene.usd",),
    }
    return [workdir / name for name in names[stage]]


def paired_frames(workdir, prediction):
    if prediction.resolve() == (workdir / MAP2_PREDICTIONS).resolve():
        return workdir / MAP2_FRAMES
    return workdir / "frames"

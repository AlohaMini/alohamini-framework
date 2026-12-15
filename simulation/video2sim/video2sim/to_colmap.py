"""Write per-image COLMAP poses and calibrated PINHOLE cameras with TSDF seed points."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from PIL import Image

from .artifacts import default_prediction, ordered_frames, paired_frames
from .rotations import rot_to_qvec

TAG = "[to_colmap]"


def _log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


def export_colmap(
    pred: Path,
    cloud: Path,
    frames_dir: Path,
    workdir: Path,
    max_points: int = 350000,
) -> Path:
    """Write WORKDIR/sparse/0 COLMAP text model + WORKDIR/frames symlink.

    Returns the sparse model directory.
    """
    jpgs = ordered_frames(frames_dir.glob("*.jpg"))
    d = torch.load(str(pred), map_location="cpu", weights_only=True, mmap=True)
    p = d["predictions"]
    E = p["extrinsic"].numpy()  # (N,3,4) world->cam
    K = p["intrinsic"].numpy()  # (N,3,3) at pred resolution
    N, H, W = p["depth"].shape[0], p["depth"].shape[1], p["depth"].shape[2]
    if not N or len(jpgs) != N:
        raise ValueError(f"RGB/prediction count mismatch: {len(jpgs)} images for {N} predictions")
    # A sequence can change focal length. Share a COLMAP camera only when
    # the image dimensions and scaled intrinsics actually match.
    cameras = {}
    camera_ids = []
    for path, matrix in zip(jpgs, K, strict=True):
        with Image.open(path) as image:
            width, height = image.size
        sx, sy = width / W, height / H
        camera = (
            width,
            height,
            float(matrix[0, 0]) * sx,
            float(matrix[1, 1]) * sy,
            float(matrix[0, 2]) * sx,
            float(matrix[1, 2]) * sy,
        )
        camera_ids.append(cameras.setdefault(camera, len(cameras) + 1))

    sp = workdir / "sparse" / "0"
    sp.mkdir(parents=True, exist_ok=True)
    fr = workdir / "frames"
    if not fr.is_symlink() and not fr.is_dir():
        fr.symlink_to(frames_dir.resolve(), target_is_directory=True)

    with open(sp / "cameras.txt", "w") as f:
        f.write("# Camera list: CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n")
        for params, camera_id in cameras.items():
            f.write(f"{camera_id} PINHOLE " + " ".join(map(str, params)) + "\n")

    with open(sp / "images.txt", "w") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n#   POINTS2D[]\n")
        for i in range(N):
            # world->cam qvec/tvec taken directly from LingBot extrinsics.
            R, t = E[i][:3, :3], E[i][:3, 3]
            q = rot_to_qvec(R)
            name = jpgs[i].name
            f.write(
                f"{i + 1} {q[0]} {q[1]} {q[2]} {q[3]} "
                f"{t[0]} {t[1]} {t[2]} {camera_ids[i]} {name}\n\n"
            )

    # Init points from the TSDF cloud. Dense init (350k) is the InstantSplat
    # fast-path: growth-free training converged in 10k iters vs 80k, with
    # 38x fewer floaters.
    pc = o3d.io.read_point_cloud(str(cloud))
    if not pc.has_points() or max_points < 1:
        raise ValueError(
            "COLMAP initialization requires a non-empty cloud and a positive point budget"
        )
    P = np.asarray(pc.points)
    C = (
        (np.asarray(pc.colors) * 255).astype(np.uint8)
        if pc.has_colors()
        else np.full((len(P), 3), 128, np.uint8)
    )
    if len(P) > max_points:
        sel = np.random.default_rng(0).choice(len(P), max_points, replace=False)
        P, C = P[sel], C[sel]
    with open(sp / "points3D.txt", "w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        for j in range(len(P)):
            f.write(f"{j + 1} {P[j, 0]} {P[j, 1]} {P[j, 2]} {C[j, 0]} {C[j, 1]} {C[j, 2]} 1.0\n")
    _log(f"wrote {sp}: {N} images, {len(P)} init points")
    return sp


def validate_pycolmap(sparse_dir: Path) -> tuple[int, int, int]:
    """Read the text model back with pycolmap; return (cameras, images, points)."""
    import pycolmap

    rec = pycolmap.Reconstruction(str(sparse_dir))
    nc, ni, np3 = len(rec.cameras), len(rec.images), len(rec.points3D)
    _log(f"pycolmap read-back: {nc} cameras, {ni} images, {np3} points3D")
    return nc, ni, np3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m video2sim.to_colmap",
        description="LingBot predictions -> COLMAP text sparse model (no SfM)",
    )
    ap.add_argument(
        "--workdir",
        type=Path,
        default=Path("."),
        help="pipeline working dir; sparse model goes to WORKDIR/sparse/0",
    )
    ap.add_argument(
        "--pred",
        type=Path,
        default=None,
        help="predictions .pt (default: newest WORKDIR/lingbot/pred-*.pt)",
    )
    ap.add_argument(
        "--cloud",
        type=Path,
        default=None,
        help="TSDF PLY for init points (default: WORKDIR/fuse/mvtsdf.ply)",
    )
    ap.add_argument(
        "--frames_dir",
        type=Path,
        default=None,
        help="original-res jpgs, sorted order == pred order (default: WORKDIR/frames)",
    )
    ap.add_argument(
        "--max-points",
        "--max_points",
        dest="max_points",
        type=int,
        default=350000,
        help="init-point subsample cap; dense init (350k) is the "
        "InstantSplat fast-path (10k iters vs 80k, 38x fewer floaters)",
    )
    args = ap.parse_args(argv)

    pred = args.pred if args.pred is not None else default_prediction(args.workdir)
    cloud = args.cloud if args.cloud is not None else args.workdir / "fuse" / "mvtsdf.ply"
    frames_dir = (
        args.frames_dir if args.frames_dir is not None else paired_frames(args.workdir, pred)
    )

    sp = export_colmap(
        pred=pred,
        cloud=cloud,
        frames_dir=frames_dir,
        workdir=args.workdir,
        max_points=args.max_points,
    )
    validate_pycolmap(sp)
    return 0


if __name__ == "__main__":
    sys.exit(main())

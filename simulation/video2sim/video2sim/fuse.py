"""Fuse pose-consistent RGB-D frames into a TSDF point cloud and triangle mesh."""

from __future__ import annotations

import argparse
import glob
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from PIL import Image

try:
    import psutil

    _PSUTIL = True
except ImportError:
    _PSUTIL = False

from .artifacts import default_prediction, ordered_frames, paired_frames

TAG = "[fuse]"

RAM_GUARD_GB = 45.0
REL_DEPTH_TOL = 0.03  # |z_proj - z_nb| / z_nb consistency threshold


def _log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


def check_ram() -> None:
    if not _PSUTIL:
        return
    rss_gb = psutil.Process().memory_info().rss / 2**30
    if rss_gb > RAM_GUARD_GB:
        _log(f"WARNING: RSS {rss_gb:.1f} GB exceeds {RAM_GUARD_GB} GB guard — continuing")


def load_predictions(path: Path, limit: int | None) -> tuple[dict, int]:
    """Load the LingBot ``pred-*.pt`` (mmapped) and return (predictions, n_used)."""
    d = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    pr = d["predictions"]
    n_total = pr["depth"].shape[0]
    n = min(n_total, limit) if limit is not None else n_total
    _log(f"pred: {n_total} frames total, using {n}")
    return pr, n


def corrected_extrinsics(pr: dict, n: int, poses_path: Path | None) -> np.ndarray:
    """Return (n,4,4) corrected WORLD->CAM matrices."""
    E4 = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
    E4[:, :3, :] = pr["extrinsic"][:n].numpy().astype(np.float64)
    if poses_path is None:
        _log("no --poses: using raw extrinsics")
        return E4
    frame_T = np.load(str(poses_path))["frame_T"]
    if frame_T.shape[0] < n:
        raise ValueError(f"--poses frame_T has {frame_T.shape[0]} frames < {n} needed")
    # world_new = T @ world_old  =>  new world->cam = E4 @ inv(T)
    E4c = np.einsum("nij,njk->nik", E4, np.linalg.inv(frame_T[:n]))
    _log(f"applied pose corrections from {poses_path}")
    return E4c


def mv_consistency_mask(
    i: int,
    depth_i: np.ndarray,
    K: np.ndarray,
    E4: np.ndarray,
    neighbors: Sequence[int],
    depth_maps: np.ndarray,
    uv1: np.ndarray,
) -> np.ndarray:
    """Count, per pixel of frame i, in how many neighbors its depth is consistent.

    uv1: (H*W, 3) homogeneous pixel coords [u, v, 1].
    Returns int16 (H,W) consistency counts (only for pixels with depth > 0).
    """
    h, w = depth_i.shape
    z = depth_i.reshape(-1)
    valid_i = z > 0

    Ki_inv = np.linalg.inv(K[i])
    pc = (uv1 @ Ki_inv.T) * z[:, None]  # cam_i points
    Ri, ti = E4[i, :3, :3], E4[i, :3, 3]
    pw = (pc - ti) @ Ri  # world points (= R^T (Pc - t))

    count = np.zeros(h * w, dtype=np.int16)
    for j in neighbors:
        Rj, tj = E4[j, :3, :3], E4[j, :3, 3]
        pcj = pw @ Rj.T + tj
        zj = pcj[:, 2]
        front = valid_i & (zj > 1e-6)
        fx, fy, cx, cy = K[j][0, 0], K[j][1, 1], K[j][0, 2], K[j][1, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.rint(fx * pcj[:, 0] / zj + cx).astype(np.int32)
            v = np.rint(fy * pcj[:, 1] / zj + cy).astype(np.int32)
        inb = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx = np.flatnonzero(inb)
        dj = depth_maps[j][v[idx], u[idx]]
        ok = (dj > 0) & (np.abs(zj[idx] - dj) / np.maximum(dj, 1e-9) < REL_DEPTH_TOL)
        count[idx[ok]] += 1
    return count.reshape(h, w)


def fuse(
    pred: Path,
    frames_glob: str,
    out: Path,
    poses: Path | None = None,
    voxel: float = 0.004,
    sdf_trunc: float = 0.02,
    conf_thresh: float = 2.3,
    frame_stride: int = 1,
    limit: int | None = None,
    nb_offsets: Sequence[int] = (4, 8, 12),
    min_consistent: int = 2,
) -> tuple[Path, Path]:
    """MV-filter + TSDF-integrate all prediction frames; write cloud + mesh PLY.

    Returns (cloud_ply_path, mesh_ply_path).
    """
    jpgs = ordered_frames(glob.glob(frames_glob))
    _log(f"{len(jpgs)} color frames, frame_stride={frame_stride}")

    pr, n = load_predictions(pred, limit)
    if n < 1 or frame_stride < 1 or min_consistent < 0 or any(offset < 1 for offset in nb_offsets):
        raise ValueError("Fusion needs frames, a positive stride and positive neighbour offsets")
    expected = 1 + (n - 1) * frame_stride
    if len(jpgs) < expected or (limit is None and frame_stride == 1 and len(jpgs) != n):
        raise ValueError(
            f"RGB/prediction count mismatch: {len(jpgs)} images for {n} predictions "
            f"(stride {frame_stride})"
        )
    h, w = pr["depth"].shape[1:3]
    K = pr["intrinsic"][:n].numpy().astype(np.float64)
    conf = pr["depth_conf"]
    E4 = corrected_extrinsics(pr, n, poses)
    depth_maps = pr["depth"][:n, :, :, 0].numpy()

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    uv1 = np.stack([uu.ravel(), vv.ravel(), np.ones(h * w)], axis=1)

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    px_total = px_kept = 0
    t_mv = t_int = 0.0
    t0 = time.time()

    for i in range(n):
        ci = i * frame_stride

        ts = time.time()
        depth_i = depth_maps[i]
        neighbors = [i + s * o for o in nb_offsets for s in (-1, 1) if 0 <= i + s * o < n]
        counts = mv_consistency_mask(i, depth_i, K, E4, neighbors, depth_maps, uv1)
        need = min(min_consistent, len(neighbors))
        conf_i = conf[i].numpy()
        keep = (counts >= need) & (conf_i > conf_thresh) & (depth_i > 0)
        px_total += int((depth_i > 0).sum())
        px_kept += int(keep.sum())
        depth_f = np.where(keep, depth_i, 0.0).astype(np.float32)
        t_mv += time.time() - ts

        ts = time.time()
        color = np.asarray(Image.open(jpgs[ci]).convert("RGB").resize((w, h), Image.BILINEAR))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(color)),
            o3d.geometry.Image(depth_f),
            depth_scale=1.0,
            depth_trunc=10.0,
            convert_rgb_to_intensity=False,
        )
        intr = o3d.camera.PinholeCameraIntrinsic(
            w, h, K[i][0, 0], K[i][1, 1], K[i][0, 2], K[i][1, 2]
        )
        volume.integrate(rgbd, intr, E4[i])
        t_int += time.time() - ts

        if i % 20 == 0:
            check_ram()
        if i % 50 == 0 or i == n - 1:
            _log(f"frame {i + 1}/{n}  kept so far {100.0 * px_kept / max(px_total, 1):.1f}%")

    # Kept % is a pose-consistency health metric: same-track ~88%, cross-track ~58%.
    kept_pct = 100.0 * px_kept / max(px_total, 1)
    _log(f"MV filter kept {px_kept}/{px_total} pixels ({kept_pct:.1f}%)")
    _log(f"timing: mv-filter {t_mv:.1f}s  integrate {t_int:.1f}s")

    ts = time.time()
    pcd = volume.extract_point_cloud()
    mesh = volume.extract_triangle_mesh()
    if not pcd.has_points() or not mesh.has_triangles():
        raise RuntimeError(
            f"{TAG} No TSDF surface was extracted with Open3D {o3d.__version__}. "
            "Check the filtered depth, camera poses, and the Open3D version in the setup guide."
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    mesh_out = out.with_name(out.stem + "_mesh.ply")
    if not o3d.io.write_point_cloud(str(out), pcd):
        raise RuntimeError(f"{TAG} Failed to write point cloud to {out}")
    _log(f"point cloud: {len(pcd.points)} points -> {out}")
    if not o3d.io.write_triangle_mesh(str(mesh_out), mesh):
        raise RuntimeError(f"{TAG} Failed to write mesh to {mesh_out}")
    _log(f"mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles -> {mesh_out}")
    _log(f"extract {time.time() - ts:.1f}s  total {time.time() - t0:.1f}s")
    return out, mesh_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m video2sim.fuse",
        description="MV-consistency filtered TSDF fusion of LingBot-Map predictions",
    )
    ap.add_argument(
        "--workdir",
        type=Path,
        default=Path("."),
        help="pipeline working dir; default root for --pred/--frames_glob/--out",
    )
    ap.add_argument(
        "--pred",
        type=Path,
        default=None,
        help="predictions .pt (default: newest WORKDIR/lingbot/pred-*.pt)",
    )
    ap.add_argument(
        "--poses",
        type=Path,
        default=None,
        help="npz with frame_T (N,4,4) pose-graph corrections, world_new = T @ world_old",
    )
    ap.add_argument("--voxel", type=float, default=0.004)
    ap.add_argument("--sdf_trunc", type=float, default=0.02)
    ap.add_argument("--conf", type=float, default=2.3)
    ap.add_argument(
        "--frame_stride",
        type=int,
        default=1,
        help="color/frame index = pred_index * frame_stride into sorted jpg list",
    )
    ap.add_argument("--limit", type=int, default=None, help="use only first N pred frames")
    ap.add_argument("--nb", default="4,8,12", help="comma-separated neighbor offsets (+/-)")
    ap.add_argument("--min_consistent", type=int, default=2)
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="cloud PLY output; mesh goes next to it as *_mesh.ply "
        "(default: WORKDIR/fuse/mvtsdf.ply)",
    )
    ap.add_argument(
        "--frames_glob",
        default=None,
        help="glob for the RGB jpgs matching the prediction (default: WORKDIR/frames/f_*.jpg)",
    )
    args = ap.parse_args(argv)

    pred = args.pred if args.pred is not None else default_prediction(args.workdir)
    out = args.out if args.out is not None else args.workdir / "fuse" / "mvtsdf.ply"
    frames_glob = (
        args.frames_glob
        if args.frames_glob is not None
        else str(paired_frames(args.workdir, pred) / "f_*.jpg")
    )
    offsets = [int(x) for x in args.nb.split(",") if x.strip()]

    fuse(
        pred=pred,
        frames_glob=frames_glob,
        out=out,
        poses=args.poses,
        voxel=args.voxel,
        sdf_trunc=args.sdf_trunc,
        conf_thresh=args.conf,
        frame_stride=args.frame_stride,
        limit=args.limit,
        nb_offsets=offsets,
        min_consistent=args.min_consistent,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

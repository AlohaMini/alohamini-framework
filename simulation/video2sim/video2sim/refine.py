"""Filter disconnected surfaces, identify the floor and align reconstruction coordinates."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

from .artifacts import default_prediction

TAG = "[refine]"

# Fallback anchor when no ceiling plane is found: hand-held phone height (m).
HAND_HEIGHT_M = 1.35

# Floor-plane camera-track gates (see module docstring: spread rejects walls).
GATE_ABOVE = 0.9  # fraction of cameras strictly above the plane
GATE_SPREAD = 0.45  # IQR/median of camera heights


def _log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


def camera_track(pred: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return camera centres and the mean image-up direction in world coordinates."""
    extrinsic = torch.load(pred, map_location="cpu", weights_only=True, mmap=True)["predictions"][
        "extrinsic"
    ].numpy()
    rotations, translations = extrinsic[:, :3, :3], extrinsic[:, :, 3]
    centers = np.einsum("ni,nij->nj", -translations, rotations)
    # OpenCV's image y-axis points down. The rows of world-to-camera R
    # are the camera basis vectors in the reconstruction's world frame.
    return centers, -rotations[:, 1].mean(axis=0)


def filter_islands(
    mesh: o3d.geometry.TriangleMesh, min_tris: int = 2000
) -> o3d.geometry.TriangleMesh:
    """Layer 2: drop disconnected triangle islands smaller than ``min_tris``.

    Mutates ``mesh`` in place and returns it.
    """
    tc, counts, _ = mesh.cluster_connected_triangles()
    tc = np.asarray(tc)
    counts = np.asarray(counts)
    keep = counts[tc] >= min_tris  # ~2k-triangle islands and up survive
    mesh.remove_triangles_by_mask(~keep)
    mesh.remove_unreferenced_vertices()
    _log(
        f"after island filter: {len(mesh.vertices)} verts, "
        f"{len(mesh.triangles)} tris ({counts.size} clusters -> "
        f"{(counts >= min_tris).sum()} kept)"
    )
    return mesh


def find_floor(P: np.ndarray, cams: np.ndarray, up_hint: np.ndarray) -> tuple[np.ndarray, float]:
    """Find a supported floor below the camera track, consistent with the given up direction."""
    hint = np.asarray(up_hint, dtype=np.float64)
    norm = np.linalg.norm(hint)
    if hint.shape != (3,) or not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Missing up direction. Supply --world-up in the raw reconstruction frame.")
    hint = hint / norm
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(P)
    work = pc.uniform_down_sample(max(1, len(P) // 150000))
    rest, best = work, None
    min_support = max(3, int(0.01 * len(work.points)))
    for k in range(8):
        if len(rest.points) < 3:
            break
        model, inl = rest.segment_plane(0.02, 3, 1500)
        if len(inl) < 3:
            break
        normal_length = np.linalg.norm(model[:3])
        nrm = np.array(model[:3]) / normal_length
        dd = model[3] / normal_length
        sd = cams @ nrm + dd
        # Flip so the majority of cameras sit on the positive side.
        if np.mean(sd < 0) > 0.5:
            nrm, dd, sd = -nrm, -dd, -sd
        med = np.median(sd)
        iqr = np.subtract(*np.percentile(sd, [75, 25]))
        spread = iqr / max(med, 1e-6)
        _log(
            f"  plane {k}: inl={len(inl)} n={nrm.round(2)} med={med:.2f} "
            f"above={np.mean(sd > 0):.2f} spread={spread:.2f}"
        )
        if (
            len(inl) >= min_support
            and np.mean(sd > 0) > GATE_ABOVE
            and med > 0.02
            and spread < GATE_SPREAD
            and nrm @ hint >= np.cos(np.deg2rad(45))
        ):
            # Among supported, roughly horizontal planes, prefer the lower
            # surface. A large tabletop below the camera can pass the same gates.
            if best is None or med > best[0]:
                best = (med, nrm, dd)
        rest = rest.select_by_index(inl, invert=True)
    if best is None:
        raise RuntimeError(
            f"{TAG} no floor plane matched the camera track and up direction. "
            "Include visible floor or supply --world-up."
        )
    _, up, dd = best
    return up, dd


def gravity_rotation(up: np.ndarray) -> np.ndarray:
    """Rotation that maps the floor normal ``up`` to +z."""
    x = np.cross([0, 1.0, 0], up)
    if np.linalg.norm(x) < 0.1:
        x = np.cross([1.0, 0, 0], up)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(up, x), up])


def compute_scale(
    P: np.ndarray,
    R: np.ndarray,
    floorz: float,
    cams: np.ndarray,
    up: np.ndarray,
    dd: float,
    ceiling_height: float = 2.4,
    camera_height: float | None = None,
) -> float:
    """Metric scale from the floor->ceiling anchor.

    RANSACs a plane in the upper 40% of the gravity-aligned points; if it is
    horizontal (|n_z| > 0.8) its median height anchors ``ceiling_height``
    metres. Otherwise fall back to the phone hand-height anchor (1.35 m over
    the median camera height above the floor).
    """
    camz = float(np.median(cams @ up + dd))
    if not np.isfinite(camz) or camz <= 0:
        raise ValueError("Camera track must be above the detected floor")
    if camera_height is not None:
        if not np.isfinite(camera_height) or camera_height <= 0:
            raise ValueError("Measured camera height must be finite and positive")
        return camera_height / camz
    if not np.isfinite(ceiling_height) or ceiling_height <= 0:
        raise ValueError("Ceiling height must be finite and positive")
    PA = P @ R.T
    PA[:, 2] -= floorz
    hi = PA[PA[:, 2] > np.percentile(PA[:, 2], 60)]
    hp = o3d.geometry.PointCloud()
    hp.points = o3d.utility.Vector3dVector(hi)
    hp = hp.uniform_down_sample(max(1, len(hi) // 120000))
    if len(hp.points) >= 3:
        cm, cin = hp.segment_plane(0.02, 3, 1500)
        if cin and abs(cm[2]) > 0.8 * np.linalg.norm(cm[:3]):
            h_units = float(np.median(np.asarray(hp.points)[cin, 2]))
            if h_units > camz:
                _log(f"using ceiling height {ceiling_height} m")
                return ceiling_height / h_units
    _log(f"no ceiling above camera track; assuming camera height {HAND_HEIGHT_M} m")
    return HAND_HEIGHT_M / camz


def refine(
    mesh_path: Path,
    cloud_path: Path,
    pred_path: Path,
    out_prefix: Path,
    ceiling_height: float = 2.4,
    min_island_tris: int = 2000,
    camera_height: float | None = None,
    world_up=None,
) -> dict[str, Path]:
    """Run island filter + gravity/metric alignment; write outputs.

    Writes ``<out_prefix>_mesh.ply``, ``<out_prefix>_cloud.ply`` and
    ``<out_prefix>_align.npz`` (keys: R, floorz, scale, T). Returns the
    written paths.
    """
    cams, image_up = camera_track(pred_path)
    if world_up is None and np.linalg.norm(image_up) < 0.5:
        raise ValueError("Camera roll changes across the recording. Supply --world-up.")

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    _log(f"mesh in: {len(mesh.vertices)} verts, {len(mesh.triangles)} tris")

    # --- layer 2: drop small disconnected islands (floaters) ---
    filter_islands(mesh, min_island_tris)

    # --- layer 3: gravity + metric ---
    if not mesh.has_triangles():
        raise ValueError(
            "No surface survived the island filter. Check the mesh or lower --min-island-tris."
        )
    P = np.asarray(mesh.vertices)
    up, dd = find_floor(P, cams, image_up if world_up is None else world_up)
    R = gravity_rotation(up)
    floorz = -dd
    scale = compute_scale(P, R, floorz, cams, up, dd, ceiling_height, camera_height)

    T = np.eye(4)
    T[:3, :3] = scale * R
    T[:3, 3] = np.array([0, 0, -floorz * scale])

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    align_path = Path(f"{out_prefix}_align.npz")
    mesh_out = Path(f"{out_prefix}_mesh.ply")
    cloud_out = Path(f"{out_prefix}_cloud.ply")
    # Save the transform so the trained splat (same LingBot frame) can be
    # dropped into the identical Isaac coordinates later.

    mesh.transform(T)
    if not o3d.io.write_triangle_mesh(str(mesh_out), mesh):
        raise OSError(f"Could not write {mesh_out}")
    cl = o3d.io.read_point_cloud(str(cloud_path))
    cl.transform(T)
    if not cl.has_points() or not o3d.io.write_point_cloud(str(cloud_out), cl):
        raise OSError(f"Could not publish a non-empty {cloud_out}")
    np.savez(align_path, R=R, floorz=floorz, scale=scale, T=T)
    ext = np.asarray(mesh.vertices).max(0) - np.asarray(mesh.vertices).min(0)
    _log(
        f"final: extent {ext.round(2)} m, floor z=0 | wrote "
        f"{mesh_out.name} / {cloud_out.name} / {align_path.name}"
    )
    return {"mesh": mesh_out, "cloud": cloud_out, "align": align_path}


def _default_fused(workdir: Path, name: str) -> Path:
    """Fused geometry where fuse writes it (WORKDIR/fuse/<name>, or WORKDIR root).

    Same two-location probe as export.py. Fail loudly if neither exists:
    open3d only WARNS on a missing file and returns an empty mesh, which then
    dies much later with a confusing segment_plane RANSAC error.
    """
    for cand in (workdir / "fuse" / name, workdir / name):
        if cand.exists():
            return cand
    raise SystemExit(
        f"{TAG} ERROR: no {name} at {workdir / 'fuse' / name} or "
        f"{workdir / name}; run video2sim.fuse first, or pass --mesh/--cloud"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m video2sim.refine",
        description="video2sim: mesh island filter + gravity/metric alignment.",
    )
    ap.add_argument(
        "--workdir",
        type=Path,
        default=Path("."),
        help="pipeline working dir; default root for other paths",
    )
    ap.add_argument(
        "--mesh",
        type=Path,
        default=None,
        help="fused mesh (default: WORKDIR/fuse/mvtsdf_mesh.ply, else WORKDIR/mvtsdf_mesh.ply)",
    )
    ap.add_argument(
        "--cloud",
        type=Path,
        default=None,
        help="fused point cloud (default: WORKDIR/fuse/mvtsdf.ply, else WORKDIR/mvtsdf.ply)",
    )
    ap.add_argument(
        "--pred",
        type=Path,
        default=None,
        help="LingBot pred-*.pt for the camera track (default: newest in WORKDIR/lingbot)",
    )
    ap.add_argument(
        "--out-prefix",
        type=Path,
        default=None,
        help="output prefix; writes <prefix>_mesh.ply, "
        "<prefix>_cloud.ply, <prefix>_align.npz "
        "(default: WORKDIR/final)",
    )
    ap.add_argument(
        "--ceiling-height",
        type=float,
        default=2.4,
        help="floor->ceiling metric anchor in metres (default: 2.4)",
    )
    ap.add_argument(
        "--world-up",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="up vector in raw reconstruction coordinates, for tilted or rolled cameras",
    )
    ap.add_argument(
        "--camera-height",
        type=float,
        help="measured median camera height above the floor in metres (overrides ceiling estimate)",
    )
    ap.add_argument(
        "--min-island-tris",
        type=int,
        default=2000,
        help="drop mesh islands smaller than this (default: 2000)",
    )
    args = ap.parse_args(argv)

    mesh = args.mesh if args.mesh is not None else _default_fused(args.workdir, "mvtsdf_mesh.ply")
    cloud = args.cloud if args.cloud is not None else _default_fused(args.workdir, "mvtsdf.ply")
    # Guard explicit paths too: open3d returns an EMPTY mesh (warning only)
    # for a missing file, so fail here instead of deep in floor RANSAC.
    for p, flag in ((mesh, "--mesh"), (cloud, "--cloud")):
        if not p.exists():
            raise SystemExit(f"{TAG} ERROR: {flag} file not found: {p}")
    pred = args.pred if args.pred is not None else default_prediction(args.workdir)
    out_prefix = args.out_prefix if args.out_prefix is not None else args.workdir / "final"

    refine(
        mesh,
        cloud,
        pred,
        out_prefix,
        ceiling_height=args.ceiling_height,
        min_island_tris=args.min_island_tris,
        camera_height=args.camera_height,
        world_up=args.world_up,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

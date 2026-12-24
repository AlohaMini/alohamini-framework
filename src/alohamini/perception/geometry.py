"""PC-side registration and 3D localization in optical coordinates, in meters."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from alohamini.calibration.camera_extrinsics import (
    load_extrinsic_document,
    parent_camera_matrix,
    resolve_extrinsic_path,
)
from alohamini.model.cameras import CAMERA_NAMES
from alohamini.paths import WorkspacePaths

from .rectification import rectification_maps
from .rgbd import Calibration, DepthFrame, Intrinsics

_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)


def default_camera_transform(camera: str, serial: str, *, required: bool):
    """Look up only the active device's reviewed, fixed-mount calibration."""
    if (
        not isinstance(camera, str)
        or camera not in CAMERA_NAMES
        or not isinstance(serial, str)
        or not serial.isascii()
        or not serial.isalnum()
    ):
        raise ValueError("Invalid camera name or serial")
    cameras_dir = WorkspacePaths().calibration / "cameras"
    path = resolve_extrinsic_path(cameras_dir, camera, serial=serial)
    if path is None:
        if required:
            expected = cameras_dir / "extrinsics" / camera / f"{serial}.yaml"
            raise ValueError(f"Missing accepted base_link calibration: {expected}")
        return None
    matrix, bound = camera_transform(path, camera=camera, target="base_link")
    if bound != serial:
        raise ValueError(f"Calibration serial does not match the active camera: {path}")
    return matrix


def camera_transform(path: Path, *, camera: str, target: str):
    """Load the accepted optical-to-parent transform and its device binding."""
    doc = load_extrinsic_document(path)
    optical = f"{camera}_camera_optical"
    serial = doc.get("realsense_serial")
    if (
        doc.get("camera_name") != camera
        or doc.get("optical_frame") != optical
        or doc.get("calibration_type") != "eye_to_hand"
        or not isinstance(serial, str)
        or not serial
        or not target
        or target == optical
    ):
        raise ValueError(f"Expected {camera} eye_to_hand calibration with realsense_serial")
    if doc.get("mount_link") in ("base_link", "front_camera") and target in (
        "left_Base",
        "right_Base",
    ):
        raise ValueError("A fixed front camera requires base_link calibration across lift heights")
    return parent_camera_matrix(doc, target, optical), serial


def _camera_matrix(lens: Intrinsics):
    return np.array([[lens.fx, 0, lens.ppx], [0, lens.fy, lens.ppy], [0, 0, 1.0]])


def _lens_distortion(lens: Intrinsics):
    if lens.model not in (
        "none",
        "brown_conrady",
        "inverse_brown_conrady",
        "modified_brown_conrady",
    ):
        raise ValueError(f"Unsupported RealSense lens model: {lens.model}")
    if not any(lens.coeffs):
        return "none", None
    if lens.model in ("brown_conrady", "inverse_brown_conrady"):
        return lens.model, np.asarray(lens.coeffs, dtype=np.float64)
    raise ValueError(f"Unsupported nonzero RealSense distortion: {lens.model}")


def _distortion(lens: Intrinsics):
    """Return OpenCV forward Brown-Conrady distortion coefficients or None."""
    model, coeffs = _lens_distortion(lens)
    if coeffs is None:
        return None
    if model != "brown_conrady":
        raise ValueError(f"Unsupported nonzero RealSense distortion: {lens.model}")
    return coeffs


def _apply_brown_conrady(x: np.ndarray, y: np.ndarray, coeffs: np.ndarray):
    k1, k2, p1, p2, k3 = coeffs.tolist()
    r2 = x * x + y * y
    radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return (
        x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
        y * radial + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y),
    )


def _invert_brown_conrady(x: np.ndarray, y: np.ndarray, coeffs: np.ndarray):
    if x.size == 0:
        return x.copy(), y.copy()
    points = np.stack((x, y), axis=-1).astype(np.float64).reshape(-1, 1, 2)
    inverted = cv2.undistortPointsIter(
        points,
        np.eye(3, dtype=np.float64),
        np.asarray(coeffs, dtype=np.float64),
        None,
        None,
        _UNDISTORT_CRITERIA,
    ).reshape(-1, 2)
    return inverted[:, 0], inverted[:, 1]


def _rays(lens: Intrinsics, u, v):
    model, coeffs = _lens_distortion(lens)
    x = (np.asarray(u, dtype=np.float64) - lens.ppx) / lens.fx
    y = (np.asarray(v, dtype=np.float64) - lens.ppy) / lens.fy
    if coeffs is None:
        return x, y
    if model == "inverse_brown_conrady":
        # Intel librealsense rs2_deproject_pixel_to_point evaluates the polynomial
        # directly from distorted normalized pixel coordinates to undistorted rays.
        return _apply_brown_conrady(x, y, coeffs)
    return _invert_brown_conrady(x, y, coeffs)


@lru_cache(maxsize=4)
def realsense_rectification_maps(lens: Intrinsics):
    """Return read-only OpenCV remap tables for a RealSense stream, or None if undistorted."""
    model, coeffs = _lens_distortion(lens)
    if coeffs is None:
        return None
    if model == "brown_conrady":
        return rectification_maps(_camera_matrix(lens), coeffs, (lens.width, lens.height))
    # For inverse_brown_conrady, deprojection applies F(x_d, y_d) = (x_u, y_u), so
    # cv2.remap maps each rectified pixel (x_u, y_u) to source distorted pixel F^-1(x_u, y_u).
    v, u = np.indices((lens.height, lens.width), dtype=np.float64)
    xu = (u - lens.ppx) / lens.fx
    yu = (v - lens.ppy) / lens.fy
    xd, yd = _invert_brown_conrady(xu.ravel(), yu.ravel(), coeffs)
    map_x = (lens.fx * xd.reshape(lens.height, lens.width) + lens.ppx).astype(np.float32)
    map_y = (lens.fy * yd.reshape(lens.height, lens.width) + lens.ppy).astype(np.float32)
    map_x.flags.writeable = False
    map_y.flags.writeable = False
    return map_x, map_y


@lru_cache(maxsize=2)
def _rotated_rays(calibration: Calibration, offset: float):
    rotation = np.asarray(calibration.rotation, dtype=np.float64).reshape(3, 3)
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-5
    ):
        raise ValueError("Expected a rigid depth-to-color rotation")
    lens = calibration.depth
    v, u = np.indices((lens.height, lens.width), dtype=np.float64).reshape(2, -1)
    x, y = _rays(lens, u + offset, v + offset)
    return tuple(a * x + b * y + c for a, b, c in rotation)


def _project(cal, raw_z, offset):
    color = cal.color
    rays = _rotated_rays(cal, offset)
    x, y, z = (ray * raw_z + t for ray, t in zip(rays, cal.translation_m, strict=True))
    valid = (raw_z > 0) & (z > 0)
    np.divide(x, z, out=x, where=valid)
    np.divide(y, z, out=y, where=valid)
    model, coeffs = _lens_distortion(color)
    if coeffs is not None and valid.any():
        if model == "inverse_brown_conrady":
            x[valid], y[valid] = _invert_brown_conrady(x[valid], y[valid], coeffs)
        else:
            x[valid], y[valid] = _apply_brown_conrady(x[valid], y[valid], coeffs)
    u = color.fx * x + color.ppx
    v = color.fy * y + color.ppy
    return u, v, z


def align_depth(frame: DepthFrame) -> np.ndarray:
    """Rasterize pixel footprints onto the color grid and keep the nearest optical Z in meters."""
    cal = frame.calibration
    raw_z = np.frombuffer(frame.data, "<u2").astype(np.float32) * cal.units_m
    # Opposite pixel corners account for the different depth and color fields
    # of view. Projecting centers alone would leave gaps even on a flat wall.
    u0, v0, z0 = _project(cal, raw_z, -0.5)
    u1, v1, z1 = _project(cal, raw_z, 0.5)
    # Include all color cells with nonzero overlap. Exclude cells which only
    # touch the boundary, so identical pixel grids preserve holes exactly.
    u0, v0 = np.floor(u0 + 0.5), np.floor(v0 + 0.5)
    u1, v1 = np.ceil(u1 - 0.5), np.ceil(v1 - 0.5)
    width, height = cal.color.width, cal.color.height
    valid = (
        (raw_z > 0)
        & (z0 > 0)
        & (z1 > 0)
        & (u0 >= 0)
        & (u0 <= u1)
        & (u1 < width)
        & (v0 >= 0)
        & (v0 <= v1)
        & (v1 < height)
    )
    aligned = np.full((height, width), np.inf, dtype=np.float32)
    if not valid.any():
        return np.zeros_like(aligned)
    u, v = u0[valid].astype(np.intp), v0[valid].astype(np.intp)
    du, dv = u1[valid].astype(np.intp) - u, v1[valid].astype(np.intp) - v
    if du.max() > 8 or dv.max() > 8:
        raise ValueError("Unsupported RGB-D pixel footprint")
    z = ((z0[valid] + z1[valid]) * 0.5).astype(np.float32)
    for dy in range(dv.max() + 1):
        for dx in range(du.max() + 1):
            mask = (du >= dx) & (dv >= dy)
            np.minimum.at(aligned, (v[mask] + dy, u[mask] + dx), z[mask])
    aligned[~np.isfinite(aligned)] = 0
    return aligned


def locate(pixels: np.ndarray, lens: Intrinsics, bounds):
    """Estimate a surface point from a 20x20 neighborhood clipped to the detection."""
    if pixels.shape != (lens.height, lens.width):
        raise ValueError("Expected a registered color-sized depth image")
    x1, y1, x2, y2 = bounds
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(lens.width, int(x2)), min(lens.height, int(y2))
    if x1 >= x2 or y1 >= y2:
        return None
    u, v = (x1 + x2) // 2, (y1 + y2) // 2
    window = pixels[max(y1, v - 10) : min(y2, v + 10), max(x1, u - 10) : min(x2, u + 10)]
    valid = window[np.isfinite(window) & (window > 0)]
    if not valid.size:
        return None
    z = float(np.median(valid))
    x, y = _rays(lens, np.array([u]), np.array([v]))
    return [u, v], [float(x[0] * z), float(y[0] * z), z]

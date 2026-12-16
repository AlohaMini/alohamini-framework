"""Camera extrinsic calibration documents shared by ROS and native applications."""

from __future__ import annotations

import math
from pathlib import Path

import yaml


def load_extrinsic_document(path: Path, *, allow_candidate: bool = False):
    with path.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError(f"{path}: camera extrinsic must be an object")
    status = str(document.get("status", ""))
    if not status.startswith("accepted_") and not allow_candidate:
        raise ValueError(f"refusing non-accepted camera extrinsic {path}: {status}")
    return document


def _pose(transform, path):
    xyz = transform.get("xyz_m")
    orders = [key for key in ("quaternion_xyzw", "quaternion_wxyz") if key in transform]
    if len(orders) != 1:
        raise ValueError(f"{path}: provide exactly one explicit quaternion order")
    quaternion = transform[orders[0]]
    for value, size in ((xyz, 3), (quaternion, 4)):
        if (
            not isinstance(value, list)
            or len(value) != size
            or any(
                type(component) not in (int, float) or not math.isfinite(component)
                for component in value
            )
        ):
            raise ValueError(f"{path}: translation/quaternion must be finite vectors")
    if not math.isclose(sum(component**2 for component in quaternion), 1.0, abs_tol=1e-6):
        raise ValueError(f"{path}: quaternion must have unit length")
    if orders[0] == "quaternion_wxyz":
        quaternion = [*quaternion[1:], quaternion[0]]
    return list(map(float, xyz)), list(map(float, quaternion))


def load_extrinsic(path: Path, *, allow_candidate: bool = False):
    document = load_extrinsic_document(path, allow_candidate=allow_candidate)
    transform = document.get("T_mount_link_from_camera_optical")
    if not isinstance(transform, dict):
        raise ValueError(f"{path} lacks T_mount_link_from_camera_optical")
    xyz, quaternion = _pose(transform, path)
    parent, child = document.get("mount_link"), document.get("optical_frame")
    if (
        any(
            not isinstance(frame, str)
            or not frame
            or frame.startswith("/")
            or any(c.isspace() for c in frame)
            for frame in (parent, child)
        )
        or parent == child
    ):
        raise ValueError(f"{path}: provide distinct valid mount_link and optical_frame")
    return parent, child, xyz, quaternion


def parent_camera_matrix(document, parent, optical_frame):
    """Read the calibrated parent-to-optical transform in its declared coordinate frames."""
    import numpy as np
    from alohamini.kinematics.arm import quaternion_to_matrix

    child = document.get("optical_frame")
    if "optical_frame" not in document and "T_base_from_camera_optical" in document:
        # Reviewed floor-pair exports identify the optical frame by camera name.
        child = optical_frame
    if document.get("parent_frame") != parent or child != optical_frame:
        raise ValueError(f"Expected calibration from {optical_frame} to {parent}")
    transform = document.get("T_parent_from_camera_optical")
    if not isinstance(transform, dict):
        raise ValueError("Missing T_parent_from_camera_optical")
    matrix = np.asarray(transform.get("matrix"), dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
        or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-5)
    ):
        raise ValueError("Camera extrinsic matrix must be a finite rigid transform")
    if {"xyz_m", "quaternion_xyzw", "quaternion_wxyz"} & transform.keys():
        xyz, quaternion = _pose(transform, "T_parent_from_camera_optical")
        if not np.allclose(matrix[:3, 3], xyz, rtol=0.0, atol=1e-5) or not np.allclose(
            matrix[:3, :3], quaternion_to_matrix(quaternion), rtol=0.0, atol=1e-5
        ):
            raise ValueError("Camera extrinsic matrix and pose disagree")
    return matrix

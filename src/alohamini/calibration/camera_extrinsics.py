"""Camera extrinsic calibration documents shared by ROS and native applications."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
import zipfile
from copy import deepcopy
from pathlib import Path

import yaml

from .camera_info import (
    bundled_camera_calibration_dir,
    check_contained_calibration_file,
    resolve_camera_info_path,
    validate_robot_model_name,
)

_CAMERA_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _resolve_extrinsic_in_root(
    calibration_dir: Path, camera: str, serial: str | None
) -> Path | None:
    root = calibration_dir.expanduser() / "extrinsics"
    candidates = (
        (root / camera / f"{serial}.yaml", root / f"{camera}.yaml")
        if serial is not None
        else (root / f"{camera}.yaml",)
    )
    for candidate in candidates:
        found = check_contained_calibration_file(
            calibration_dir, "extrinsics", candidate, label="Extrinsic"
        )
        if found is not None:
            return found
    return None


def resolve_extrinsic_path(
    calibration_dir: Path | str,
    camera: str,
    *,
    serial: str | None = None,
    robot_model: str | None = None,
    fallback_to_default: bool = False,
) -> Path | None:
    """Resolve an extrinsic YAML under ``<calibration_dir>/extrinsics``.

    When ``serial`` is given, prefer ``extrinsics/<camera>/<serial>.yaml`` and
    fall back to ``extrinsics/<camera>.yaml`` only when that file exists.
    When ``serial`` is omitted, look only for ``extrinsics/<camera>.yaml``.
    When no local file exists and ``fallback_to_default`` is True with
    ``robot_model`` set, fall back to ``models/<robot_model>/config/cameras``.
    """
    if not isinstance(camera, str) or not _CAMERA_NAME_RE.fullmatch(camera):
        raise ValueError(f"Invalid camera name: {camera!r}")
    if serial is not None and (
        not isinstance(serial, str) or not serial or not serial.isascii() or not serial.isalnum()
    ):
        raise ValueError(f"Invalid camera serial: {serial!r}")
    model = validate_robot_model_name(robot_model, required=fallback_to_default)
    local = _resolve_extrinsic_in_root(Path(calibration_dir), camera, serial)
    if local is not None:
        return local
    if fallback_to_default and model is not None:
        bundled = bundled_camera_calibration_dir(model)
        if bundled is not None:
            return _resolve_extrinsic_in_root(bundled, camera, serial)
    return None


def resolve_camera_calibration_pair(
    calibration_dir: Path | str,
    camera: str,
    *,
    robot_model: str | None = None,
    fallback_to_default: bool = False,
) -> tuple[Path, Path] | None:
    """Resolve a consistent ``(intrinsics, extrinsics)`` pair from one root.

    Workspace files take precedence as a unit so local intrinsics are never
    silently mixed with bundled extrinsics (or vice versa).
    """
    model = validate_robot_model_name(robot_model, required=fallback_to_default)
    local_dir = Path(calibration_dir).expanduser()
    local_intr = resolve_camera_info_path(local_dir, camera)
    local_rect = resolve_camera_info_path(local_dir, camera, rectified=True)
    local_ext = resolve_extrinsic_path(local_dir, camera)
    if local_intr is not None and local_ext is not None:
        return local_intr, local_ext
    if local_intr is not None or local_rect is not None or local_ext is not None:
        raise ValueError(
            f"{camera}: incomplete local calibration under {local_dir} "
            "(provide both intrinsics and extrinsics)"
        )
    if fallback_to_default and model is not None:
        bundled = bundled_camera_calibration_dir(model)
        if bundled is not None:
            b_intr = resolve_camera_info_path(bundled, camera)
            b_ext = resolve_extrinsic_path(bundled, camera)
            if b_intr is not None and b_ext is not None:
                return b_intr, b_ext
    return None


def load_extrinsic_document(path: Path | str, *, allow_candidate: bool = False):
    path = Path(path).expanduser()
    with path.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError(f"{path}: camera extrinsic must be an object")
    status = str(document.get("status", ""))
    if not status.startswith("accepted_") and not allow_candidate:
        raise ValueError(f"refusing non-accepted camera extrinsic {path}: {status}")
    if not allow_candidate and bool(document.get("requires_coupled_joint_offsets")):
        raise ValueError(
            f"refusing coupled joint_hand_eye extrinsic for standalone use {path}: "
            "apply and verify coupled joint offsets first"
        )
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


def _validated_matrix(transform, *, xyz=None, quaternion=None, label="matrix"):
    import numpy as np

    from alohamini.kinematics.arm import quaternion_to_matrix

    matrix = np.asarray(transform.get("matrix"), dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
        or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-5)
    ):
        raise ValueError(f"Camera extrinsic {label} must be a finite rigid transform")
    if xyz is not None and quaternion is not None:
        if not np.allclose(matrix[:3, 3], xyz, rtol=0.0, atol=1e-5) or not np.allclose(
            matrix[:3, :3], quaternion_to_matrix(quaternion), rtol=0.0, atol=1e-5
        ):
            raise ValueError(f"Camera extrinsic {label} and pose disagree")
    return matrix


def validate_extrinsic_document(
    document: dict,
    *,
    allow_candidate: bool = False,
    source: Path | str = "<extrinsic>",
):
    """Validate an already-parsed extrinsic mapping and return ``(parent, child, xyz, quat)``."""
    if not isinstance(document, dict):
        raise ValueError(f"{source}: camera extrinsic must be an object")
    status = str(document.get("status", ""))
    if not status.startswith("accepted_") and not allow_candidate:
        raise ValueError(f"refusing non-accepted camera extrinsic {source}: {status}")
    if not allow_candidate and bool(document.get("requires_coupled_joint_offsets")):
        raise ValueError(
            f"refusing coupled joint_hand_eye extrinsic for standalone use {source}: "
            "apply and verify coupled joint offsets first"
        )
    transform = document.get("T_mount_link_from_camera_optical")
    if not isinstance(transform, dict):
        raise ValueError(f"{source} lacks T_mount_link_from_camera_optical")
    xyz, quaternion = _pose(transform, source)
    if "matrix" in transform:
        _validated_matrix(transform, xyz=xyz, quaternion=quaternion, label="matrix")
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
        raise ValueError(f"{source}: provide distinct valid mount_link and optical_frame")
    return parent, child, xyz, quaternion


def load_extrinsic(path: Path | str, *, allow_candidate: bool = False):
    path = Path(path).expanduser()
    document = load_extrinsic_document(path, allow_candidate=allow_candidate)
    return validate_extrinsic_document(document, allow_candidate=allow_candidate, source=path)


def parent_camera_matrix(document, parent, optical_frame):
    """Read the calibrated parent-to-optical transform in its declared coordinate frames."""
    child = document.get("optical_frame")
    if "optical_frame" not in document and "T_base_from_camera_optical" in document:
        # Reviewed floor-pair exports identify the optical frame by camera name.
        child = optical_frame
    if document.get("parent_frame") != parent or child != optical_frame:
        raise ValueError(f"Expected calibration from {optical_frame} to {parent}")
    transform = document.get("T_parent_from_camera_optical")
    if not isinstance(transform, dict):
        raise ValueError("Missing T_parent_from_camera_optical")
    xyz = quaternion = None
    if {"xyz_m", "quaternion_xyzw", "quaternion_wxyz"} & transform.keys():
        xyz, quaternion = _pose(transform, "T_parent_from_camera_optical")
    return _validated_matrix(transform, xyz=xyz, quaternion=quaternion, label="matrix")


def install_reviewed_floor_pair(
    archive: Path | str,
    root: Path | str,
    review_path: Path | str,
) -> list[Path]:
    """Install a SHA-256-verified reviewed forward/chest floor-pair calibration archive."""
    archive = Path(archive).expanduser()
    root = Path(root).expanduser()
    review_path = Path(review_path).expanduser()
    review = json.loads(review_path.read_text(encoding="utf-8"))
    status, digest = review["status"], review["archive_sha256"]
    if not isinstance(status, str) or not status.startswith("accepted_"):
        raise ValueError("an accepted deployment review is required")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError("review archive digest mismatch")
    documents = {}
    with zipfile.ZipFile(archive) as bundle:
        for cam in ("forward", "chest"):
            raw = yaml.safe_load(bundle.read(f"intrinsic_review/historical_candidates/{cam}.yaml"))
            rect = json.loads(bundle.read(f"floor_pair/review_config/{cam}.json"))
            ext = yaml.safe_load(bundle.read(f"floor_pair/{cam}-ground-candidate.yaml"))
            raw.update(status=status, image_geometry="raw", review_sha256=digest)
            rectified = deepcopy(raw)
            matrix = rect["K_new"]
            coeff_count = len(raw.get("distortion_coefficients", {}).get("data", [])) or 5
            rectified.update(image_geometry="rectified", rectification=rect)
            rectified["camera_matrix"]["data"] = sum(matrix, [])
            rectified["distortion_coefficients"]["data"] = [0.0] * coeff_count
            rectified["projection_matrix"]["data"] = sum((row + [0.0] for row in matrix), [])
            ext.update(
                status=status,
                review_sha256=digest,
                deployment_scope=review["deployment_scope"],
            )
            documents[f"intrinsics/{cam}.yaml"] = raw
            documents[f"intrinsics/{cam}_rectified.yaml"] = rectified
            documents[f"extrinsics/{cam}.yaml"] = ext
    files = {
        root / key: yaml.safe_dump(value, sort_keys=False).encode()
        for key, value in documents.items()
    }
    for target, data in files.items():
        if target.exists() and target.read_bytes() != data:
            raise FileExistsError(f"existing different calibration: {target}")
    for target, data in files.items():
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                temp_path = Path(tmp.name)
                tmp.write(data)
            temp_path.replace(target)
        except BaseException:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise
    return list(files)

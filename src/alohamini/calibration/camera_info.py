from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import yaml

_CAMERA_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def validate_robot_model_name(
    robot_model: str | None, *, required: bool = False
) -> str | None:
    """Validate ``robot_model`` against the model catalog when set or required."""
    if robot_model is None:
        if required:
            raise ValueError("robot_model is required when fallback_to_default is enabled")
        return None
    if not isinstance(robot_model, str) or not robot_model.strip():
        raise ValueError(f"Invalid robot_model: {robot_model!r}")
    from alohamini.model import get_robot_model

    model = robot_model.strip()
    get_robot_model(model)
    return model


def bundled_camera_calibration_dir(robot_model: str = "alohamini2pro") -> Path | None:
    """Return the bundled model-default camera calibration directory when present.

    Prefers a per-model override at ``models/<robot_model>/config/cameras`` and
    otherwise uses the shared ``models/cameras`` pack when ``robot_model`` is
    listed in ``models/cameras/manifest.yaml``.
    """
    from alohamini.model import get_robot_model

    model = get_robot_model(robot_model)
    per_model = model.directory / "config" / "cameras"
    if per_model.is_dir():
        return per_model
    shared = model.directory.parent / "cameras"
    manifest_path = shared / "manifest.yaml"
    if shared.is_dir() and manifest_path.is_file():
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        supported = manifest.get("supported_models") if isinstance(manifest, dict) else None
        if isinstance(supported, list) and robot_model in supported:
            return shared
    return None


def is_default_camera_calibration_dir(calibration_dir: str | Path) -> bool:
    """Return True when ``calibration_dir`` points to the default workspace cameras folder."""
    from alohamini.paths import WorkspacePaths

    return Path(calibration_dir).expanduser().resolve() == (
        WorkspacePaths().calibration / "cameras"
    ).resolve()


def check_contained_calibration_file(
    calibration_dir: Path, subdir: str, candidate: Path, *, label: str
) -> Path | None:
    """Verify ``candidate`` stays inside ``calibration_dir/subdir`` and is a regular file.

    Returns ``candidate`` when present and valid, ``None`` when absent, and raises
    ``ValueError`` on symlink escapes, symlinked subdirectories escaping the root,
    dangling symlinks, or non-regular files (e.g. directories).
    """
    base_dir = calibration_dir.expanduser()
    base_root = base_dir.resolve()
    sub_dir = base_dir / subdir
    if sub_dir.exists() or sub_dir.is_symlink():
        sub_root = sub_dir.resolve()
        if not sub_root.is_relative_to(base_root):
            raise ValueError(f"{label} directory escapes calibration_dir: {sub_dir}")
        if not sub_root.is_dir():
            raise ValueError(f"{label} directory is not a valid directory: {sub_dir}")
    else:
        sub_root = (base_root / subdir).resolve()
    if candidate.exists() or candidate.is_symlink():
        resolved = candidate.resolve()
        if not resolved.is_relative_to(sub_root) or not resolved.is_relative_to(base_root):
            raise ValueError(f"{label} path escapes calibration_dir/{subdir}: {candidate}")
        if not resolved.is_file():
            raise ValueError(
                f"{label} path is not a regular file (dangling symlink or directory): {candidate}"
            )
        return candidate
    return None


def resolve_camera_info_path(
    calibration_dir: str | Path,
    camera: str,
    *,
    rectified: bool = False,
    robot_model: str | None = None,
    fallback_to_default: bool = False,
) -> Path | None:
    """Resolve an intrinsics YAML under ``<calibration_dir>/intrinsics``.

    Checks ``calibration_dir`` first; if a local file exists there (including a
    candidate), it is returned so local workspace overrides are never silently
    bypassed. Dangling symlinks or escaping symlinks fail fast. When
    ``rectified=True``, never falls back to a bundled rectified file if a local
    raw ``<camera>.yaml`` exists.
    """
    if not isinstance(camera, str) or not _CAMERA_NAME_RE.fullmatch(camera):
        raise ValueError(f"Invalid camera name: {camera!r}")
    model = validate_robot_model_name(robot_model, required=fallback_to_default)
    local_dir = Path(calibration_dir).expanduser()
    filename = f"{camera}_rectified.yaml" if rectified else f"{camera}.yaml"
    local_match = check_contained_calibration_file(
        local_dir, "intrinsics", local_dir / "intrinsics" / filename, label="Camera info"
    )
    if local_match is not None:
        return local_match
    if rectified:
        local_raw = check_contained_calibration_file(
            local_dir,
            "intrinsics",
            local_dir / "intrinsics" / f"{camera}.yaml",
            label="Camera info",
        )
        if local_raw is not None:
            return None
    if fallback_to_default and model is not None:
        bundled = bundled_camera_calibration_dir(model)
        if bundled is not None:
            return check_contained_calibration_file(
                bundled, "intrinsics", bundled / "intrinsics" / filename, label="Camera info"
            )
    return None


def load_camera_info_document(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError("camera info YAML must contain an object")
    for field in (
        "image_width",
        "image_height",
        "camera_name",
        "camera_matrix",
        "distortion_model",
        "distortion_coefficients",
        "rectification_matrix",
        "projection_matrix",
        "frame_id",
    ):
        if field not in document:
            raise ValueError(f"camera info YAML lacks {field}")
    expected_sizes = {
        "camera_matrix": 9,
        "rectification_matrix": 9,
        "projection_matrix": 12,
    }
    for field, size in expected_sizes.items():
        data = document[field].get("data") if isinstance(document[field], dict) else None
        if not isinstance(data, list) or len(data) != size:
            raise ValueError(f"{field}.data must contain {size} values")
    distortion = document["distortion_coefficients"]
    if not isinstance(distortion, dict) or not isinstance(distortion.get("data"), list):
        raise ValueError("distortion_coefficients.data must be a list")
    if any(
        type(document[key]) is not int or not 1 <= document[key] <= 4096
        for key in ("image_width", "image_height")
    ):
        raise ValueError("camera info image dimensions must be positive")
    for key in ("camera_name", "frame_id", "distortion_model"):
        if not isinstance(document[key], str) or not document[key].strip():
            raise ValueError(f"camera info {key} must be a nonempty string")
    for key in (*expected_sizes, "distortion_coefficients"):
        if any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in document[key]["data"]
        ):
            raise ValueError(f"{key}.data must contain finite numbers")
    matrix = document["camera_matrix"]["data"]
    if matrix[0] <= 0 or matrix[4] <= 0 or not math.isclose(matrix[8], 1.0):
        raise ValueError("camera matrix must have positive focal lengths and K[2,2]=1")
    return document


def camera_info_is_accepted(document: dict[str, Any]) -> bool:
    """Unmarked ROS CameraInfo YAMLs are installed inputs, not bundled candidates."""
    status = document.get("status")
    return status is None or (isinstance(status, str) and status.startswith("accepted_"))


def validate_frame_against_camera_info(
    document: dict[str, Any], camera_name: str, width: int, height: int
) -> None:
    if document["camera_name"] != camera_name:
        raise ValueError(
            f"camera info name {document['camera_name']!r} does not match {camera_name!r}"
        )
    expected = (int(document["image_width"]), int(document["image_height"]))
    if expected != (width, height):
        raise ValueError(
            f"camera frame is {width}x{height}, calibration expects {expected[0]}x{expected[1]}"
        )

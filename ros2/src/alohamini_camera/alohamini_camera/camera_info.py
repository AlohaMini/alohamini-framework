"""Shared platform interfaces used by the ROS adapter."""

from pathlib import Path

from alohamini.calibration.camera_info import (
    camera_info_is_accepted as camera_info_is_accepted,
    is_default_camera_calibration_dir as is_default_camera_calibration_dir,
    load_camera_info_document as load_camera_info_document,
    resolve_camera_info_path as resolve_camera_info_path,
    validate_frame_against_camera_info as validate_frame_against_camera_info,
    validate_robot_model_name as validate_robot_model_name,
)


def resolve_use_model_defaults(value: object, calibration_dir: Path, robot_model: str) -> tuple[str, bool]:
    """Validate ``robot_model`` and ``use_model_defaults`` (bool or 'auto'/'true'/'false')."""
    if isinstance(value, bool):
        fallback = value
    elif isinstance(value, str):
        mode = value.strip().lower()
        if mode not in ("auto", "true", "false"):
            raise ValueError("use_model_defaults must be 'auto', 'true', 'false', or boolean")
        fallback = (
            is_default_camera_calibration_dir(calibration_dir) if mode == "auto" else mode == "true"
        )
    else:
        raise ValueError("use_model_defaults must be 'auto', 'true', 'false', or boolean")
    validated_model = validate_robot_model_name(robot_model, required=True)
    return validated_model, fallback

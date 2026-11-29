"""Shared platform interfaces used by the ROS adapter."""

from alohamini.calibration.camera_info import (
    camera_info_is_accepted as camera_info_is_accepted,
    load_camera_info_document as load_camera_info_document,
    validate_frame_against_camera_info as validate_frame_against_camera_info,
)

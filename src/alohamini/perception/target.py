"""Local perception-to-planning contract. Timestamps refer to capture, not inference."""

from __future__ import annotations

from alohamini._validation import finite_number, identifier

TARGET_ENDPOINT = "tcp://127.0.0.1:5558"
MAX_AGE_S = 0.5


def target_position(message, *, frame: str, camera: str, serial: str, class_id: int, now: float):
    """Validate one detection before handing its XYZ coordinates to the offline planner."""
    if not isinstance(message, dict):
        raise ValueError("Expected a 3D detection object")
    identifier(frame, "target frame")
    identifier(camera, "camera name")
    identifier(serial, "camera serial")
    finite_number(now, "current time")
    if (
        message.get("frame_id") != frame
        or message.get("camera_name") != camera
        or message.get("camera_serial") != serial
        or type(class_id) is not int
        or class_id < 0
        or type(message.get("class_id")) is not int
        or message["class_id"] != class_id
    ):
        raise ValueError("Target frame, camera, serial or class mismatch")
    identifier(message.get("host_session_id"), "Host session")
    if type(message.get("sequence")) is not int or message["sequence"] < 1:
        raise ValueError("Missing capture sequence")
    for key in ("timestamp", "confidence", "x", "y", "z"):
        finite_number(message.get(key), key)
    if not 0 <= message["confidence"] <= 1 or abs(now - message["timestamp"]) > MAX_AGE_S:
        raise ValueError("Invalid confidence or stale target")
    return tuple(float(message[key]) for key in ("x", "y", "z"))

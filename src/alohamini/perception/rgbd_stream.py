"""Subscribe to paired Host RGB-D frames and track the active camera and session."""

from contextlib import contextmanager

import cv2
import numpy as np
import zmq

from alohamini.protocol import MAX_FRAME_BYTES, CameraFrame, parse_rgbd_message

from .rgbd import DepthFrame


@contextmanager
def subscribe_rgbd(context, host: str, camera: str, *, port: int = 5557):
    with context.socket(zmq.SUB) as sub:
        sub.linger = 0
        sub.rcvhwm = 2
        sub.maxmsgsize = MAX_FRAME_BYTES
        sub.subscribe(f"rgbd/{camera}".encode())
        sub.connect(f"tcp://{host}:{port}")
        yield sub


class RGBDStreamError(ValueError):
    """Camera, session or frame sequence no longer matches the stream."""


class RGBDStream:
    def __init__(self, camera: str, serial: str | None = None):
        self.camera = camera
        self.serial = serial
        self.session = None
        self.sequence = 0

    def parse(
        self,
        parts: list[bytes],
        *,
        expected_session: str | None = None,
        since: float | None = None,
    ) -> tuple[CameraFrame, DepthFrame] | None:
        """Ignore captures before a Host monotonic timestamp without binding to them."""
        frame, depth = parse_rgbd_message(parts)
        if (
            frame.camera_name != self.camera
            or (expected_session is not None and frame.host_session_id != expected_session)
            or (self.session is not None and frame.host_session_id != self.session)
        ):
            raise RGBDStreamError("Unexpected RGB-D session or camera")
        if since is not None and frame.capture_monotonic_s < since:
            return None
        if frame.sequence <= self.sequence:
            raise RGBDStreamError("RGB-D sequence regressed")
        if self.serial is not None and self.serial != depth.calibration.serial:
            raise ValueError("RealSense serial changed or differs from calibration")
        self.session = frame.host_session_id
        self.sequence = frame.sequence
        self.serial = depth.calibration.serial
        return frame, depth


def decode_rgbd_bgr(frame: CameraFrame) -> np.ndarray:
    """RGB-D uses standard JPEG byte order, unlike the Host snapshot stream."""
    image = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (frame.height, frame.width):
        raise ValueError("Color JPEG dimensions differ from the stream metadata")
    return image

"""Detector interface and localization independent of the camera transport and planner."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from alohamini.protocol import CameraFrame

from .geometry import align_depth, locate
from .rgbd import DepthFrame


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int

    def __post_init__(self):
        if (
            len(self.xyxy) != 4
            or not all(map(math.isfinite, self.xyxy))
            or not 0 <= self.confidence <= 1
            or type(self.class_id) is not int
            or self.class_id < 0
        ):
            raise ValueError("Invalid detection")


class Detector(Protocol):
    def detect(self, bgr: np.ndarray) -> Iterable[Detection]: ...


class YoloDetector:
    def __init__(self, weights: Path, confidence=0.5, class_id=None, device=None):
        if not weights.is_file() or weights.suffix != ".pt":
            raise ValueError("Provide a local YOLO .pt detection model")
        if not 0 < confidence <= 1:
            raise ValueError("Invalid confidence threshold")
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("Install ultralytics in the detection environment") from error
        self._model = YOLO(str(weights.resolve()))
        if self._model.task != "detect" or (
            class_id is not None and class_id not in self._model.names
        ):
            raise ValueError("Expected YOLO detection weights and a valid class ID")
        self._options = dict(
            conf=confidence,
            classes=None if class_id is None else [class_id],
            device=device,
            verbose=False,
        )

    def detect(self, bgr):
        result = self._model.predict(bgr, **self._options)[0]
        return [
            Detection(tuple(row[:4]), row[4], int(row[5]))
            for row in result.boxes.data.cpu().tolist()
        ]


def targets(
    frame: CameraFrame,
    depth: DepthFrame,
    detections: Iterable[Detection],
    *,
    transform=None,
    target=None,
):
    """Yield surface positions, never robot commands. Coordinates and offsets are in meters."""
    if (transform is None) != (target is None):
        raise ValueError("A target frame and optical transform must be supplied together")
    detections = list(detections)
    if not detections:
        return
    pixels = align_depth(depth)
    for detection in detections:
        measured = locate(pixels, depth.calibration.color, detection.xyxy)
        if measured is None:
            continue
        pixel, camera_xyz = measured
        xyz = camera_xyz if transform is None else (transform @ [*camera_xyz, 1.0])[:3].tolist()
        if not all(map(math.isfinite, xyz)):
            continue
        yield {
            "x": xyz[0],
            "y": xyz[1],
            "z": xyz[2],
            "frame_id": target or f"{frame.camera_name}_camera_optical",
            "confidence": detection.confidence,
            "class_id": detection.class_id,
            "pixel": pixel,
            "cam_xyz": camera_xyz,
            "timestamp": frame.capture_unix_ns / 1e9,
            "host_session_id": frame.host_session_id,
            "sequence": frame.sequence,
            "camera_name": frame.camera_name,
            "camera_serial": depth.calibration.serial,
            **({"lift": asdict(depth.lift)} if depth.lift is not None else {}),
        }

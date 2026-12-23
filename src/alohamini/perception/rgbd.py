"""Raw synchronized RGB-D measurements. No RealSense SDK is required by consumers."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from alohamini._validation import finite_number, identifier
from alohamini.calibration.lift import LIFT_FEEDBACK_TOLERANCE_M

MAX_RGBD_SKEW_MS = 1000 / 60  # Half a frame at the D435i's 30 Hz capture rate.
MAX_LIFT_AGE_S = 0.04  # Two 50 Hz feedback cycles, measured on the Host clock.


@dataclass(frozen=True)
class LiftSample:
    """Measured physical height and the Host's range at camera read completion."""

    robot_model: str
    height_m: float
    minimum_m: float
    maximum_m: float
    age_s: float

    def __post_init__(self):
        identifier(self.robot_model, "robot model")
        for value in (self.height_m, self.minimum_m, self.maximum_m, self.age_s):
            finite_number(value, "lift sample")
        if (
            not self.minimum_m < self.maximum_m
            or not self.minimum_m - LIFT_FEEDBACK_TOLERANCE_M - 1e-12
            <= self.height_m
            <= self.maximum_m + LIFT_FEEDBACK_TOLERANCE_M + 1e-12
        ):
            raise ValueError("Lift feedback outside physical range")
        if not 0 <= self.age_s <= MAX_LIFT_AGE_S:
            raise ValueError("Missing synchronized lift feedback")

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Expected a capture-time lift sample")
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError("Malformed lift feedback") from exc


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float
    model: str
    coeffs: tuple[float, ...]

    def __post_init__(self):
        if any(type(n) is not int or not 1 <= n <= 4096 for n in (self.width, self.height)):
            raise ValueError("Invalid RGB-D dimensions")
        if self.width * self.height > 4 * 1024 * 1024:
            raise ValueError("RGB-D grid exceeds the pixel limit")
        identifier(self.model, "distortion model")
        if len(self.coeffs) != 5:
            raise ValueError("Expected five RealSense distortion coefficients")
        for value in (self.fx, self.fy, self.ppx, self.ppy, *self.coeffs):
            finite_number(value, "intrinsics")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("Focal lengths must be positive")


@dataclass(frozen=True)
class Calibration:
    """Rotation is row-major. Translation is in meters in the color optical frame."""

    serial: str
    units_m: float
    color: Intrinsics
    depth: Intrinsics
    rotation: tuple[float, ...]
    translation_m: tuple[float, ...]

    def __post_init__(self):
        identifier(self.serial, "RealSense serial")
        if not self.serial.isascii() or not self.serial.isalnum():
            raise ValueError("Invalid RealSense serial")
        if len(self.rotation) != 9 or len(self.translation_m) != 3:
            raise ValueError("Invalid depth-to-color transform")
        for value in (self.units_m, *self.rotation, *self.translation_m):
            finite_number(value, "depth calibration")
        if self.units_m <= 0:
            raise ValueError("Depth unit must be positive")

    @classmethod
    def from_dict(cls, data):
        def lens(doc):
            return Intrinsics(**{**doc, "coeffs": tuple(doc["coeffs"])})

        try:
            return cls(
                data["serial"],
                data["units_m"],
                lens(data["color"]),
                lens(data["depth"]),
                tuple(data["rotation"]),
                tuple(data["translation_m"]),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid RGB-D calibration") from exc


@dataclass(frozen=True)
class DepthFrame:
    """Depth samples in the original Z16 grid, with timestamps in a common SDK domain."""

    calibration: Calibration
    data: bytes
    clock: str
    color_ms: float
    depth_ms: float
    # Optional raw samples (stream, timestamp_ms, x, y, z), in rad/s or m/s².
    imu: tuple[tuple, ...] = ()
    lift: LiftSample | None = None

    def __post_init__(self):
        identifier(self.clock, "RGB-D timestamp domain")
        for stamp in (self.color_ms, self.depth_ms):
            finite_number(stamp, "RGB-D timestamp")
        if abs(self.color_ms - self.depth_ms) > MAX_RGBD_SKEW_MS:
            raise ValueError("Color and depth timestamps differ by over half a 30 Hz period")
        lens = self.calibration.depth
        if not isinstance(self.data, bytes) or len(self.data) != lens.width * lens.height * 2:
            raise ValueError("Depth image does not match calibration")
        if len(self.imu) > 128:
            raise ValueError("Excessive IMU batch")
        for sample in self.imu:
            if len(sample) != 5 or sample[0] not in ("gyro", "accel"):
                raise ValueError("Invalid IMU sample")
            for value in sample[1:]:
                finite_number(value, "IMU sample")

    def metadata(self):
        return {
            "encoding": "raw_z16le_zlib",
            "calibration": asdict(self.calibration),
            "clock": self.clock,
            "color_ms": self.color_ms,
            "depth_ms": self.depth_ms,
            "imu": self.imu,
            **({"lift": asdict(self.lift)} if self.lift is not None else {}),
        }

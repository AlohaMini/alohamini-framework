# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Capture and image handling adapted from LeRobot OpenCVCamera and AlohaMini Host.
"""Camera capture and JPEG production outside the motor-control process/thread."""

from __future__ import annotations

import logging
import math
import multiprocessing
import platform
import threading
import time
from collections import deque
from dataclasses import dataclass
from queue import Empty, Full

from alohamini.hardware.realsense import RealSenseCapture
from alohamini.perception.rgbd import DepthFrame

_MAX_JPEG_BYTES = 8 * 1024 * 1024
# Keep the on-demand 5556 JPEG encoder awake across slow synchronous inference
# pauses (e.g. first-step compile / VLA round-trips exceeding 1 s and up to
# ExecutionConfig.max_prediction_age_s = 5.0 s) while still sleeping when idle.
_LEGACY_IMAGE_IDLE_S = 10.0
_PREVIEW = 1
_RGBD = 2


@dataclass(frozen=True)
class CameraConfig:
    device: str | int | None
    width: int = 640
    height: int = 480
    fps: int = 30
    rotation: int = 0
    mjpeg: bool = False
    realsense_serial: str | None = None
    realsense_depth: bool = False
    realsense_imu: bool = False
    rgbd_fps: int = 5

    def __post_init__(self) -> None:
        if type(self.rgbd_fps) is not int or self.rgbd_fps not in (5, 10):
            raise ValueError("Expected RGB-D publication at 5 or 10 Hz")
        if type(self.realsense_imu) is not bool or (
            self.realsense_imu and not self.realsense_depth
        ):
            raise ValueError("RealSense IMU samples require RGB-D capture")
        if type(self.realsense_depth) is not bool or (
            self.realsense_depth and (not self.realsense_serial or self.rotation)
        ):
            raise ValueError("RGB-D requires an unrotated RealSense camera")
        if self.realsense_serial is not None:
            if self.device is not None or not (
                isinstance(self.realsense_serial, str)
                and self.realsense_serial.isascii()
                and self.realsense_serial.isalnum()
            ):
                raise ValueError("RealSense capture requires a serial number and no V4L2 device")
            if self.mjpeg:
                raise ValueError("RealSense RGB capture does not support MJPEG passthrough")
        else:
            if isinstance(self.device, str) and self.device.isascii() and self.device.isdecimal():
                object.__setattr__(self, "device", int(self.device))
            if not (
                (type(self.device) is int and 0 <= self.device < 60)
                or (
                    isinstance(self.device, str)
                    and self.device.startswith("/dev/")
                    and "\x00" not in self.device
                )
            ):
                raise ValueError(
                    "Camera device must be a local index (0–59) or explicit /dev/ path"
                )
        for name, maximum in (("width", 4096), ("height", 2160), ("fps", 30)):
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= maximum:
                raise ValueError(f"{name} must be an integer in [1, {maximum}]")
        if type(self.rotation) is not int or self.rotation not in (0, 90, 180, 270):
            raise ValueError("rotation must be 0, 90, 180 or 270 degrees clockwise")
        if type(self.mjpeg) is not bool or (self.mjpeg and self.rotation):
            raise ValueError("MJPEG passthrough requires a boolean flag and rotation=0")


def camera_backend():
    """Select the local capture API without accepting video files or network URLs."""
    import cv2

    system = platform.system()
    if system == "Darwin":
        return cv2.CAP_AVFOUNDATION
    if system == "Linux":
        return cv2.CAP_V4L2
    raise ValueError("Local camera capture supports Linux and macOS")


@dataclass(frozen=True)
class JpegSnapshot:
    """Standard JPEG and dimensions from one capture, for the camera-only stream."""

    capture_monotonic_s: float
    jpeg: bytes
    width: int
    height: int
    depth: DepthFrame | None = None
    preview: bool = True


def _configure_v4l2(capture, config, cv2):
    if config.mjpeg:
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        if not capture.set(cv2.CAP_PROP_FOURCC, fourcc):
            raise OSError(f"Camera rejected MJPG capture: {config.device}")
    for prop, value in (
        (cv2.CAP_PROP_FRAME_WIDTH, config.width),
        (cv2.CAP_PROP_FRAME_HEIGHT, config.height),
        (cv2.CAP_PROP_FPS, config.fps),
    ):
        if not capture.set(prop, value):
            raise OSError(f"Camera rejected property {prop}={value}")
    actual_fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isclose(config.fps, actual_fps, rel_tol=1e-3):
        raise OSError(f"Camera failed to set fps={config.fps} (actual_fps={actual_fps})")
    if config.mjpeg:
        if (
            capture.get(cv2.CAP_PROP_FOURCC) != fourcc
            or capture.get(cv2.CAP_PROP_FRAME_WIDTH) != config.width
            or capture.get(cv2.CAP_PROP_FRAME_HEIGHT) != config.height
        ):
            raise OSError(f"Camera did not negotiate the MJPG profile: {config.device}")
        if (
            not capture.set(cv2.CAP_PROP_CONVERT_RGB, 0)
            or capture.get(cv2.CAP_PROP_CONVERT_RGB)
        ):
            raise OSError(f"Camera rejected compressed-frame reads: {config.device}")


class _V4L2Capture:
    """Reopen the configured path in the capture child after a transient USB loss."""

    _backoff = (0.1, 0.2, 0.4, 0.8, 1.6)

    def __init__(self, config, output, stop):
        self.config, self.output, self.stop = config, output, stop
        self.device = None
        self.has_frames = False

    def release(self):
        if self.device is not None:
            self.device.release()
            self.device = None

    def _invalidate(self):
        # A disconnect marker must not be dropped behind a full queue of old frames.
        while self.has_frames and not self.stop.is_set():
            try:
                self.output.put((None, None, None, None), timeout=0.05)
                self.has_frames = False
            except Full:
                continue

    def read(self):
        import cv2

        retries = failures = 0
        while not self.stop.is_set():
            if self.device is None:
                try:
                    self.device = cv2.VideoCapture(self.config.device, cv2.CAP_V4L2)
                    opened = self.device.isOpened()
                except (cv2.error, OSError):
                    opened = False
                if opened:
                    # Profile mismatches are configuration errors, not disconnects.
                    _configure_v4l2(self.device, self.config, cv2)
                else:
                    self.release()
            if self.device is not None:
                try:
                    ok, frame = self.device.read()
                except (cv2.error, OSError):
                    self._invalidate()
                else:
                    if ok and frame is not None:
                        if retries:
                            logging.info("Camera %s reconnected", self.config.device)
                        self.has_frames = True
                        return True, frame
                    self._invalidate()
                    if failures < 10:
                        failures += 1
                        self.stop.wait(0.01)
                        continue
                self.release()
                failures = 0
            if retries == len(self._backoff):
                raise OSError(
                    f"Camera {self.config.device} unavailable after {retries} retries"
                )
            delay = self._backoff[retries]
            retries += 1
            logging.warning(
                "Camera %s unavailable, retry %d in %.1fs", self.config.device, retries, delay
            )
            if self.stop.wait(delay):
                break
        return False, None


def _capture(config: CameraConfig, output, stop, stream_enabled, legacy_until=None) -> None:
    """Child owns the capture backend; a stuck driver can be terminated on shutdown."""
    capture = None
    # Do not let an unread IPC queue keep the child alive during shutdown.
    output.cancel_join_thread()
    try:
        import cv2

        cv2.setNumThreads(1)
        if config.realsense_serial is not None:
            capture = RealSenseCapture(config)
        elif platform.system() == "Darwin" or type(config.device) is int:
            if platform.system() == "Darwin" and type(config.device) is not int:
                raise ValueError("macOS cameras require a numeric index; run alohamini find-cameras")
            capture = cv2.VideoCapture(config.device, camera_backend())
            if not capture.isOpened():
                hint = (
                    "; allow camera access for the terminal/app in macOS Privacy & Security"
                    if platform.system() == "Darwin"
                    else ""
                )
                raise OSError(f"Cannot open camera: {config.device}{hint}")
            for prop, value in (
                (cv2.CAP_PROP_FRAME_WIDTH, config.width),
                (cv2.CAP_PROP_FRAME_HEIGHT, config.height),
                (cv2.CAP_PROP_FPS, config.fps),
            ):
                if not capture.set(prop, value):
                    raise OSError(f"Camera rejected property {prop}={value}")
            actual_fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isclose(config.fps, actual_fps, rel_tol=1e-3):
                raise OSError(f"Camera failed to set fps={config.fps} (actual_fps={actual_fps})")
        else:
            capture = _V4L2Capture(config, output, stop)
        preview_stride = (
            math.ceil(config.fps / 15) if config.mjpeg or config.realsense_serial else 1
        )
        depth_stride = math.ceil(config.fps / config.rgbd_fps)
        failures = 0
        timing = {
            "frames": 0,
            "capture_ms": 0.0,
            "legacy_frames": 0,
            "encode_ms": 0.0,
            "stream_frames": 0,
            "stream_encode_ms": 0.0,
            "stream_errors": 0,
        }
        while not stop.is_set():
            read_started = time.perf_counter()
            ok, captured = capture.read()
            capture_done = time.perf_counter()
            stamp = time.monotonic()
            source_jpeg = None
            if ok and captured is not None and config.mjpeg:
                source_jpeg = captured.tobytes()
                ok = (
                    len(source_jpeg) <= _MAX_JPEG_BYTES
                    and source_jpeg.startswith(b"\xff\xd8")
                    and b"\xff\xd9" in source_jpeg[-32:]
                )
            if not ok or captured is None:
                failures += 1
                if failures > 10:
                    raise OSError("Camera exceeded ten consecutive read failures")
                stop.wait(0.01)
                continue
            failures = 0
            timing["frames"] += 1
            timing["capture_ms"] += (capture_done - read_started) * 1e3
            jpeg = None
            legacy_due = legacy_until is None or stamp < legacy_until.value
            if not config.mjpeg or legacy_due:
                bgr = cv2.imdecode(captured, cv2.IMREAD_COLOR) if config.mjpeg else captured
                if bgr is None or bgr.shape[:2] != (config.height, config.width):
                    raise OSError("Camera resolution does not match configuration")
                if config.rotation:
                    bgr = cv2.rotate(
                        bgr,
                        {
                            90: cv2.ROTATE_90_CLOCKWISE,
                            180: cv2.ROTATE_180,
                            270: cv2.ROTATE_90_COUNTERCLOCKWISE,
                        }[config.rotation],
                    )
            if legacy_due:
                # Keep the deployed 5556 color convention for legacy consumers.
                frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                if not ok:
                    raise OSError("Camera JPEG encoding failed")
                jpeg = buffer.tobytes()
                if len(jpeg) > _MAX_JPEG_BYTES:
                    raise OSError("Encoded camera frame exceeds 8 MiB")
                timing["legacy_frames"] += 1
                timing["encode_ms"] += (time.perf_counter() - capture_done) * 1e3
            stream = None
            demand = stream_enabled.value
            index = timing["frames"] - 1
            preview_due = bool(demand & _PREVIEW) and index % preview_stride == 0
            depth_due = demand & _RGBD and index % depth_stride == 0
            if preview_due or depth_due:
                if source_jpeg is not None:
                    stream = JpegSnapshot(stamp, source_jpeg, config.width, config.height)
                    timing["stream_frames"] += 1
                else:
                    # Standard JPEG uses BGR input to OpenCV's encoder.
                    started = time.perf_counter()
                    try:
                        ok, encoded = cv2.imencode(
                            ".jpg",
                            bgr,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 70],
                        )
                        if not ok or len(encoded) > _MAX_JPEG_BYTES:
                            raise OSError("Camera stream JPEG encoding failed or exceeded 8 MiB")
                        depth = None
                        if depth_due:
                            try:
                                depth = capture.raw_depth()
                            except (RuntimeError, ValueError) as error:
                                timing["stream_errors"] += 1
                                if timing["stream_errors"] == 1:
                                    logging.warning("RealSense depth capture failed: %s", error)
                        stream = JpegSnapshot(
                            stamp, encoded.tobytes(), bgr.shape[1], bgr.shape[0],
                            depth, preview_due,
                        )
                        timing["stream_frames"] += 1
                    except Exception:
                        # Optional streaming must not invalidate camera capture.
                        timing["stream_errors"] += 1
                    finally:
                        timing["stream_encode_ms"] += (time.perf_counter() - started) * 1e3
            if jpeg is None and stream is None and timing["frames"] % config.fps:
                continue  # Idle cameras still report capture timing once per second.
            try:
                output.put_nowait((stamp, jpeg, dict(timing), stream))
            except Full:
                pass  # Bounded delivery; never delay capture for a slow consumer.
    except Exception as exc:
        try:
            output.put_nowait((None, None, f"{type(exc).__name__}: {exc}", None))
        except Full:
            pass
    finally:
        if capture is not None:
            capture.release()


class OpenCVCamera:
    """Eight-frame Host-clock cache, populated by an independent capture worker.

    read_frame_history never waits for hardware or IPC. Capture timestamps mark
    read completion, not exposure. JPEG color semantics match the deployed 5556
    Host. close is bounded even if VideoCapture.read never returns.
    """

    def __init__(self, config: CameraConfig) -> None:
        if not isinstance(config, CameraConfig):
            raise TypeError("Expected CameraConfig")
        self.config = config
        self._history = deque(maxlen=8)
        self._lock = threading.Lock()
        self._error: str | None = None
        self._timing = {"frames": 0, "capture_ms": 0.0, "encode_ms": 0.0}
        self._process = self._receiver = self._queue = self._stop = None
        self._stream_enabled = None
        self._legacy_until = None
        self._stream_requested = False
        self._stream_snapshot = None
        self._receiver_stop = threading.Event()
        self._used = self._closed = False

    def start(self) -> None:
        if self._used or self._closed:
            raise RuntimeError("Create a new camera for each Host session")
        self._used = True
        context = multiprocessing.get_context("spawn")
        self._queue = context.Queue(maxsize=8)
        self._stop = context.Event()
        with self._lock:
            # The capture child only reads this flag. No process-shared lock
            # may be acquired while holding the Host's camera-cache lock.
            self._stream_enabled = context.Value("b", self._stream_requested, lock=False)
        args = (self.config, self._queue, self._stop, self._stream_enabled)
        if self.config.mjpeg or self.config.realsense_serial:
            self._legacy_until = context.Value("d", 0.0, lock=False)
            args += (self._legacy_until,)
        self._process = context.Process(
            target=_capture,
            args=args,
            daemon=True,
        )
        try:
            self._process.start()
            self._receiver = threading.Thread(
                target=self._receive, daemon=True, name="alohamini-camera-cache"
            )
            self._receiver.start()
        except BaseException:
            self.close()
            raise

    def _receive(self) -> None:
        while not self._receiver_stop.is_set():
            try:
                stamp, jpeg, error, stream = self._queue.get(timeout=0.1)
            except Empty:
                if self._receiver_stop.is_set():
                    return
                if not self._process.is_alive():
                    with self._lock:
                        self._error = self._error or "Camera capture worker stopped"
                        self._history.clear()
                        self._stream_snapshot = None
                    return
                continue
            except (EOFError, OSError, ValueError):
                if not self._receiver_stop.is_set():
                    with self._lock:
                        self._error = "Camera capture channel closed"
                        self._history.clear()
                        self._stream_snapshot = None
                return
            with self._lock:
                if stamp is None and error is None:
                    self._history.clear()
                    self._stream_snapshot = None
                    continue
                if isinstance(error, dict):
                    self._timing = error
                    error = None
                if error is not None:
                    self._error = error
                    self._history.clear()
                    self._stream_snapshot = None
                    return
                if jpeg is not None and (not self._history or stamp > self._history[-1][0]):
                    self._history.append((stamp, jpeg))
                if self._stream_requested and stream is not None and (
                    self._stream_snapshot is None
                    or stream.capture_monotonic_s > self._stream_snapshot.capture_monotonic_s
                ):
                    self._stream_snapshot = stream

    def read_frame_history(self) -> tuple:
        """Return cached 5556 JPEGs and renew demand for on-request encoders."""
        with self._lock:
            error, history = self._error, tuple(self._history)
            if self._legacy_until is not None and not self._closed:
                self._legacy_until.value = time.monotonic() + _LEGACY_IMAGE_IDLE_S
        if error:
            raise OSError(error)
        return history

    def timing_stats(self) -> dict:
        """Cumulative capture/encoding cost from the worker, without device I/O."""
        with self._lock:
            return dict(self._timing)

    def set_stream_enabled(self, enabled: bool, *, depth: bool = False) -> None:
        """Subscription demand only; never opens, reads or encodes a camera here."""
        if type(enabled) is not bool or type(depth) is not bool:
            raise ValueError("Camera stream demand must be a bool")
        if depth and not self.config.realsense_depth:
            raise ValueError("Depth capture is not configured")
        with self._lock:
            flags = (_PREVIEW if enabled else 0) | (_RGBD if depth else 0)
            self._stream_requested = 0 if self._closed else flags
            if self._stream_enabled is not None:
                self._stream_enabled.value = self._stream_requested
            if not self._stream_requested:
                self._stream_snapshot = None

    def read_stream_snapshot(self) -> JpegSnapshot | None:
        with self._lock:
            error, snapshot = self._error, self._stream_snapshot
            if snapshot is None and self._timing.get("stream_errors", 0):
                error = error or "Standard JPEG encoding unavailable"
        if error:
            raise OSError(error)
        return snapshot

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.set_stream_enabled(False)
        self._receiver_stop.set()
        if self._stop is not None:
            self._stop.set()
        if self._process is not None and self._process.pid is not None:
            self._process.join(timeout=0.3)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=0.3)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=0.3)
            if self._process.is_alive():
                raise RuntimeError("Camera process did not exit")
        if self._receiver is not None and self._receiver.ident is not None:
            self._receiver.join(timeout=0.2)
        if self._process is not None and self._process.pid is not None:
            self._process.close()
        if self._queue is not None:
            self._queue.cancel_join_thread()
            self._queue.close()
        with self._lock:
            self._history.clear()
            self._stream_snapshot = None

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Capture and image handling adapted from LeRobot OpenCVCamera and AlohaMini Host.
"""Camera capture and JPEG production outside the motor-control process/thread."""

from __future__ import annotations

import inspect
import logging
import math
import multiprocessing
import os
import platform
import struct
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
_CAPTURE_STALL_TIMEOUT_S = 4.0
_RESPAWN_COOLDOWN_S = 1.0
# Linux V4L2 camera-class control to prevent low-light exposure from dropping FPS.
_V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903
_VIDIOC_S_CTRL = 0xC008561C
_PREVIEW = 1
_RGBD = 2

_STATE_STARTING = 0
_STATE_READY = 1
_STATE_RECONNECTING = 2
_STATE_STALLED = 3
_STATE_ERROR = 4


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
    fixed_framerate: bool = True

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
        if type(self.fixed_framerate) is not bool:
            raise ValueError("fixed_framerate must be a bool")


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


def _disable_v4l2_dynamic_framerate(device: str | int | None) -> bool:
    """Best-effort disable V4L2 exposure_dynamic_framerate so dark scenes keep target FPS."""
    if platform.system() != "Linux":
        return False
    if type(device) is int and 0 <= device < 60:
        path = f"/dev/video{device}"
    elif isinstance(device, str) and device.startswith("/dev/"):
        path = device
    else:
        return False
    try:
        import fcntl
    except ImportError:
        return False
    try:
        fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    except OSError as exc:
        logging.debug("Skipping V4L2 dynamic-framerate lock for %s: %s", path, exc)
        return False
    try:
        control = bytearray(struct.pack("Ii", _V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0))
        fcntl.ioctl(fd, _VIDIOC_S_CTRL, control)
        return True
    except OSError as exc:
        logging.debug(
            "Camera %s did not accept V4L2 exposure_dynamic_framerate=0: %s", path, exc
        )
        return False
    finally:
        os.close(fd)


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
    if config.fixed_framerate:
        _disable_v4l2_dynamic_framerate(config.device)


class _V4L2Capture:
    """Reopen the configured path in the capture child after a transient USB loss."""

    _backoff = (0.1, 0.2, 0.4, 0.8, 1.6)
    _steady_retry_s = 2.0
    _log_interval_s = 30.0

    def __init__(self, config, output, stop, *, capture_state=None, heartbeat=None):
        self.config, self.output, self.stop = config, output, stop
        self._capture_state = capture_state
        self._heartbeat = heartbeat
        self.device = None
        self.has_frames = False
        self.recovered = False

    def release(self):
        if self.device is not None:
            self.device.release()
            self.device = None

    def _mark_state(self, state: int) -> None:
        if self._capture_state is not None:
            self._capture_state.value = state
        if self._heartbeat is not None:
            self._heartbeat.value = time.monotonic()

    def _report_recoverable(self, message: str) -> bool:
        try:
            self.output.put((None, None, {"recoverable_error": message}, None), timeout=0.05)
            return True
        except Full:
            return False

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
        reported_unavailable = False
        last_log_s = -math.inf
        self.recovered = False
        while not self.stop.is_set():
            if self._heartbeat is not None:
                self._heartbeat.value = time.monotonic()
            if self.device is None:
                try:
                    self.device = cv2.VideoCapture(self.config.device, cv2.CAP_V4L2)
                    opened = self.device.isOpened()
                except (cv2.error, OSError):
                    opened = False
                if opened:
                    # Profile mismatches are configuration errors, not disconnects.
                    _configure_v4l2(self.device, self.config, cv2)
                    if self._heartbeat is not None:
                        self._heartbeat.value = time.monotonic()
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
                            self.recovered = True
                        self.has_frames = True
                        self._mark_state(_STATE_READY)
                        return True, frame
                    self._invalidate()
                    if failures < 10:
                        failures += 1
                        self.stop.wait(0.01)
                        continue
                self.release()
                failures = 0
            self._mark_state(_STATE_RECONNECTING)
            if retries < len(self._backoff):
                delay = self._backoff[retries]
                retries += 1
                logging.warning(
                    "Camera %s unavailable, retry %d in %.1fs",
                    self.config.device,
                    retries,
                    delay,
                )
            else:
                delay = self._steady_retry_s
                retries += 1
                if not reported_unavailable:
                    message = (
                        f"Camera {self.config.device} unavailable after "
                        f"{len(self._backoff)} retries; retrying in background"
                    )
                    if self._report_recoverable(message):
                        reported_unavailable = True
                        logging.warning("%s", message)
                        last_log_s = time.monotonic()
                elif time.monotonic() - last_log_s >= self._log_interval_s:
                    logging.warning(
                        "Camera %s still unavailable (retry %d); retrying every %.1fs",
                        self.config.device,
                        retries,
                        delay,
                    )
                    last_log_s = time.monotonic()
            if self.stop.wait(delay):
                break
        return False, None


def _capture(
    config: CameraConfig,
    output,
    stop,
    stream_enabled,
    legacy_until=None,
    *,
    capture_state=None,
    heartbeat=None,
) -> None:
    """Child owns the capture backend; a stuck driver can be terminated on shutdown."""
    capture = None
    # Do not let an unread IPC queue keep the child alive during shutdown.
    output.cancel_join_thread()
    try:
        import cv2

        cv2.setNumThreads(1)
        if heartbeat is not None:
            heartbeat.value = time.monotonic()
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
            if config.fixed_framerate and platform.system() == "Linux":
                _disable_v4l2_dynamic_framerate(config.device)
        else:
            capture = _V4L2Capture(
                config,
                output,
                stop,
                capture_state=capture_state,
                heartbeat=heartbeat,
            )
        preview_stride = (
            math.ceil(config.fps / 15) if config.mjpeg or config.realsense_serial else 1
        )
        depth_stride = math.ceil(config.fps / config.rgbd_fps)
        failures = 0
        notify_recovery = False
        timing = {
            "frames": 0,
            "capture_ms": 0.0,
            "legacy_frames": 0,
            "encode_ms": 0.0,
            "stream_frames": 0,
            "stream_encode_ms": 0.0,
            "stream_errors": 0,
        }
        if heartbeat is not None:
            heartbeat.value = time.monotonic()
        while not stop.is_set():
            read_started = time.perf_counter()
            ok, captured = capture.read()
            capture_done = time.perf_counter()
            stamp = time.monotonic()
            if heartbeat is not None:
                heartbeat.value = stamp
            if getattr(capture, "recovered", False):
                notify_recovery = True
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
            if capture_state is not None:
                capture_state.value = _STATE_READY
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
            if (
                not notify_recovery
                and timing["frames"] > 1
                and jpeg is None
                and stream is None
                and timing["frames"] % config.fps
            ):
                continue  # Idle cameras still report capture timing once per second.
            try:
                output.put_nowait((stamp, jpeg, dict(timing), stream))
                notify_recovery = False
            except Full:
                pass  # Bounded delivery; never delay capture for a slow consumer.
    except Exception as exc:
        if capture_state is not None:
            capture_state.value = _STATE_ERROR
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
        self._lifecycle_lock = threading.Lock()
        self._error: str | None = None
        self._recoverable_error: str | None = None
        self._last_capture_s: float | None = None
        self._timing = {"frames": 0, "capture_ms": 0.0, "encode_ms": 0.0}
        self._context = None
        self._process = self._receiver = self._queue = self._stop = None
        self._stream_enabled = None
        self._legacy_until = None
        self._capture_state = None
        self._heartbeat = None
        self._stall_timeout_s = max(_CAPTURE_STALL_TIMEOUT_S, 4.0 / config.fps + 2.0)
        self._last_respawn_s = -math.inf
        self._stream_requested = False
        self._stream_snapshot = None
        self._receiver_stop = threading.Event()
        self._used = self._closed = False

    def _device_label(self) -> str | int | None:
        if self.config.device is not None:
            return self.config.device
        return self.config.realsense_serial

    def _spawn_worker_locked(self, *, initial_state: int = _STATE_STARTING) -> bool:
        """Spawn the capture child under _lifecycle_lock without blocking readers."""
        context = self._context
        queue = context.Queue(maxsize=8)
        stop = context.Event()
        now = time.monotonic()
        kwargs = {}
        try:
            params = inspect.signature(_capture).parameters
        except (TypeError, ValueError):
            params = {}
        supports_health = "capture_state" in params and "heartbeat" in params
        with self._lock:
            if self._closed:
                queue.cancel_join_thread()
                queue.close()
                return False
            # The capture child only reads these flags. No process-shared lock
            # may be acquired while holding the Host's camera-cache lock.
            stream_enabled = context.Value("b", self._stream_requested, lock=False)
            legacy_until = None
            if self.config.mjpeg or self.config.realsense_serial:
                previous_deadline = (
                    self._legacy_until.value if self._legacy_until is not None else 0.0
                )
                legacy_until = context.Value("d", previous_deadline, lock=False)
            capture_state = (
                context.Value("b", initial_state, lock=False) if supports_health else None
            )
            heartbeat = context.Value("d", now, lock=False) if supports_health else None
            self._queue = queue
            self._stop = stop
            self._stream_enabled = stream_enabled
            self._legacy_until = legacy_until
            self._capture_state = capture_state
            self._heartbeat = heartbeat
        args = (self.config, queue, stop, stream_enabled)
        if legacy_until is not None:
            args += (legacy_until,)
        if supports_health:
            kwargs = {"capture_state": capture_state, "heartbeat": heartbeat}
        process = context.Process(
            target=_capture,
            args=args,
            kwargs=kwargs,
            daemon=True,
        )
        self._process = process
        process.start()
        return True

    def _stop_worker_locked(self, *, clear_refs: bool = False) -> None:
        """Terminate and release the active capture child under _lifecycle_lock."""
        stop = self._stop
        process = self._process
        queue = self._queue
        if stop is not None:
            stop.set()
        try:
            if process is not None and process.pid is not None:
                process.join(timeout=0.3)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=0.3)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=0.3)
                if process.is_alive():
                    raise RuntimeError("Camera process did not exit")
                process.close()
            if clear_refs:
                self._stop = None
                self._process = None
        finally:
            if queue is not None:
                queue.cancel_join_thread()
                queue.close()
                if clear_refs:
                    self._queue = None

    def _respawn_stalled_worker(self, elapsed_s: float) -> bool:
        """Kill a hung capture worker and start a fresh child off the Host control thread."""
        device = self._device_label()
        message = (
            f"Camera {device} stalled (no frames for {elapsed_s:.1f}s); restarting worker"
        )
        logging.warning("%s", message)
        with self._lock:
            if self._closed:
                return False
            self._recoverable_error = message
            self._history.clear()
            self._stream_snapshot = None
            if self._capture_state is not None:
                self._capture_state.value = _STATE_STALLED
        wait_s = _RESPAWN_COOLDOWN_S - (time.monotonic() - self._last_respawn_s)
        if wait_s > 0 and self._receiver_stop.wait(wait_s):
            return False
        with self._lifecycle_lock:
            if self._closed or self._receiver_stop.is_set() or self._context is None:
                return False
            self._stop_worker_locked(clear_refs=True)
            if self._closed or self._receiver_stop.is_set():
                return False
            self._last_respawn_s = time.monotonic()
            return self._spawn_worker_locked(initial_state=_STATE_STALLED)

    def start(self) -> None:
        if self._used or self._closed:
            raise RuntimeError("Create a new camera for each Host session")
        self._used = True
        self._context = multiprocessing.get_context("spawn")
        try:
            with self._lifecycle_lock:
                self._spawn_worker_locked(initial_state=_STATE_STARTING)
            self._receiver = threading.Thread(
                target=self._receive, daemon=True, name="alohamini-camera-cache"
            )
            self._receiver.start()
        except BaseException:
            self.close()
            raise

    def _receive(self) -> None:
        while not self._receiver_stop.is_set():
            queue = self._queue
            if queue is None:
                return
            try:
                stamp, jpeg, error, stream = queue.get(timeout=0.1)
            except Empty:
                if self._receiver_stop.is_set():
                    return
                process = self._process
                if process is not None and not process.is_alive():
                    with self._lock:
                        self._error = self._error or "Camera capture worker stopped"
                        self._history.clear()
                        self._stream_snapshot = None
                        if self._capture_state is not None:
                            self._capture_state.value = _STATE_ERROR
                    return
                heartbeat = self._heartbeat
                if heartbeat is not None and self._context is not None:
                    elapsed = time.monotonic() - heartbeat.value
                    if elapsed >= self._stall_timeout_s:
                        try:
                            if not self._respawn_stalled_worker(elapsed):
                                return
                        except Exception as exc:
                            with self._lock:
                                self._error = f"Camera restart failed: {exc}"
                                self._history.clear()
                                self._stream_snapshot = None
                                if self._capture_state is not None:
                                    self._capture_state.value = _STATE_ERROR
                            return
                continue
            except (EOFError, OSError, ValueError):
                if not self._receiver_stop.is_set():
                    with self._lock:
                        self._error = "Camera capture channel closed"
                        self._history.clear()
                        self._stream_snapshot = None
                        if self._capture_state is not None:
                            self._capture_state.value = _STATE_ERROR
                return
            with self._lock:
                if stamp is None and error is None:
                    self._history.clear()
                    self._stream_snapshot = None
                    continue
                if isinstance(error, dict):
                    if "recoverable_error" in error:
                        self._recoverable_error = str(error["recoverable_error"])
                        self._history.clear()
                        self._stream_snapshot = None
                        continue
                    self._timing = error
                    error = None
                if error is not None:
                    self._error = error
                    self._history.clear()
                    self._stream_snapshot = None
                    if self._capture_state is not None:
                        self._capture_state.value = _STATE_ERROR
                    return
                if stamp is not None:
                    self._recoverable_error = None
                    self._last_capture_s = stamp
                if jpeg is not None and (not self._history or stamp > self._history[-1][0]):
                    self._history.append((stamp, jpeg))
                if self._stream_requested and stream is not None and (
                    self._stream_snapshot is None
                    or stream.capture_monotonic_s > self._stream_snapshot.capture_monotonic_s
                ):
                    self._stream_snapshot = stream

    def status(self, now: float | None = None) -> tuple[str, str | None]:
        """Return (state, detail) without device I/O."""
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._error:
                return "error", self._error
            raw_state = self._capture_state.value if self._capture_state is not None else None
            if raw_state == _STATE_STALLED:
                return (
                    "stalled",
                    self._recoverable_error or "Camera capture stalled; restarting worker",
                )
            if raw_state == _STATE_RECONNECTING:
                device = self._device_label()
                return "reconnecting", self._recoverable_error or f"Reconnecting {device}"
            if self._recoverable_error:
                return "reconnecting", self._recoverable_error
            if self._history and now - self._history[-1][0] <= 0.5:
                return "ready", None
            worker_alive = raw_state == _STATE_READY or (
                self._last_capture_s is not None and now - self._last_capture_s <= 1.5
            )
            if worker_alive:
                if self._legacy_until is not None and now < self._legacy_until.value:
                    return "waking", None
                return "ready", None
            return "starting", None

    def read_frame_history(self) -> tuple:
        """Return cached 5556 JPEGs and renew demand for on-request encoders."""
        with self._lock:
            error = self._error or self._recoverable_error
            history = tuple(self._history)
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
            error = self._error or self._recoverable_error
            snapshot = self._stream_snapshot
            if snapshot is None and self._timing.get("stream_errors", 0):
                error = error or "Standard JPEG encoding unavailable"
        if error:
            raise OSError(error)
        return snapshot

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stream_requested = 0
            if self._stream_enabled is not None:
                self._stream_enabled.value = 0
            self._history.clear()
            self._stream_snapshot = None
        self._receiver_stop.set()
        stop = self._stop
        if stop is not None:
            stop.set()
        if self._receiver is not None and self._receiver.ident is not None:
            self._receiver.join(timeout=1.5)
        with self._lifecycle_lock:
            self._stop_worker_locked()

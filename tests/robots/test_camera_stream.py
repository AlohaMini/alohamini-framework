import json
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from queue import Full, Queue
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
import zmq

from alohamini.hardware.camera import (
    _LEGACY_IMAGE_IDLE_S,
    _STATE_READY,
    _STATE_RECONNECTING,
    _STATE_STALLED,
    _V4L2_CID_EXPOSURE_AUTO_PRIORITY,
    _VIDIOC_S_CTRL,
    CameraConfig,
    JpegSnapshot,
    OpenCVCamera,
    _capture,
    _configure_v4l2,
    _disable_v4l2_dynamic_framerate,
)
from alohamini.runtime.camera_stream import CameraStreamPublisher, encode_camera_stream_message


def stall_once_then_recover_capture(
    _config,
    output,
    stop,
    _stream_enabled,
    _legacy_until=None,
    *,
    capture_state=None,
    heartbeat=None,
):
    """First spawned worker simulates an unresponsive V4L2 hang; second worker recovers."""
    output.cancel_join_thread()
    marker = Path(os.environ["ALOHAMINI_TEST_STALL_MARKER"])
    if not marker.exists():
        marker.write_text("stalled", encoding="utf-8")
        # Simulate a hung kernel ioctl(VIDIOC_DQBUF) that ignores stop until terminated.
        if heartbeat is not None:
            heartbeat.value = time.monotonic() - 15.0
        while True:
            time.sleep(0.05)
    stamp = time.monotonic()
    if heartbeat is not None:
        heartbeat.value = stamp
    if capture_state is not None:
        capture_state.value = _STATE_READY
    output.put_nowait(
        (stamp, b"recovered", {"frames": 1, "capture_ms": 1.0, "encode_ms": 0.5}, None)
    )
    while not stop.is_set():
        if heartbeat is not None:
            heartbeat.value = time.monotonic()
        stop.wait(0.02)


def synthetic_stream_capture(_config, output, stop, stream_enabled):
    """Spawn-test producer; no VideoCapture or physical device access."""
    output.cancel_join_thread()
    while not stop.is_set():
        stamp = time.monotonic()
        stream = JpegSnapshot(stamp, b"standard", 16, 8) if stream_enabled.value else None
        try:
            output.put_nowait((stamp, b"native", {"frames": 1}, stream))
        except Full:
            pass
        stop.wait(0.005)


def capture_frame(enabled=True, rotation=0, fail_stream=False):
    """One synthetic local-camera read; no device is opened."""
    stop, stream_enabled = threading.Event(), SimpleNamespace(value=enabled)
    output = Queue(maxsize=8)
    output.cancel_join_thread = lambda: None
    bgr = np.zeros((8, 16, 3), np.uint8)
    bgr[:, :, 2] = 255
    bgr[:, :, 1] = np.arange(8, dtype=np.uint8)[:, None] * 12
    bgr[:, :, 0] = np.arange(16, dtype=np.uint8)[None, :] * 6
    camera = Mock()
    camera.isOpened.return_value = camera.set.return_value = True
    camera.get.return_value = 30.0

    def read():
        stop.set()
        return True, bgr

    camera.read.side_effect = read
    encode = cv2.imencode
    calls = []

    def encoding(*args):
        calls.append(args)
        return (False, None) if fail_stream and len(calls) == 2 else encode(*args)

    with (
        patch("cv2.VideoCapture", return_value=camera),
        patch("cv2.imencode", side_effect=encoding),
    ):
        _capture(
            CameraConfig(0, width=16, height=8, rotation=rotation),
            output,
            stop,
            stream_enabled,
        )
    camera.release.assert_called_once()
    return output.get_nowait(), len(calls)


def capture_mjpeg_frames(legacy_frames=(), fourcc="MJPG"):
    stop, stream_enabled = threading.Event(), SimpleNamespace(value=True)
    legacy_until = SimpleNamespace(value=0.0)
    output = Queue(maxsize=8)
    output.cancel_join_thread = lambda: None
    bgr = np.zeros((8, 16, 3), np.uint8)
    bgr[:, :, 2] = 255
    ok, encoded = cv2.imencode(".jpg", bgr)
    assert ok
    raw = encoded.reshape(1, -1)
    camera = Mock()
    camera.isOpened.return_value = camera.set.return_value = True
    props = {
        cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*fourcc),
        cv2.CAP_PROP_FRAME_WIDTH: 16,
        cv2.CAP_PROP_FRAME_HEIGHT: 8,
        cv2.CAP_PROP_FPS: 30,
        cv2.CAP_PROP_CONVERT_RGB: 0,
    }
    camera.get.side_effect = props.__getitem__

    def read():
        count = camera.read.call_count
        legacy_until.value = time.monotonic() + 1 if count in legacy_frames else 0.0
        if count == 6:
            stop.set()
        return True, raw

    camera.read.side_effect = read
    with (
        patch("alohamini.hardware.camera.platform.system", return_value="Linux"),
        patch("cv2.VideoCapture", return_value=camera),
        patch("cv2.imdecode", wraps=cv2.imdecode) as decode,
        patch("cv2.imencode", wraps=cv2.imencode) as encode,
    ):
        _capture(
            CameraConfig("/dev/test-only", width=16, height=8, mjpeg=True),
            output, stop, stream_enabled, legacy_until,
        )
    packets = []
    while not output.empty():
        packets.append(output.get_nowait())
    return packets, encoded.tobytes(), decode.call_count, encode.call_count, camera


class CameraReconnectTests(unittest.TestCase):
    def setUp(self):
        self.config = CameraConfig("/dev/am_camera_wrist_left", width=16, height=8)
        self.stop = threading.Event()
        self.output = Queue(maxsize=8)
        self.output.cancel_join_thread = lambda: None
        self.image = np.zeros((8, 16, 3), dtype=np.uint8)

    def device(self, *, opened=True):
        device = Mock()
        device.isOpened.return_value = opened
        device.set.return_value = True
        device.get.return_value = 30
        return device

    def final_frame(self):
        self.stop.set()
        return True, self.image

    def run_capture(self, devices):
        with (
            patch("alohamini.hardware.camera.platform.system", return_value="Linux"),
            patch("cv2.VideoCapture", side_effect=devices) as create,
        ):
            _capture(self.config, self.output, self.stop, SimpleNamespace(value=True))
        self.assertEqual(
            create.call_args_list, [call(self.config.device, cv2.CAP_V4L2)] * len(devices)
        )
        for device in devices:
            device.release.assert_called_once()

    def test_reopens_same_device_after_startup_and_live_disconnect(self):
        missing, first, last = self.device(opened=False), self.device(), self.device()
        first.read.side_effect = [(True, self.image), OSError("USB disconnected")]
        last.read.side_effect = self.final_frame
        with patch.object(self.stop, "wait", return_value=False):
            self.run_capture([missing, first, last])
        self.assertEqual(first.set.call_args_list, last.set.call_args_list)
        self.assertTrue(last.set.call_args_list)
        old, lost, fresh = (self.output.get_nowait() for _ in range(3))
        self.assertGreater(fresh[0], old[0])
        self.assertEqual(fresh[2]["frames"], 2)

        camera = OpenCVCamera(self.config)
        self.addCleanup(camera.close)
        camera.set_stream_enabled(True)

        def receive(**kwargs):
            packet = packets.pop(0)
            if not packets:
                camera._receiver_stop.set()
            return packet

        camera._queue = Mock()
        camera._queue.get.side_effect = receive
        packets = [old, lost]
        camera._receive()
        self.assertEqual(camera.read_frame_history(), ())
        self.assertIsNone(camera.read_stream_snapshot())
        camera._receiver_stop.clear()
        packets = [fresh]
        camera._receive()
        self.assertEqual(camera.read_frame_history(), ((fresh[0], fresh[1]),))
        self.assertEqual(camera.read_stream_snapshot(), fresh[3])

    def test_failed_reads_reopen_and_shutdown_interrupts_backoff(self):
        first, last = self.device(), self.device()
        self.config = CameraConfig(self.config.device, width=16, height=8, mjpeg=True)
        props = {
            cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*"MJPG"),
            cv2.CAP_PROP_FRAME_WIDTH: 16,
            cv2.CAP_PROP_FRAME_HEIGHT: 8,
            cv2.CAP_PROP_FPS: 30,
            cv2.CAP_PROP_CONVERT_RGB: 0,
        }
        first.get.side_effect = last.get.side_effect = props.__getitem__
        _, self.image = cv2.imencode(".jpg", self.image)
        first.read.return_value = False, None
        last.read.side_effect = self.final_frame
        with patch.object(self.stop, "wait", return_value=False):
            self.run_capture([first, last])
        self.assertEqual(first.set.call_args_list, last.set.call_args_list)
        self.assertEqual(self.output.get_nowait()[3].jpeg, self.image.tobytes())
        self.stop.clear()

        def shutdown(delay):
            self.stop.set()
            return True

        with patch.object(self.stop, "wait", side_effect=shutdown):
            self.run_capture([self.device(opened=False)])

    def test_missing_device_reports_recoverable_error_then_recovers_on_replug(self):
        # 6 failed opens (5 fast backoff + 1 steady background retry), then USB replugged on 7th.
        replugged = self.device()
        replugged.read.side_effect = self.final_frame
        devices = [self.device(opened=False) for _ in range(6)] + [replugged]
        capture_state = SimpleNamespace(value=0)
        heartbeat = SimpleNamespace(value=0.0)
        with (
            patch.object(self.stop, "wait", return_value=False) as wait,
            patch("alohamini.hardware.camera.platform.system", return_value="Linux"),
            patch("cv2.VideoCapture", side_effect=devices),
        ):
            _capture(
                self.config,
                self.output,
                self.stop,
                SimpleNamespace(value=True),
                capture_state=capture_state,
                heartbeat=heartbeat,
            )
        self.assertEqual([c.args[0] for c in wait.call_args_list], [0.1, 0.2, 0.4, 0.8, 1.6, 2.0])
        self.assertEqual(capture_state.value, _STATE_READY)
        self.assertGreater(heartbeat.value, 0.0)
        recoverable, fresh = self.output.get_nowait(), self.output.get_nowait()
        self.assertIn("recoverable_error", recoverable[2])
        self.assertIn(self.config.device, recoverable[2]["recoverable_error"])

        camera = OpenCVCamera(self.config)
        self.addCleanup(camera.close)
        camera._capture_state = SimpleNamespace(value=_STATE_RECONNECTING)
        packets = [recoverable]

        def receive(**_kwargs):
            packet = packets.pop(0)
            if not packets:
                camera._receiver_stop.set()
            return packet

        camera._queue = Mock()
        camera._queue.get.side_effect = receive
        camera._receive()
        self.assertEqual(camera.status()[0], "reconnecting")
        with self.assertRaisesRegex(OSError, "retrying in background"):
            camera.read_frame_history()

        # Replugged frame clears the recoverable error without restarting Host.
        camera._capture_state.value = _STATE_READY
        camera._receiver_stop.clear()
        packets = [fresh]
        camera._receive()
        self.assertEqual(camera.status(now=fresh[0]), ("ready", None))
        self.assertEqual(camera.read_frame_history(), ((fresh[0], fresh[1]),))

    def test_stalled_capture_worker_is_killed_and_respawned_and_recovers(self):
        camera = OpenCVCamera(self.config)
        # Keep the real multi-second stall timeout so a spawned replacement worker on
        # macOS/Windows has ample time to import cv2/numpy/zmq, while worker #1 still
        # trips the watchdog immediately via its backdated (-15 s) heartbeat.
        camera._stall_timeout_s = 4.0
        camera._history.append((1.0, b"stale"))
        with tempfile.TemporaryDirectory() as tmpdir:
            marker = Path(tmpdir) / "stalled.flag"
            try:
                with (
                    patch.dict(os.environ, {"ALOHAMINI_TEST_STALL_MARKER": str(marker)}),
                    patch("alohamini.hardware.camera._RESPAWN_COOLDOWN_S", 0.15),
                    patch("alohamini.hardware.camera._capture", stall_once_then_recover_capture),
                ):
                    camera.start()
                    deadline = time.monotonic() + 12.0
                    saw_stalled = False
                    recovered = ()
                    while time.monotonic() < deadline:
                        state, _ = camera.status()
                        if state == "stalled":
                            saw_stalled = True
                            with camera._lock:
                                self.assertFalse(camera._history)
                        try:
                            recovered = camera.read_frame_history()
                        except OSError:
                            recovered = ()
                        if recovered and recovered[0][1] == b"recovered":
                            break
                        threading.Event().wait(0.02)
                    self.assertTrue(marker.exists())
                    self.assertTrue(saw_stalled)
                    self.assertEqual(len(recovered), 1)
                    self.assertEqual(recovered[0][1], b"recovered")
                    self.assertEqual(camera.status()[0], "ready")
            finally:
                camera.close()

    def test_idle_mjpeg_live_disconnect_clears_recoverable_error_immediately_on_replug(self):
        mjpeg_config = CameraConfig(self.config.device, width=16, height=8, mjpeg=True)
        props = {
            cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*"MJPG"),
            cv2.CAP_PROP_FRAME_WIDTH: 16,
            cv2.CAP_PROP_FRAME_HEIGHT: 8,
            cv2.CAP_PROP_FPS: 30,
            cv2.CAP_PROP_CONVERT_RGB: 0,
        }
        ok, encoded = cv2.imencode(".jpg", self.image)
        self.assertTrue(ok)
        raw_valid = encoded.reshape(1, -1)
        raw_corrupt = np.frombuffer(b"not-a-jpeg", dtype=np.uint8).reshape(1, -1)

        first = self.device()
        first.get.side_effect = props.__getitem__
        first.read.side_effect = [(True, raw_valid), OSError("USB disconnected")]

        def final_mjpeg():
            self.stop.set()
            return True, raw_valid

        replugged = self.device()
        replugged.get.side_effect = props.__getitem__
        # First frame after replug is corrupt (SOI/EOI rejected); second frame must still emit!
        replugged_reads = iter([lambda: (True, raw_corrupt), final_mjpeg])
        replugged.read.side_effect = lambda: next(replugged_reads)()

        devices = [first] + [self.device(opened=False) for _ in range(6)] + [replugged]
        legacy_until = SimpleNamespace(value=0.0)  # Idle: no 5556 consumer.
        capture_state = SimpleNamespace(value=0)
        with (
            patch.object(self.stop, "wait", return_value=False),
            patch("alohamini.hardware.camera.platform.system", return_value="Linux"),
            patch("cv2.VideoCapture", side_effect=devices),
        ):
            _capture(
                mjpeg_config,
                self.output,
                self.stop,
                SimpleNamespace(value=0),  # Preview also disabled.
                legacy_until,
                capture_state=capture_state,
            )
        packets = []
        while not self.output.empty():
            packets.append(self.output.get_nowait())
        # Emitted: initial frame #1, disconnect marker, recoverable_error, and replug frame #2.
        self.assertEqual(len(packets), 4)
        self.assertIn("recoverable_error", packets[2][2])
        self.assertIsNotNone(packets[3][0])
        self.assertIsNone(packets[3][1])  # Idle MJPEG: no 5556 JPEG encoded.
        self.assertEqual(packets[3][2]["frames"], 2)

        camera = OpenCVCamera(mjpeg_config)
        self.addCleanup(camera.close)
        camera._capture_state = capture_state
        camera._legacy_until = legacy_until
        queue_items = list(packets)

        def receive(**_kwargs):
            item = queue_items.pop(0)
            if not queue_items:
                camera._receiver_stop.set()
            return item

        camera._queue = Mock()
        camera._queue.get.side_effect = receive
        camera._receive()
        self.assertEqual(camera.read_frame_history(), ())
        self.assertEqual(camera.status()[0], "waking")

    def test_zero_device_index_and_unkillable_worker_cleanup(self):
        camera = OpenCVCamera(CameraConfig(0))
        self.addCleanup(camera.close)
        camera._capture_state = SimpleNamespace(value=_STATE_RECONNECTING)
        self.assertEqual(camera.status(now=10.0), ("reconnecting", "Reconnecting 0"))

        camera._capture_state = SimpleNamespace(value=_STATE_READY)
        camera._context = Mock()
        stuck_process = Mock(pid=12345)
        stuck_process.is_alive.return_value = True
        stuck_queue = Mock()
        camera._process = stuck_process
        camera._queue = stuck_queue
        camera._stop = Mock()
        with self.assertRaisesRegex(RuntimeError, "Camera process did not exit"):
            camera._stop_worker_locked(clear_refs=True)
        stuck_queue.cancel_join_thread.assert_called_once()
        stuck_queue.close.assert_called_once()
        self.assertIsNone(camera._queue)
        self.assertIs(camera._process, stuck_process)
        # Allow cleanup to finish cleanly.
        stuck_process.is_alive.return_value = False
        camera._process = None

        camera._closed = False
        camera._context = None
        camera._respawn_stalled_worker(4.2)
        self.assertIn("Camera 0 stalled", camera._recoverable_error)

    def test_v4l2_configuration_disables_dynamic_framerate_best_effort(self):
        import struct

        calls = []

        def fake_ioctl(fd, req, buf):
            calls.append((fd, req, struct.unpack("Ii", bytes(buf))))
            return 0

        with (
            patch("alohamini.hardware.camera.platform.system", return_value="Linux"),
            patch("alohamini.hardware.camera.os.open", return_value=42) as open_mock,
            patch("alohamini.hardware.camera.os.close") as close_mock,
            patch("fcntl.ioctl", side_effect=fake_ioctl),
        ):
            self.assertTrue(_disable_v4l2_dynamic_framerate("/dev/am_camera_wrist_left"))
            self.assertTrue(_disable_v4l2_dynamic_framerate(0))
        open_mock.assert_any_call("/dev/am_camera_wrist_left", os.O_RDWR | os.O_NONBLOCK)
        open_mock.assert_any_call("/dev/video0", os.O_RDWR | os.O_NONBLOCK)
        self.assertEqual(close_mock.call_count, 2)
        self.assertEqual(
            calls,
            [
                (42, _VIDIOC_S_CTRL, (_V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0)),
                (42, _VIDIOC_S_CTRL, (_V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0)),
            ],
        )

        # Unsupported V4L2 control (EINVAL) must not fail camera configuration.
        device = self.device()
        with (
            patch("alohamini.hardware.camera.platform.system", return_value="Linux"),
            patch("alohamini.hardware.camera.os.open", return_value=42),
            patch("alohamini.hardware.camera.os.close") as close_mock,
            patch("fcntl.ioctl", side_effect=OSError(22, "Invalid argument")),
        ):
            _configure_v4l2(device, self.config, cv2)
        close_mock.assert_called_once_with(42)

        # Opting out via fixed_framerate=False skips the ioctl completely.
        with patch("alohamini.hardware.camera._disable_v4l2_dynamic_framerate") as disable_mock:
            _configure_v4l2(
                device,
                CameraConfig(
                    "/dev/am_camera_wrist_left", width=16, height=8, fixed_framerate=False
                ),
                cv2,
            )
        disable_mock.assert_not_called()
        with self.assertRaises(ValueError):
            CameraConfig("/dev/am_camera_wrist_left", fixed_framerate=1)

    def test_camera_status_reports_starting_ready_waking_reconnecting_and_error(self):
        camera = OpenCVCamera(CameraConfig("/dev/am_camera_wrist_left", mjpeg=True))
        self.addCleanup(camera.close)
        self.assertEqual(camera.status(now=10.0), ("starting", None))

        camera._capture_state = SimpleNamespace(value=_STATE_READY)
        camera._legacy_until = SimpleNamespace(value=0.0)
        self.assertEqual(camera.status(now=10.0), ("ready", None))

        camera._legacy_until.value = 20.0
        self.assertEqual(camera.status(now=10.0), ("waking", None))

        camera._history.append((9.9, b"jpeg"))
        self.assertEqual(camera.status(now=10.0), ("ready", None))

        camera._capture_state.value = _STATE_RECONNECTING
        state, detail = camera.status(now=10.0)
        self.assertEqual(state, "reconnecting")
        self.assertIn("/dev/am_camera_wrist_left", detail)

        camera._capture_state.value = _STATE_STALLED
        state, detail = camera.status(now=10.0)
        self.assertEqual(state, "stalled")
        self.assertIn("stalled", detail)

        camera._error = "MJPG rejected"
        self.assertEqual(camera.status(now=10.0), ("error", "MJPG rejected"))

    def test_worker_exit_without_a_final_packet_clears_both_caches(self):
        camera = OpenCVCamera(self.config)
        camera._process = Mock(pid=None)
        camera._process.is_alive.return_value = False
        camera._queue = Queue()
        camera._history.append((1, b"old"))
        camera._stream_snapshot = JpegSnapshot(1, b"old", 16, 8)
        camera._receive()
        with self.assertRaisesRegex(OSError, "worker stopped"):
            camera.read_frame_history()
        self.assertFalse(camera._history)
        self.assertIsNone(camera._stream_snapshot)


class StreamCaptureTests(unittest.TestCase):
    def test_realsense_uses_one_bounded_sdk_call_and_preserves_jpeg_colors(self):
        stop = threading.Event()
        output = Queue(maxsize=8)
        output.cancel_join_thread = lambda: None
        bgr = np.zeros((8, 16, 3), np.uint8)
        bgr[:, :, 2] = 255
        frames = Mock()
        frames.get_color_frame.return_value.get_data.return_value = bgr
        pipeline = Mock()
        config = Mock()
        sdk = SimpleNamespace(
            pipeline=lambda: pipeline,
            config=lambda: config,
            stream=SimpleNamespace(color=1),
            format=SimpleNamespace(bgr8=2),
        )

        def capture_ready(_timeout):
            stop.set()
            return True, frames

        replies = iter((lambda _: (False, None), capture_ready))
        pipeline.try_wait_for_frames.side_effect = lambda timeout: next(replies)(timeout)
        with patch.dict("sys.modules", {"pyrealsense2": sdk}), patch("cv2.VideoCapture") as v4l2:
            _capture(
                CameraConfig(None, width=16, height=8, realsense_serial="123456"),
                output, stop, SimpleNamespace(value=True),
            )
        v4l2.assert_not_called()
        config.enable_device.assert_called_once_with("123456")
        config.enable_stream.assert_called_once_with(1, 16, 8, 2, 30)
        self.assertEqual(pipeline.try_wait_for_frames.call_args_list, [call(200), call(200)])
        pipeline.wait_for_frames.assert_not_called()
        pipeline.stop.assert_called_once()
        _, legacy, _, preview = output.get_nowait()
        self.assertGreater(cv2.imdecode(np.frombuffer(legacy, np.uint8), 1)[0, 0, 0], 240)
        self.assertGreater(cv2.imdecode(np.frombuffer(preview.jpeg, np.uint8), 1)[0, 0, 2], 240)

    def test_mjpeg_preview_forwards_every_other_capture_without_transcoding(self):
        packets, source, decodes, encodes, camera = capture_mjpeg_frames()
        self.assertEqual(camera.read.call_count, 6)
        camera.set.assert_any_call(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set.assert_any_call(cv2.CAP_PROP_CONVERT_RGB, 0)
        self.assertEqual([timing["frames"] for _, _, timing, _ in packets], [1, 3, 5])
        self.assertEqual((decodes, encodes), (0, 0))
        for stamp, legacy, _, preview in packets:
            self.assertIsNone(legacy)
            self.assertEqual(preview, JpegSnapshot(stamp, source, 16, 8))

    def test_mjpeg_legacy_demand_preserves_every_capture_and_the_old_color_contract(self):
        packets, source, decodes, encodes, _ = capture_mjpeg_frames({2, 3, 4})
        self.assertEqual((decodes, encodes), (3, 3))
        legacy = {timing["frames"]: jpeg for _, jpeg, timing, _ in packets if jpeg is not None}
        self.assertEqual(set(legacy), {2, 3, 4})
        for jpeg in legacy.values():
            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            self.assertGreater(decoded[0, 0, 0], 240)  # 5556 decodes directly to RGB arrays.
        self.assertEqual([stream.jpeg for _, _, _, stream in packets if stream], [source] * 3)

    def test_mjpeg_rejects_silent_fourcc_fallback(self):
        packets, _, decodes, encodes, camera = capture_mjpeg_frames(fourcc="YUYV")
        self.assertIn("did not negotiate the MJPG profile", packets[0][2])
        self.assertEqual((decodes, encodes), (0, 0))
        camera.read.assert_not_called()

    def test_preview_and_legacy_cache_are_independent_in_mjpeg_mode(self):
        camera = OpenCVCamera(CameraConfig("/dev/test-only", mjpeg=True))
        self.addCleanup(camera.close)
        camera._legacy_until = SimpleNamespace(value=0.0)
        camera.set_stream_enabled(True)
        preview = JpegSnapshot(1, b"standard", 16, 8)
        packets = [(1, None, {}, preview), (2, b"legacy", {}, None)]

        def get(**_kwargs):
            packet = packets.pop(0)
            if not packets:
                camera._receiver_stop.set()
            return packet

        camera._queue = Mock()
        camera._queue.get.side_effect = get
        camera._receive()
        self.assertEqual(camera._legacy_until.value, 0.0)
        self.assertEqual(camera.read_stream_snapshot(), preview)
        now = time.monotonic()
        self.assertEqual(camera.read_frame_history(), ((2, b"legacy"),))
        self.assertGreater(camera._legacy_until.value, now)

    def test_mjpeg_legacy_idle_window_covers_slow_synchronous_inference(self):
        from alohamini.trajectory.execution import ExecutionConfig

        self.assertGreaterEqual(_LEGACY_IMAGE_IDLE_S, ExecutionConfig.max_prediction_age_s)
        self.assertLessEqual(_LEGACY_IMAGE_IDLE_S, 30.0)

        now = [100.0]
        camera_wrapper = OpenCVCamera(CameraConfig("/dev/test-only", mjpeg=True))
        self.addCleanup(camera_wrapper.close)
        legacy_until = SimpleNamespace(value=0.0)
        camera_wrapper._legacy_until = legacy_until
        with patch("alohamini.hardware.camera.time.monotonic", side_effect=lambda: now[0]):
            camera_wrapper.read_frame_history()
        self.assertEqual(legacy_until.value, 100.0 + _LEGACY_IMAGE_IDLE_S)

        # Drive _capture() across 1.48s and 5.0s pauses (must stay awake) and past
        # _LEGACY_IMAGE_IDLE_S (must go back to sleep with zero extra transcodes).
        frame_times = [
            101.48,
            100.0 + ExecutionConfig.max_prediction_age_s,
            100.0 + _LEGACY_IMAGE_IDLE_S + 0.5,
        ]
        stop, stream_enabled = threading.Event(), SimpleNamespace(value=True)
        output = Queue(maxsize=8)
        output.cancel_join_thread = lambda: None
        bgr = np.zeros((8, 16, 3), np.uint8)
        bgr[:, :, 2] = 255
        ok, encoded = cv2.imencode(".jpg", bgr)
        self.assertTrue(ok)
        raw = encoded.reshape(1, -1)
        capture_dev = Mock()
        capture_dev.isOpened.return_value = capture_dev.set.return_value = True
        props = {
            cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*"MJPG"),
            cv2.CAP_PROP_FRAME_WIDTH: 16,
            cv2.CAP_PROP_FRAME_HEIGHT: 8,
            cv2.CAP_PROP_FPS: 30,
            cv2.CAP_PROP_CONVERT_RGB: 0,
        }
        capture_dev.get.side_effect = props.__getitem__

        def read():
            idx = capture_dev.read.call_count - 1
            now[0] = frame_times[idx]
            if idx == len(frame_times) - 1:
                stop.set()
            return True, raw

        capture_dev.read.side_effect = read
        with (
            patch("alohamini.hardware.camera.platform.system", return_value="Linux"),
            patch("alohamini.hardware.camera.time.monotonic", side_effect=lambda: now[0]),
            patch("cv2.VideoCapture", return_value=capture_dev),
            patch("cv2.imdecode", wraps=cv2.imdecode) as decode,
            patch("cv2.imencode", wraps=cv2.imencode) as encode,
        ):
            _capture(
                CameraConfig("/dev/test-only", width=16, height=8, mjpeg=True),
                output,
                stop,
                stream_enabled,
                legacy_until,
            )
        packets = []
        while not output.empty():
            packets.append(output.get_nowait())
        self.assertEqual([stamp for stamp, _, _, _ in packets], frame_times)
        self.assertIsNotNone(packets[0][1])  # Awake at +1.48s
        self.assertIsNotNone(packets[1][1])  # Awake at +5.0s (max_prediction_age_s)
        self.assertIsNone(packets[2][1])  # Asleep after _LEGACY_IMAGE_IDLE_S
        self.assertEqual((decode.call_count, encode.call_count), (2, 2))

    def test_spawned_capture_receives_subscription_demand_and_returns_paired_bytes(self):
        camera = OpenCVCamera(CameraConfig("/dev/test-only"))
        self.addCleanup(camera.close)
        camera.set_stream_enabled(True)  # A subscriber may precede camera startup.
        with patch("alohamini.hardware.camera._capture", synthetic_stream_capture):
            camera.start()
        deadline = time.monotonic() + 3
        snapshot = None
        while snapshot is None and time.monotonic() < deadline:
            snapshot = camera.read_stream_snapshot()
            threading.Event().wait(0.005)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.jpeg, b"standard")
        with camera._lock:
            self.assertIn((camera._stream_snapshot.capture_monotonic_s, b"native"), camera._history)
        camera.set_stream_enabled(False)
        self.assertFalse(camera._stream_enabled.value)
        self.assertIsNone(camera.read_stream_snapshot())

    def test_standard_stream_preserves_source_color_and_native_jpeg_bytes(self):
        native, native_encodes = capture_frame(False)
        for rotation in (0, 90, 180, 270):
            (stamp, jpeg, timing, stream), encodes = capture_frame(rotation=rotation)
            self.assertEqual(encodes, 2)
            self.assertEqual(stream.capture_monotonic_s, stamp)
            self.assertEqual(
                (stream.width, stream.height), (8, 16) if rotation in (90, 270) else (16, 8)
            )
            decoded_native = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            decoded_ros = cv2.imdecode(np.frombuffer(stream.jpeg, np.uint8), cv2.IMREAD_COLOR)
            self.assertGreater(decoded_native[0, 0, 0], 240)  # Deployed RGB convention.
            self.assertGreater(decoded_ros[0, 0, 2], 240)  # Standard JPEG -> BGR.
            self.assertEqual(timing["stream_frames"], 1)
            self.assertEqual(timing["stream_errors"], 0)
            self.assertGreaterEqual(timing["stream_encode_ms"], 0)
            if rotation == 0:
                self.assertEqual(jpeg, native[1])
        self.assertEqual(native_encodes, 1)
        self.assertIsNone(native[3])
        self.assertEqual(native[2]["stream_encode_ms"], 0)

    def test_stream_encoding_failure_does_not_discard_native_capture(self):
        (stamp, jpeg, timing, stream), _ = capture_frame(fail_stream=True)
        self.assertGreater(stamp, 0)
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        self.assertIsNone(stream)
        self.assertEqual(timing["frames"], 1)
        self.assertEqual(timing["stream_errors"], 1)

    def test_receiver_keeps_one_stream_frame_and_native_eight_frame_history(self):
        camera = OpenCVCamera(CameraConfig("/dev/test-only"))
        self.addCleanup(camera.close)
        camera.set_stream_enabled(True)
        packets = [
            (float(i), b"native", {"frames": i}, JpegSnapshot(float(i), b"standard", 16, 8))
            for i in range(1, 21)
        ]

        def get(**_kwargs):
            packet = packets.pop(0)
            if not packets:
                camera._receiver_stop.set()
            return packet

        camera._queue = Mock()
        camera._queue.get.side_effect = get
        camera._receive()
        self.assertEqual(len(camera.read_frame_history()), 8)
        self.assertEqual(camera.read_stream_snapshot().capture_monotonic_s, 20)
        camera.set_stream_enabled(False)
        self.assertIsNone(camera.read_stream_snapshot())
        self.assertEqual(len(camera.read_frame_history()), 8)

    def test_closed_or_failed_capture_cannot_keep_streaming_stale_frames(self):
        camera = OpenCVCamera(CameraConfig("/dev/test-only"))
        camera._stream_enabled = SimpleNamespace(value=False)
        camera.set_stream_enabled(True)
        self.assertTrue(camera._stream_enabled.value)
        camera._stream_snapshot = JpegSnapshot(1, b"jpeg", 16, 8)
        camera._queue = Mock()
        camera._queue.get.side_effect = EOFError
        camera._receive()
        with self.assertRaisesRegex(OSError, "channel closed"):
            camera.read_stream_snapshot()
        self.assertIsNone(camera._stream_snapshot)
        camera.close()
        camera.set_stream_enabled(True)
        self.assertFalse(camera._stream_enabled.value)


class CachedStream:
    def __init__(self):
        self.enabled = threading.Event()
        self.depth = threading.Event()
        self.snapshot = None
        self.reads = 0

    def set_stream_enabled(self, enabled, *, depth=False):
        self.enabled.set() if enabled else self.enabled.clear()
        self.depth.set() if depth else self.depth.clear()

    def read_stream_snapshot(self):
        self.reads += 1
        return self.snapshot

    def update(self, stamp=None):
        self.snapshot = JpegSnapshot(
            time.monotonic() if stamp is None else stamp, b"\xff\xd8jpeg", 16, 8
        )


class CameraStreamTests(unittest.TestCase):
    def setUp(self):
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            self.port = reservation.getsockname()[1]
        self.context = zmq.Context()
        self.addCleanup(self.context.term)
        self.front, self.wrist = CachedStream(), CachedStream()
        self.front.config = SimpleNamespace(realsense_depth=True)
        self.publisher = CameraStreamPublisher(
            {"forward": self.front, "wrist_right": self.wrist},
            port=self.port,
            host_session_id="test-session",
        )
        self.addCleanup(self.publisher.close)
        self.publisher.start()

    def subscriber(self, topic=b"camera/forward"):
        reader = self.context.socket(zmq.SUB)
        reader.linger = 0
        reader.setsockopt(zmq.SUBSCRIBE, topic)
        reader.connect(f"tcp://127.0.0.1:{self.port}")
        self.addCleanup(reader.close)
        return reader

    def wait_for(self, predicate):
        deadline = time.monotonic() + 1
        while not predicate() and time.monotonic() < deadline:
            threading.Event().wait(0.005)
        self.assertTrue(predicate(), "publisher did not reach expected state")

    def receive(self, reader):
        self.assertTrue(reader.poll(1000))
        parts = reader.recv_multipart()
        return parts, json.loads(parts[1])

    def test_no_subscriber_or_unknown_topic_does_no_camera_work(self):
        self.subscriber(b"camera/not_configured")
        threading.Event().wait(0.03)
        self.assertFalse(self.front.enabled.is_set())
        self.assertFalse(self.wrist.enabled.is_set())
        self.assertEqual(self.front.reads, 0)
        self.assertEqual(self.wrist.reads, 0)

    def test_only_requested_camera_publishes_once_per_capture(self):
        reader = self.subscriber()
        self.wait_for(self.front.enabled.is_set)
        self.front.update()
        parts, meta = self.receive(reader)
        self.assertEqual(parts[0], b"camera/forward")
        self.assertEqual(parts[2], self.front.snapshot.jpeg)
        self.assertEqual(meta["sequence"], 1)
        self.assertEqual(meta["host_session_id"], "test-session")
        self.assertEqual(meta["capture_monotonic_s"], self.front.snapshot.capture_monotonic_s)
        self.assertGreater(meta["capture_unix_ns"], 0)
        self.assertFalse(reader.poll(30))
        self.assertFalse(self.wrist.enabled.is_set())
        self.front.update()
        self.assertEqual(self.receive(reader)[1]["sequence"], 2)
        reader.setsockopt(zmq.UNSUBSCRIBE, b"camera/forward")
        self.wait_for(lambda: not self.front.enabled.is_set())

    def test_preview_and_depth_subscriptions_are_independent(self):
        preview = self.subscriber(b"camera/")
        self.wait_for(self.front.enabled.is_set)
        self.assertFalse(self.front.depth.is_set())
        depth = self.subscriber(b"rgbd/")
        self.wait_for(self.front.depth.is_set)
        self.assertFalse(self.wrist.depth.is_set())
        preview.close()
        self.wait_for(lambda: not self.front.enabled.is_set())
        self.assertTrue(self.front.depth.is_set())
        depth.close()
        self.wait_for(lambda: not self.front.depth.is_set())

    def test_two_subscribers_keep_encoding_until_the_last_disconnects(self):
        first = self.subscriber()
        second = self.subscriber()
        self.wait_for(self.front.enabled.is_set)
        self.front.update()
        self.receive(first)
        self.receive(second)
        first.close()
        threading.Event().wait(0.03)
        self.assertTrue(self.front.enabled.is_set())
        self.front.update()
        self.receive(second)
        second.close()
        self.wait_for(lambda: not self.front.enabled.is_set())

    def test_wildcard_and_specific_subscriptions_have_independent_demand(self):
        reader = self.subscriber(b"camera/")
        self.wait_for(self.wrist.enabled.is_set)
        self.assertTrue(self.front.enabled.is_set())
        reader.setsockopt(zmq.SUBSCRIBE, b"camera/forward")
        reader.setsockopt(zmq.UNSUBSCRIBE, b"camera/")
        self.wait_for(lambda: not self.wrist.enabled.is_set())
        self.assertTrue(self.front.enabled.is_set())

    def test_stale_frames_are_not_published_and_new_frames_recover(self):
        reader = self.subscriber()
        self.wait_for(self.front.enabled.is_set)
        with self.assertLogs(level="INFO") as logs:
            self.front.update(time.monotonic() - 2)
            self.wait_for(lambda: self.publisher.stats()["errors"] > 0)
            self.assertFalse(reader.poll(20))
            self.front.update()
            self.receive(reader)
            self.wait_for(lambda: any("recovered" in line for line in logs.output))
        self.assertTrue(any("WARNING" in line and "unavailable" in line for line in logs.output))
        self.assertTrue(any("INFO" in line and "recovered" in line for line in logs.output))

    def test_error_backoff_suppresses_repeated_warnings_until_interval_elapses(self):
        from alohamini.runtime.camera_stream import _WarningBackoff

        backoff = _WarningBackoff(initial_s=1.0, max_s=30.0)
        self.assertEqual(backoff.record("forward", 10.0), (True, 0))
        # Suppressed while within 1.0 s window.
        self.assertEqual(backoff.record("forward", 10.5), (False, 0))
        self.assertEqual(backoff.record("forward", 10.9), (False, 0))
        # Fires at >= 11.0 s with 2 suppressed errors; next interval doubles to 2.0 s.
        self.assertEqual(backoff.record("forward", 11.0), (True, 2))
        self.assertEqual(backoff.record("forward", 12.5), (False, 0))
        self.assertEqual(backoff.record("forward", 13.0), (True, 1))
        self.assertEqual(backoff.clear("forward"), 6)
        self.assertEqual(backoff.clear("forward"), 0)

    def test_slow_subscriber_cannot_block_shutdown(self):
        reader = self.subscriber()
        self.wait_for(self.front.enabled.is_set)
        for _ in range(20):
            self.front.update()
            threading.Event().wait(0.002)
        self.publisher.close()
        self.assertFalse(self.front.enabled.is_set())
        self.assertFalse(self.publisher._thread.is_alive())
        reader.close()
        with self.assertRaises(RuntimeError):
            self.publisher.start()

    def test_busy_port_is_reported_and_thread_resources_are_closed(self):
        other = CameraStreamPublisher({}, port=self.port)
        with self.assertRaisesRegex(RuntimeError, "failed to start"):
            other.start()
        other.close()
        self.assertFalse(other._thread.is_alive())

    def test_stop_deadline_retains_thread_until_it_can_be_joined(self):
        entered, release = threading.Event(), threading.Event()

        def stalled():
            entered.set()
            release.wait(2)
            return None

        self.front.read_stream_snapshot = stalled
        self.subscriber()
        self.assertTrue(entered.wait(1))
        try:
            with self.assertRaisesRegex(RuntimeError, "deadline"):
                self.publisher.close(timeout_s=0.001)
            self.assertTrue(self.publisher._thread.is_alive())
        finally:
            release.set()
            self.publisher.close()
        self.assertFalse(self.front.enabled.is_set())


class CameraMessageTests(unittest.TestCase):
    def test_metadata_has_original_clock_conversion_without_reencoding(self):
        snapshot = JpegSnapshot(10.25, b"\xff\xd8jpeg", 16, 8)
        parts = encode_camera_stream_message(
            "forward",
            snapshot,
            3,
            host_session_id="session",
            host_monotonic_s=10.5,
            host_unix_ns=1_000_000_000,
        )
        meta = json.loads(parts[1])
        self.assertEqual(meta["capture_unix_ns"], 750_000_000)
        self.assertEqual(
            meta["host_clock_reference"], {"monotonic_s": 10.5, "unix_ns": 1_000_000_000}
        )
        self.assertIs(parts[2], snapshot.jpeg)

    def test_invalid_metadata_is_rejected(self):
        for snapshot in (
            JpegSnapshot(float("nan"), b"\xff\xd8jpeg", 16, 8),
            JpegSnapshot(2, b"\xff\xd8jpeg", 16, 8),
            JpegSnapshot(0.5, b"bad", 16, 8),
            JpegSnapshot(0.5, b"\xff\xd8jpeg", 0, 8),
        ):
            with self.assertRaises(ValueError):
                encode_camera_stream_message(
                    "forward", snapshot, 1, host_session_id="session", host_monotonic_s=1
                )

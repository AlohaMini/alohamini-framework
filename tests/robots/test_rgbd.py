"""End-to-end depth, frame conventions and publication gates, without devices or weights."""

import dataclasses
import json
import time
import zlib
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import yaml

from alohamini.apps.detect_3d import _run
from alohamini.cli import main
from alohamini.hardware.camera import CameraConfig, JpegSnapshot, OpenCVCamera, _capture
from alohamini.hardware.realsense import RealSenseCapture
from alohamini.perception.detection import Detection, targets
from alohamini.perception.geometry import align_depth, camera_transform, default_camera_transform
from alohamini.perception.rectification import rectification_maps
from alohamini.perception.rgbd import Calibration, DepthFrame, Intrinsics, LiftSample
from alohamini.perception.rgbd_stream import decode_rgbd_bgr
from alohamini.perception.target import target_position
from alohamini.protocol import parse_camera_message, parse_rgbd_message
from alohamini.runtime.camera_stream import encode_camera_stream_message

NAME = "forward_d435i"
LENS = Intrinsics(8, 6, 8.0, 8.0, 4.0, 3.0, "none", (0.0,) * 5)
ROTATION = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
CAL = Calibration("123", 0.001, LENS, LENS, ROTATION, (0.0, 0.0, 0.0))


def snapshot(calibration=CAL):
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    image[:, :, 2] = 255
    depth = np.zeros((6, 8), dtype="<u2")
    depth[3, 4] = 1000
    frame = DepthFrame(
        calibration,
        depth.tobytes(),
        "global_time",
        10.0,
        12.0,
        (("gyro", 9.0, 1.0, 2.0, 3.0), ("accel", 10.0, 4.0, 5.0, 6.0)),
    )
    return JpegSnapshot(time.monotonic(), cv2.imencode(".jpg", image)[1].tobytes(), 8, 6, frame)


def encode(snap, **kwargs):
    return encode_camera_stream_message(NAME, snap, 1, host_session_id="session", **kwargs)


def test_raw_depth_uses_a_separate_topic_and_bounds_decompression():
    snap = snapshot()
    preview = encode(snap)
    assert len(preview) == 3 and "depth" not in json.loads(preview[1])
    assert parse_camera_message(preview).jpeg == snap.jpeg
    parts = encode(snap, rgbd=True)
    assert parts[0] == b"rgbd/forward_d435i"
    color, depth = parse_rgbd_message(parts)
    assert color.jpeg == snap.jpeg and depth == snap.depth
    with pytest.raises(ValueError, match="dimensions"):
        decode_rgbd_bgr(dataclasses.replace(color, width=color.width + 1))
    with pytest.raises(ValueError):
        parse_camera_message(parts)
    for corrupted in (parts[3][:-1], parts[3] + b"extra", zlib.compress(bytes(10000))):
        with pytest.raises(ValueError):
            parse_rgbd_message([*parts[:3], corrupted])
    with pytest.raises(ValueError):
        dataclasses.replace(depth, depth_ms=30.0)


@pytest.mark.parametrize("rate", [5, 10])
def test_rgbd_demand_keeps_preview_independent_and_avoids_idle_legacy_encoding(rate):
    config = CameraConfig(
        None, width=8, height=6, realsense_serial="123", realsense_depth=True, rgbd_fps=rate
    )
    camera = OpenCVCamera(config)
    flags = SimpleNamespace(value=0)
    camera._stream_enabled = flags
    camera.set_stream_enabled(True, depth=True)
    capture, output, stop = Mock(), Mock(), Mock()
    capture.read.return_value = True, np.zeros((6, 8, 3), np.uint8)
    capture.raw_depth.return_value = snapshot().depth
    stop.is_set.side_effect = [False] * 30 + [True]
    with patch("alohamini.hardware.camera.RealSenseCapture", return_value=capture):
        _capture(config, output, stop, flags, SimpleNamespace(value=0.0))
    packets = [call.args[0] for call in output.put_nowait.call_args_list]
    assert all(jpeg is None for _, jpeg, _, _ in packets)
    assert sum(bool(s and s.preview) for *_, s in packets) == 15
    assert sum(bool(s and s.depth) for *_, s in packets) == rate
    assert capture.raw_depth.call_count == rate
    capture.release.assert_called_once()


def test_pc_projection_converts_units_and_keeps_nearest_depth_at_overlaps():
    snap = snapshot()
    assert np.array_equal(
        align_depth(snap.depth), np.frombuffer(snap.depth.data, "<u2").reshape(6, 8) / 1000
    )
    # Positive depth-to-color X translation moves a point at 1 m one pixel right.
    shifted = dataclasses.replace(CAL, translation_m=(0.125, 0.0, 0.0))
    depth = snapshot(shifted).depth
    z = align_depth(depth)
    assert z[3, 5] == 1 and z[3, 4] == 0
    raw = np.frombuffer(depth.data, "<u2").copy().reshape(6, 8)
    raw[3, 5] = 3000
    z = align_depth(dataclasses.replace(depth, data=raw.tobytes()))
    assert z[3, 5] == 1
    invalid = dataclasses.replace(CAL, rotation=(0.0,) * 9)
    with pytest.raises(ValueError, match="rigid"):
        align_depth(dataclasses.replace(depth, calibration=invalid))


def test_rectification_maps_follow_input_and_output_calibration():
    camera = np.array([[8, 0, 4], [0, 8, 3], [0, 0, 1]], float)
    distortion = np.array([0.1, 0, 0, 0, 0])
    original = rectification_maps(camera, distortion, (8, 6))
    assert rectification_maps(camera.copy(), distortion.copy(), (8, 6)) is original
    assert not original[0].flags.writeable
    output = camera.copy()
    output[0, 2] += 1
    shifted = rectification_maps(camera, distortion, (8, 6), output_matrix=output)
    np.testing.assert_allclose(shifted[0][:, 1:], original[0][:, :-1])
    camera[0, 0] *= 2
    assert not np.array_equal(rectification_maps(camera, distortion, (8, 6))[0], original[0])


def test_calibrated_target_has_explicit_frame_and_rejects_stale_or_unverified_data(
    tmp_path, monkeypatch
):
    doc = {
        "camera_name": NAME,
        "realsense_serial": "123",
        "status": "candidate_hand_eye",
        "parent_frame": "right_Base",
        "optical_frame": f"{NAME}_camera_optical",
        "calibration_type": "eye_to_hand",
        "T_parent_from_camera_optical": {
            "matrix": [[0, 0, 1, 0.2], [-1, 0, 0, 0], [0, -1, 0, 0.1], [0, 0, 0, 1]],
        },
    }
    path = tmp_path / "extrinsic.yaml"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="non-accepted"):
        camera_transform(path, camera=NAME, target="right_Base")
    doc["status"] = "accepted_hand_eye"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="Expected calibration"):
        camera_transform(path, camera=NAME, target="left_Base")
    transform, serial = camera_transform(path, camera=NAME, target="right_Base")
    frame, depth = parse_rgbd_message(encode(snapshot(), rgbd=True))
    detections = [Detection((0.0, 0.0, 2.0, 2.0), 0.8, 1), Detection((3.0, 2.0, 5.0, 4.0), 0.95, 1)]
    (value,) = targets(frame, depth, detections, transform=transform, target="right_Base")
    assert value["cam_xyz"] == [0.0, 0.0, 1.0]
    args = dict(frame="right_Base", camera=NAME, serial=serial, class_id=1, now=value["timestamp"])
    assert target_position(value, **args) == pytest.approx((1.2, 0.0, 0.1))
    for mismatch in (
        {"serial": "456"},
        {"camera": "other"},
        {"frame": "left_Base"},
        {"now": args["now"] + 1},
    ):
        with pytest.raises(ValueError):
            target_position(value, **{**args, **mismatch})

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    path = tmp_path / "calibration" / "cameras" / "extrinsics" / NAME / "123.yaml"
    assert default_camera_transform(NAME, serial, required=False) is None
    with pytest.raises(ValueError, match="Missing accepted"):
        default_camera_transform(NAME, serial, required=True)
    path.parent.mkdir(parents=True)
    doc.update(mount_link="front_camera")
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="fixed front"):
        camera_transform(path, camera=NAME, target="right_Base")
    doc.update(parent_frame="base_link", realsense_serial="456")
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="serial"):
        default_camera_transform(NAME, serial, required=True)
    doc.update(realsense_serial=serial)
    path.write_text(yaml.safe_dump(doc))
    assert np.array_equal(default_camera_transform(NAME, serial, required=True), transform)


def test_fixed_camera_publication_needs_capture_time_lift_feedback():
    serial = "123"
    snap = snapshot()
    sample = LiftSample("alohamini2pro", 0.21, 0.0, 0.6, 0.013)
    paired = dataclasses.replace(snap, depth=dataclasses.replace(snap.depth, lift=sample))
    first = encode(snap, rgbd=True)
    second = encode_camera_stream_message(NAME, paired, 2, host_session_id="session", rgbd=True)
    sub, model, pub = Mock(), Mock(), Mock()
    sub.poll.side_effect = [True, False, True, False, False]
    sub.recv_multipart.side_effect = [first, second]
    model.detect.return_value = [Detection((3.0, 2.0, 5.0, 4.0), 0.95, 1)]
    with (
        patch(
            "alohamini.apps.detect_3d.default_camera_transform", return_value=np.eye(4)
        ) as lookup,
        pytest.raises(TimeoutError),
    ):
        _run(SimpleNamespace(target_frame=None), model, sub, pub, None, None)
    lookup.assert_called_once_with(NAME, serial, required=True)
    pub.send_string.assert_called_once()
    message = json.loads(pub.send_string.call_args.args[0])
    assert message["lift"] == dataclasses.asdict(sample) and message["frame_id"] == "base_link"
    assert message["sequence"] == 2
    one_tick = LiftSample("alohamini2pro", -0.131 / 4096, 0.0, 0.6, 0.013)
    assert one_tick.height_m == pytest.approx(-0.131 / 4096)
    with pytest.raises(ValueError, match="physical range"):
        LiftSample("alohamini2pro", -0.01, 0.0, 0.6, 0.013)
    with pytest.raises(ValueError, match="synchronized"):
        dataclasses.replace(sample, age_s=0.1)


def test_detection_rechecks_age_after_inference_and_refuses_camera_change():
    sub, model, pub = Mock(), Mock(), Mock()
    sub.poll.side_effect = [True, False, False]
    parts = encode(snapshot(), rgbd=True)
    sub.recv_multipart.return_value = parts
    capture = json.loads(parts[1])["capture_unix_ns"]
    model.detect.return_value = [Detection((3.0, 2.0, 5.0, 4.0), 0.95, 1)]
    with (
        patch("time.time_ns", side_effect=[capture, capture + 600_000_000]),
        pytest.raises(TimeoutError),
    ):
        _run(SimpleNamespace(target_frame="right_Base"), model, sub, pub, np.eye(4), "123")
    pub.send_string.assert_not_called()
    sub.poll.side_effect = [True, False]
    with pytest.raises(ValueError, match="serial"):
        _run(SimpleNamespace(target_frame="right_Base"), model, sub, pub, np.eye(4), "456")
    model.detect.assert_called_once()


def test_detect_3d_subscribes_to_requested_port_and_rejects_repeated_frames(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    with patch("zmq.Context") as context, patch("alohamini.apps.detect_3d.YoloDetector") as model:
        socket = context.return_value.__enter__.return_value.socket.return_value
        sub = socket.__enter__.return_value
        sub.poll.side_effect = [True, False, True, False]
        sub.recv_multipart.side_effect = lambda: encode(snapshot(), rgbd=True)
        model.return_value.detect.return_value = []
        assert main(["detect-3d", "--host", "fake", "--port", "7001", "--weights", "model.pt"]) == 1
        sub.connect.assert_called_once_with("tcp://fake:7001")
        sub.subscribe.assert_called_once_with(b"rgbd/forward_d435i")
        model.return_value.detect.assert_called_once()
        assert model.return_value.detect.call_args.args[0][0, 0, 2] > 240  # YOLO receives BGR.
        assert "sequence" in capsys.readouterr().err


def test_host_transmits_unaligned_frames_only_when_paired_and_stops_on_profile_failure():
    sdk = Mock()
    pipeline = sdk.pipeline.return_value
    profile = pipeline.start.return_value
    stream = profile.get_stream.return_value
    stream.as_video_stream_profile.return_value.get_intrinsics.return_value = LENS
    stream.get_extrinsics_to.return_value = SimpleNamespace(
        rotation=[0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0], translation=[0.0, 0.0, 0.0]
    )
    profile.get_device.return_value.first_depth_sensor.return_value.get_depth_scale.return_value = (
        0.001
    )
    pair = Mock()
    pipeline.try_wait_for_frames.return_value = True, pair
    color, depth = pair.get_color_frame.return_value, pair.get_depth_frame.return_value
    color.get_data.return_value = np.zeros((6, 8, 3), np.uint8)
    depth.get_data.return_value = np.arange(48, dtype=np.uint16).reshape(6, 8)
    color.get_frame_timestamp_domain.return_value = (
        depth.get_frame_timestamp_domain.return_value
    ) = "global_time"
    color.get_timestamp.return_value = 100.0
    depth.get_timestamp.side_effect = [0.0, 99.0]
    config = CameraConfig(None, width=8, height=6, realsense_serial="123", realsense_depth=True)
    with patch.dict("sys.modules", {"pyrealsense2": sdk}):
        camera = RealSenseCapture(config)
        try:
            camera.read()
            assert camera.raw_depth() is None
            camera.read()
            actual = camera.raw_depth()
            assert actual.data == depth.get_data.return_value.tobytes()
            assert actual.calibration.rotation[1] == -1.0
            sdk.align.assert_not_called()
        finally:
            camera.release()
        profile.get_stream.side_effect = RuntimeError("missing profile")
        with pytest.raises(RuntimeError, match="missing profile"):
            RealSenseCapture(config)
        assert pipeline.stop.call_count == 2


def test_resolve_extrinsic_path_and_flat_fallback_enforce_serial_and_status(tmp_path, monkeypatch):
    from alohamini.calibration.camera_extrinsics import resolve_extrinsic_path

    cameras_dir = tmp_path / "calibration" / "cameras"
    ext_dir = cameras_dir / "extrinsics"
    assert resolve_extrinsic_path(cameras_dir, NAME, serial="123") is None
    assert resolve_extrinsic_path(cameras_dir, NAME) is None
    for bad_cam, bad_serial in (("../bad", None), ("", None), (NAME, ""), (NAME, "../123")):
        with pytest.raises(ValueError):
            resolve_extrinsic_path(cameras_dir, bad_cam, serial=bad_serial)

    doc = {
        "camera_name": NAME,
        "realsense_serial": "123",
        "status": "accepted_hand_eye",
        "parent_frame": "base_link",
        "mount_link": "front_camera",
        "optical_frame": f"{NAME}_camera_optical",
        "calibration_type": "eye_to_hand",
        "T_parent_from_camera_optical": {
            "matrix": [[0, 0, 1, 0.2], [-1, 0, 0, 0], [0, -1, 0, 0.1], [0, 0, 0, 1]],
        },
    }
    flat = ext_dir / f"{NAME}.yaml"
    flat.parent.mkdir(parents=True)
    flat.write_text(yaml.safe_dump(doc))
    assert resolve_extrinsic_path(cameras_dir, NAME) == flat
    assert resolve_extrinsic_path(cameras_dir, NAME, serial="123") == flat

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    expected = np.asarray(doc["T_parent_from_camera_optical"]["matrix"], dtype=float)
    np.testing.assert_allclose(default_camera_transform(NAME, "123", required=True), expected)
    with pytest.raises(ValueError, match="serial"):
        default_camera_transform(NAME, "456", required=True)
    flat.write_text(yaml.safe_dump({**doc, "status": "candidate_hand_eye"}))
    with pytest.raises(ValueError, match="non-accepted"):
        default_camera_transform(NAME, "123", required=True)

    # Serial-specific file takes precedence over flat fallback when both exist.
    serial_path = ext_dir / NAME / "123.yaml"
    serial_path.parent.mkdir(parents=True)
    serial_doc = {
        **doc,
        "T_parent_from_camera_optical": {
            "matrix": [[0, 0, 1, 0.3], [-1, 0, 0, 0], [0, -1, 0, 0.15], [0, 0, 0, 1]],
        },
    }
    serial_path.write_text(yaml.safe_dump(serial_doc))
    assert resolve_extrinsic_path(cameras_dir, NAME, serial="123") == serial_path
    assert resolve_extrinsic_path(cameras_dir, NAME) == flat
    np.testing.assert_allclose(
        default_camera_transform(NAME, "123", required=True),
        serial_doc["T_parent_from_camera_optical"]["matrix"],
    )

    # Non-string serial must raise ValueError, not AttributeError.
    for bad_serial in (None, 123, ["123"]):
        with pytest.raises(ValueError, match="Invalid camera name or serial"):
            default_camera_transform(NAME, bad_serial, required=True)

    # Coupled joint_hand_eye extrinsics must be refused for standalone use even if status is edited.
    from alohamini.calibration.camera_extrinsics import (
        load_extrinsic,
        validate_extrinsic_document,
    )

    coupled_doc = {
        **serial_doc,
        "status": "accepted_joint_hand_eye",
        "requires_coupled_joint_offsets": True,
        "T_mount_link_from_camera_optical": {
            "xyz_m": [0.3, 0.0, 0.15],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
    }
    serial_path.write_text(yaml.safe_dump(coupled_doc))
    for fn in (
        lambda: load_extrinsic(serial_path),
        lambda: validate_extrinsic_document(coupled_doc),
        lambda: camera_transform(serial_path, camera=NAME, target="base_link"),
        lambda: default_camera_transform(NAME, "123", required=True),
    ):
        with pytest.raises(ValueError, match="coupled joint_hand_eye"):
            fn()
    assert load_extrinsic(serial_path, allow_candidate=True)[1] == f"{NAME}_camera_optical"
    assert validate_extrinsic_document(coupled_doc, allow_candidate=True)[1] == (
        f"{NAME}_camera_optical"
    )

    # Symlink escaping calibration_dir/extrinsics must be rejected.
    outside = tmp_path / "outside.yaml"
    outside.write_text(yaml.safe_dump(serial_doc))
    escaped = ext_dir / NAME / "777.yaml"
    escaped.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        resolve_extrinsic_path(cameras_dir, NAME, serial="777")
    with pytest.raises(ValueError, match="escapes"):
        default_camera_transform(NAME, "777", required=True)


def test_equidistant_rectification_maps_and_camera_backend(tmp_path):
    from alohamini.agents.backends._cameras import Camera, _rectified
    from alohamini.protocol import HostSnapshot

    camera = np.array([[280.0, 0.0, 32.0], [0.0, 280.0, 24.0], [0.0, 0.0, 1.0]], float)
    fisheye_d = np.array([-0.08, 0.02, -0.005, 0.001], float)
    maps = rectification_maps(camera, fisheye_d, (64, 48), distortion_model="equidistant")
    assert rectification_maps(
        camera.copy(), fisheye_d.copy(), (64, 48), distortion_model="equidistant"
    ) is maps
    assert not maps[0].flags.writeable and maps[0].shape == (48, 64)
    pinhole = rectification_maps(camera, fisheye_d, (64, 48), distortion_model="plumb_bob")
    assert not np.allclose(maps[0], pinhole[0])

    # Verify remap coordinate (u_d, v_d) matches cv2.fisheye.projectPoints for rectified pixels.
    u_r, v_r = 45, 33
    ray = np.array([[[(u_r - 32.0) / 280.0, (v_r - 24.0) / 280.0, 1.0]]], dtype=np.float64)
    projected, _ = cv2.fisheye.projectPoints(
        ray, np.zeros(3), np.zeros(3), camera, fisheye_d.reshape(4, 1)
    )
    np.testing.assert_allclose(
        [maps[0][v_r, u_r], maps[1][v_r, u_r]], projected.reshape(2), atol=1e-4
    )

    with pytest.raises(ValueError, match="4 coefficients"):
        rectification_maps(camera, np.zeros(5), (64, 48), distortion_model="equidistant")
    with pytest.raises(ValueError, match="Unsupported distortion_model"):
        rectification_maps(camera, np.zeros(5), (64, 48), distortion_model="rational_polynomial")

    # End-to-end Camera and _rectified with accepted equidistant intrinsics.
    info = {
        "image_width": 64,
        "image_height": 48,
        "camera_name": "forward",
        "frame_id": "forward_camera_optical",
        "status": "accepted_intrinsics",
        "distortion_model": "equidistant",
        "distortion_coefficients": {"data": fisheye_d.tolist()},
        "camera_matrix": {"data": camera.ravel().tolist()},
        "rectification_matrix": {"data": np.eye(3).ravel().tolist()},
        "projection_matrix": {"data": np.column_stack((camera, np.zeros(3))).ravel().tolist()},
    }
    ext = {
        "status": "accepted_hand_eye",
        "camera_name": "forward",
        "mount_link": "base_link",
        "optical_frame": "forward_camera_optical",
        "T_mount_link_from_camera_optical": {
            "xyz_m": [0.1, 0.0, 0.2],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
    }
    info_path = tmp_path / "info.yaml"
    ext_path = tmp_path / "ext.yaml"
    info_path.write_text(yaml.safe_dump(info))
    ext_path.write_text(yaml.safe_dump(ext))
    cam = Camera("forward", {"intrinsics": info_path, "extrinsics": ext_path})
    assert cam.distortion_model == "equidistant"
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    img[20:28, 28:36] = 200
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    snap = HostSnapshot(
        {
            "_host_timing": {
                "state_sample_finished_monotonic_s": 1.0,
                "camera_capture_monotonic_s": {"forward": 1.0},
            }
        },
        {"forward": jpeg},
        1.0,
        1.0,
    )
    view = cam.view(snap, {"base_link": np.eye(4)})
    assert view.rgb.shape == (48, 64, 3)
    rect_view = _rectified(img, camera, fisheye_d, np.eye(4), distortion_model="equidistant")
    assert rect_view.rgb.shape == (48, 64, 3)

    # Zero-coefficient equidistant fisheye still maps r_d = arctan(r) != r and MUST remap.
    wide_k = np.array([[20.0, 0.0, 32.0], [0.0, 20.0, 24.0], [0.0, 0.0, 1.0]], float)
    pattern = np.zeros((48, 64, 3), dtype=np.uint8)
    pattern[4:12, 4:12] = 255
    pattern[36:44, 52:60] = 180
    zero_eq = _rectified(pattern, wide_k, np.zeros(4), np.eye(4), distortion_model="equidistant")
    zero_pb = _rectified(pattern, wide_k, np.zeros(5), np.eye(4), distortion_model="plumb_bob")
    assert np.array_equal(zero_pb.rgb, pattern)
    assert not np.array_equal(zero_eq.rgb, pattern)
    expected_eq = cv2.remap(
        pattern,
        *rectification_maps(wide_k, np.zeros(4), (64, 48), distortion_model="equidistant"),
        cv2.INTER_LINEAR,
    )
    assert np.array_equal(zero_eq.rgb, expected_eq)

    info["distortion_coefficients"]["data"] = [0.0] * 5
    info_path.write_text(yaml.safe_dump(info))
    with pytest.raises(ValueError, match="invalid distortion coefficients"):
        Camera("forward", {"intrinsics": info_path, "extrinsics": ext_path})


@pytest.mark.parametrize("model", ["inverse_brown_conrady", "brown_conrady"])
def test_realsense_brown_conrady_rays_and_project_are_exact_inverses(model):
    from alohamini.perception.geometry import _project, _rays, realsense_rectification_maps

    # Realistic D435i color distortion (radial k1, k2, k3 + tangential p1, p2).
    coeffs = (0.145, -0.485, 0.0012, -0.0018, 0.412)
    lens = Intrinsics(64, 48, 60.0, 61.0, 32.0, 24.0, model, coeffs)
    cal = Calibration("123", 0.001, lens, lens, ROTATION, (0.0, 0.0, 0.0))

    v, u = np.indices((lens.height, lens.width), dtype=np.float64).reshape(2, -1)
    raw_z = np.full(u.shape, 1.5, dtype=np.float32)

    # Round-trip 1: pixel -> _rays -> _project -> pixel must agree to < 1e-4 px.
    u_rec, v_rec, z_rec = _project(cal, raw_z, 0.0)
    err_px = np.hypot(u_rec - u, v_rec - v)
    assert float(err_px.max()) < 1e-4
    np.testing.assert_allclose(z_rec, 1.5, atol=1e-6)

    # Round-trip 2: independent pinhole 3D ray -> _project -> _rays must recover exact ray.
    pinhole = Intrinsics(64, 48, 60.0, 61.0, 32.0, 24.0, "none", (0.0,) * 5)
    cal_p2d = Calibration("123", 0.001, lens, pinhole, ROTATION, (0.0, 0.0, 0.0))
    u_dist, v_dist, _ = _project(cal_p2d, raw_z, 0.0)
    rx, ry = _rays(lens, u_dist, v_dist)
    expected_x = (u - pinhole.ppx) / pinhole.fx
    expected_y = (v - pinhole.ppy) / pinhole.fy
    ray_err_px = np.hypot((rx - expected_x) * lens.fx, (ry - expected_y) * lens.fy)
    assert float(ray_err_px.max()) < 1e-4

    if model == "inverse_brown_conrady":
        # Verify exact match to Intel librealsense rs2_deproject_pixel_to_point formula.
        xd = (u - lens.ppx) / lens.fx
        yd = (v - lens.ppy) / lens.fy
        r2 = xd * xd + yd * yd
        k1, k2, p1, p2, k3 = coeffs
        f = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        ux = xd * f + 2.0 * p1 * xd * yd + p2 * (r2 + 2.0 * xd * xd)
        uy = yd * f + 2.0 * p2 * xd * yd + p1 * (r2 + 2.0 * yd * yd)
        got_x, got_y = _rays(lens, u, v)
        np.testing.assert_allclose(got_x, ux, atol=1e-12)
        np.testing.assert_allclose(got_y, uy, atol=1e-12)

        # Rectification maps for inverse_brown_conrady must map rectified pixels to u_dist, v_dist.
        maps = realsense_rectification_maps(lens)
        assert maps is not None and not maps[0].flags.writeable
        np.testing.assert_allclose(maps[0].ravel(), u_dist, atol=1e-4)
        np.testing.assert_allclose(maps[1].ravel(), v_dist, atol=1e-4)

    # Nonzero modified_brown_conrady remains explicitly rejected (never approximated).
    modified = Intrinsics(8, 6, 8.0, 8.0, 4.0, 3.0, "modified_brown_conrady", coeffs)
    with pytest.raises(ValueError, match="modified_brown_conrady"):
        _rays(modified, np.array([4.0]), np.array([3.0]))
    modified_zero = Intrinsics(8, 6, 8.0, 8.0, 4.0, 3.0, "modified_brown_conrady", (0.0,) * 5)
    np.testing.assert_allclose(
        _rays(modified_zero, np.array([4.0]), np.array([3.0])), ([0.0], [0.0])
    )

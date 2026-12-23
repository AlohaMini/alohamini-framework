import hashlib
import json
import runpy
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
import zmq

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))

from alohamini_camera.camera_info import (  # noqa: E402
    camera_info_is_accepted,
    load_camera_info_document,
)
from alohamini_camera.extrinsics_node import load_extrinsic  # noqa: E402
from calibration_io import (  # noqa: E402
    capture_path,
    result_path,
    sample_path,
    save_manifest,
    write_result,
)
from camera_board import BoardDetection, load_board  # noqa: E402

BOARD = PACKAGE / "config/cameras/boards/checkerboard_9x6_25mm.yaml"


def script(name):
    return runpy.run_path(str(PACKAGE / "scripts" / name))["main"]


def invoke(monkeypatch, main, *arguments):
    monkeypatch.setattr(sys, "argv", ["calibration", *map(str, arguments)])
    return main()


def test_workspace_paths_and_no_overwrite(tmp_path, monkeypatch):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    directory = capture_path("forward", "intrinsics", None)
    assert directory.parent == tmp_path / "calibration/cameras/captures"
    with pytest.raises(FileExistsError):
        capture_path("forward", "intrinsics", directory)
    with pytest.raises(ValueError):
        capture_path("../forward", "intrinsics", None)
    output = result_path("forward", "intrinsics", None)
    write_result(output, {"status": "candidate_intrinsics_requires_review"})
    with pytest.raises(FileExistsError):
        write_result(output, {})
    assert yaml.safe_load(output.read_text())["status"].startswith("candidate_")


def test_capture_manifest_and_contained_checksums(tmp_path):
    image = tmp_path / "sample.jpg"
    image.write_bytes(b"jpeg")
    assert sample_path(tmp_path, image.name, hashlib.sha256(b"jpeg").hexdigest()) == image
    with pytest.raises(ValueError, match="checksum"):
        sample_path(tmp_path, image.name, "wrong")
    with pytest.raises(ValueError, match="outside"):
        sample_path(tmp_path, "../missing.jpg")
    save_manifest(tmp_path, {"samples": []})
    save_manifest(tmp_path, {"samples": [{"file": image.name}]})
    assert len(yaml.safe_load((tmp_path / "manifest.yaml").read_text())["samples"]) == 1
    assert not list(tmp_path.glob(".manifest-*"))


@pytest.mark.parametrize("ending", ["timeout", "restart", "dimensions", "interrupt"])
def test_camera_capture_retains_unique_samples_on_failure(tmp_path, monkeypatch, ending):
    main = script("capture_camera_calibration")
    env = main.__globals__
    jpeg = cv2.imencode(".jpg", np.zeros((24, 32, 3), dtype=np.uint8))[1].tobytes()
    metadata = dict(
        schema_version=1,
        camera_name="forward",
        encoding="jpeg",
        sequence=1,
        width=32,
        height=24,
        capture_monotonic_s=1.0,
        capture_unix_ns=10**18,
        host_session_id="session1",
    )
    frames = [metadata, metadata.copy()]
    if ending in ("restart", "dimensions"):
        last = dict(metadata, sequence=2)
        last.update(
            host_session_id="session2" if ending == "restart" else "session1",
            width=64 if ending == "dimensions" else 32,
        )
        frames.append(last)

    class Socket:
        closed = False

        def setsockopt(self, *args):
            pass

        def connect(self, *args):
            pass

        def poll(self, *args):
            if not frames and ending == "interrupt":
                raise KeyboardInterrupt
            return bool(frames)

        def recv_multipart(self):
            return [b"camera/forward", json.dumps(frames.pop(0)).encode(), jpeg]

        def close(self, **kwargs):
            self.closed = True

    socket = Socket()

    class Context:
        terminated = False

        def socket(self, *args):
            return socket

        def term(self):
            self.terminated = True

    context = Context()
    monkeypatch.setattr(env["zmq"], "Context", lambda: context)
    ticks = iter(np.arange(0.0, 30.0, 0.1))
    monkeypatch.setattr(env["time"], "monotonic", lambda: float(next(ticks)))
    args = (
        "--host",
        "127.0.0.1",
        "--camera",
        "forward",
        "--output",
        tmp_path / "capture",
        "--count",
        "3",
        "--min-interval-sec",
        "0",
        "--timeout-sec",
        "2",
        "--no-preview",
    )
    if ending == "interrupt":
        assert invoke(monkeypatch, main, *args) == 0
    else:
        with pytest.raises(TimeoutError if ending == "timeout" else ValueError):
            invoke(monkeypatch, main, *args)
    manifest = yaml.safe_load((tmp_path / "capture/manifest.yaml").read_text())
    assert manifest["captured_samples"] == 1
    assert len(manifest["samples"]) == 1
    assert manifest["samples"][0]["host_session_id"] == "session1"
    assert (tmp_path / "capture/forward_0000.jpg").read_bytes() == jpeg
    assert socket.closed and context.terminated


def test_intrinsic_solver_outputs_readable_candidate(tmp_path, monkeypatch):
    main = script("calibrate_camera_intrinsics")
    rng = np.random.default_rng(23)
    obj = np.zeros((54, 1, 3), np.float32)
    obj[:, 0, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 0.025
    matrix = np.array([[600.0, 0, 320], [0, 605.0, 240], [0, 0, 1]])
    detections = []
    for index in range(20):
        points, _ = cv2.projectPoints(
            obj,
            rng.uniform(-0.5, 0.5, 3),
            rng.uniform([-0.12, -0.10, 0.5], [0.0, 0.0, 0.9]),
            matrix,
            np.zeros(5),
        )
        detections.append((tmp_path / f"{index}.jpg", BoardDetection(obj, points, 54)))
    monkeypatch.setitem(
        main.__globals__, "detect_points", lambda *args: ((640, 480), detections, [])
    )
    output = tmp_path / "candidate.yaml"
    assert (
        invoke(
            monkeypatch,
            main,
            "--capture-dir",
            tmp_path,
            "--board",
            BOARD,
            "--camera",
            "forward",
            "--frame-id",
            "camera_forward_optical_frame",
            "--output",
            output,
        )
        == 0
    )
    document = load_camera_info_document(output)
    assert not camera_info_is_accepted(document)
    np.testing.assert_allclose(
        np.array(document["camera_matrix"]["data"]).reshape(3, 3), matrix, atol=0.02
    )
    assert document["calibration_report"]["rms_px"] < 0.001


@pytest.mark.parametrize("calibration_type", ["eye_in_hand", "eye_to_hand"])
@pytest.mark.parametrize("failure", [None, "degenerate", "invalid_solver"])
def test_hand_eye_solver_preserves_transform_direction(
    tmp_path, monkeypatch, calibration_type, failure
):
    main = script("calibrate_hand_eye")
    env = main.__globals__
    rng = np.random.default_rng(91)

    def transform(rotation, translation):
        value = np.eye(4)
        value[:3, :3] = cv2.Rodrigues(np.asarray(rotation, dtype=float))[0]
        value[:3, 3] = translation
        return value

    def document(value):
        return {
            "translation_m": value[:3, 3].tolist(),
            "quaternion_xyzw": env["matrix_quaternion"](value[:3, :3]),
        }

    desired = transform([0.2, -0.15, 0.1], [0.04, 0.05, 0.1])
    fixed = transform([-0.1, 0.3, -0.2], [0.5, -0.1, 0.8])
    mount_offset = transform([0.02, 0.01, -0.1], [0.01, 0.02, 0.03])
    samples, targets = [], {}
    for index in range(20):
        base_gripper = transform(rng.uniform(-0.8, 0.8, 3), rng.uniform(-0.2, 0.2, 3))
        if failure == "degenerate":
            base_gripper[:3, :3] = np.eye(3)
        if calibration_type == "eye_in_hand":
            camera_target = np.linalg.inv(desired) @ np.linalg.inv(base_gripper) @ fixed
            base_mount = base_gripper @ mount_offset
        else:
            camera_target = np.linalg.inv(desired) @ base_gripper @ fixed
            base_mount = mount_offset
        filename = f"{index}.jpg"
        (tmp_path / filename).write_bytes(b"image")
        targets[filename] = camera_target
        samples.append(
            {
                "file": filename,
                "T_base_from_gripper": document(base_gripper),
                "T_base_from_mount": document(base_mount),
            }
        )
    fixed = calibration_type == "eye_to_hand"
    camera = "forward_d435i" if fixed else "forward"
    save_manifest(
        tmp_path,
        {
            "calibration_type": calibration_type,
            "camera_name": camera,
            **({"realsense_serial": "01234"} if fixed else {}),
            "base_frame": "base_link",
            "gripper_frame": "tool_link",
            "mount_link": "camera_mount",
            "samples": samples,
        },
    )
    monkeypatch.setitem(env, "target_to_camera", lambda path, *args: targets[path.name])
    monkeypatch.setitem(
        env,
        "load_camera_info_document",
        lambda path: {
            "camera_name": camera,
            "frame_id": "camera_optical",
            "distortion_model": "plumb_bob",
        },
    )
    output = tmp_path / "extrinsics.yaml"
    if failure == "invalid_solver":
        monkeypatch.setattr(
            cv2,
            "calibrateHandEye",
            lambda *args, **kwargs: (np.full((3, 3), np.nan), np.zeros((3, 1))),
        )
    if failure is not None:
        with pytest.raises(ValueError, match="independent axes|no valid hand-eye solution"):
            invoke(
                monkeypatch,
                main,
                "--capture-dir",
                tmp_path,
                "--intrinsics",
                "unused.yaml",
                "--board",
                BOARD,
                "--optical-frame",
                "camera_optical",
                "--output",
                output,
            )
        assert not output.exists()
        return
    assert (
        invoke(
            monkeypatch,
            main,
            "--capture-dir",
            tmp_path,
            "--intrinsics",
            "unused.yaml",
            "--board",
            BOARD,
            "--optical-frame",
            "camera_optical",
            "--output",
            output,
        )
        == 0
    )
    result = yaml.safe_load(output.read_text())
    # A preset capture carries its board/frame to a different machine.
    manifest_path = tmp_path / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["optical_frame"] = "camera_optical"
    manifest["hand_eye_preset"] = {"board": "board.yaml"}
    (tmp_path / "board.yaml").write_bytes(BOARD.read_bytes())
    save_manifest(tmp_path, manifest)
    relocated_output = tmp_path / "from_capture.yaml"
    assert (
        invoke(
            monkeypatch,
            main,
            "--capture-dir",
            tmp_path,
            "--intrinsics",
            "unused.yaml",
            "--output",
            relocated_output,
        )
        == 0
    )
    assert (
        yaml.safe_load(relocated_output.read_text())["T_parent_from_camera_optical"]
        == (result["T_parent_from_camera_optical"])
    )
    with pytest.raises(ValueError, match="non-accepted"):
        load_extrinsic(output)
    assert load_extrinsic(output, allow_candidate=True)[:2] == ("camera_mount", "camera_optical")
    assert result["status"] == "candidate_hand_eye_requires_review"
    if fixed:
        assert result["realsense_serial"] == "01234"
    assert result["parent_frame"] == (
        "tool_link" if calibration_type == "eye_in_hand" else "base_link"
    )
    np.testing.assert_allclose(result["T_parent_from_camera_optical"]["matrix"], desired, atol=1e-7)
    np.testing.assert_allclose(
        result["T_mount_link_from_camera_optical"]["matrix"],
        np.linalg.inv(mount_offset) @ desired,
        atol=1e-7,
    )


def test_generate_board_in_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    main = script("generate_charuco_board")
    board = PACKAGE / "config/cameras/boards/charuco_9x7_26mm_18p7_ids300_330.yaml"
    assert invoke(monkeypatch, main, "--board", board) == 0
    config = load_board(board)["print"]
    directory = tmp_path / "calibration/cameras/boards"
    assert (directory / config["pdf"]).read_bytes().startswith(b"%PDF")
    assert cv2.imread(str(directory / config["png"])).shape[:2] == (2100, 2970)
    with pytest.raises(ValueError, match="new file"):
        invoke(monkeypatch, main, "--board", board)


def test_camera_capture_over_local_zmq(tmp_path):
    context = zmq.Context()
    publisher = context.socket(zmq.XPUB)
    publisher.setsockopt(zmq.LINGER, 0)
    port = publisher.bind_to_random_port("tcp://127.0.0.1")
    process = subprocess.Popen(
        [
            sys.executable,
            str(PACKAGE / "scripts/capture_camera_calibration"),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--camera",
            "forward",
            "--output",
            str(tmp_path / "capture"),
            "--count",
            "3",
            "--min-interval-sec",
            "0",
            "--timeout-sec",
            "5",
            "--no-preview",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert publisher.poll(5000), "capture did not subscribe"
        assert publisher.recv() == b"\x01camera/forward"
        jpeg = cv2.imencode(".jpg", np.zeros((24, 32, 3), dtype=np.uint8))[1].tobytes()
        for sequence in range(1, 4):
            metadata = dict(
                schema_version=1,
                camera_name="forward",
                encoding="jpeg",
                sequence=sequence,
                width=32,
                height=24,
                host_session_id="local-test",
                capture_monotonic_s=time.monotonic(),
                capture_unix_ns=time.time_ns(),
            )
            publisher.send_multipart([b"camera/forward", json.dumps(metadata).encode(), jpeg])
            time.sleep(0.05)
        stdout, stderr = process.communicate(timeout=8)
        assert process.returncode == 0, stdout + stderr
        manifest = yaml.safe_load((tmp_path / "capture/manifest.yaml").read_text())
        assert [sample["sequence"] for sample in manifest["samples"]] == [1, 2, 3]
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=3)
        publisher.close()
        context.term()


@pytest.mark.parametrize("interruption", [None, "zero_timestamp", "tool", "camera_mount"])
def test_hand_eye_capture_saves_timestamp_matched_stationary_pose(tmp_path, interruption):
    env = runpy.run_path(str(PACKAGE / "scripts/capture_hand_eye_samples"))
    cls = env["HandEyeCapture"]
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import CompressedImage

    args = SimpleNamespace(
        camera="wrist_right",
        count=3,
        output=tmp_path,
        calibration_type="eye_in_hand",
        image_topic="/image",
        base_frame="base_link",
        gripper_frame="tool",
        mount_link="camera_mount",
        stationary_translation_mm=1.5,
        stationary_rotation_deg=0.75,
        stationary_dwell_sec=0.4,
        fixed_mount_translation_mm=2.0,
        fixed_mount_rotation_deg=1.0,
        min_translation_m=0.015,
        min_rotation_deg=8.0,
    )
    timestamps = []
    missing_frame = None

    def lookup(parent, child, stamp, **kwargs):
        if child == missing_frame:
            raise LookupError("TF unavailable at capture time")
        timestamps.append((parent, child, stamp.nanoseconds))
        transform = TransformStamped()
        transform.transform.rotation.w = 1.0
        return transform

    node = SimpleNamespace(
        args=args,
        samples=[],
        last_capture_ns=0,
        image_frame=None,
        stop_requested=False,
        stable_reference=None,
        stable_since_ns=None,
        show_preview=lambda jpeg: None,
        buffer=SimpleNamespace(lookup_transform=lookup),
        get_logger=lambda: SimpleNamespace(info=lambda text: None, warning=lambda text: None),
    )
    node.save_capture = lambda: cls.save_capture(node)
    message = CompressedImage()
    message.header.frame_id = "right_camera_optical"
    message.header.stamp.sec = 10
    message.data = cv2.imencode(".jpg", np.zeros((24, 32, 3), np.uint8))[1].tobytes()
    cls.on_image(node, message)
    assert not node.samples
    if interruption is not None:
        message.header.stamp.nanosec = 300_000_000
        if interruption == "zero_timestamp":
            message.header.stamp.sec = 0
            message.header.stamp.nanosec = 0
        else:
            missing_frame = interruption
        cls.on_image(node, message)
        missing_frame = None
        message.header.stamp.sec = 10
    message.header.stamp.nanosec = 500_000_000
    cls.on_image(node, message)
    expected_capture_ns = 10_500_000_000
    if interruption is not None:
        assert not node.samples  # Unknown motion cannot count toward the stationary dwell.
        message.header.stamp.sec = 11
        message.header.stamp.nanosec = 0
        cls.on_image(node, message)
        expected_capture_ns = 11_000_000_000
    cls.on_image(node, message)  # repeated timestamp must not produce another sample
    manifest = yaml.safe_load((tmp_path / "manifest.yaml").read_text())
    assert len(manifest["samples"]) == 1
    assert manifest["samples"][0]["capture_unix_ns"] == expected_capture_ns
    assert manifest["optical_frame"] == "right_camera_optical"
    assert timestamps[-2:] == [
        ("base_link", "tool", expected_capture_ns),
        ("base_link", "camera_mount", expected_capture_ns),
    ]


def test_hand_eye_closure_uses_unbiased_mean_rotation_and_rejects_mount_drift(
    tmp_path, monkeypatch
):
    env = runpy.run_path(str(PACKAGE / "scripts/calibrate_hand_eye"))
    closure = env["closure_residual"]
    e2h_closure = env["eye_to_hand_closure_residual"]

    def rot_z(deg):
        value = np.eye(4)
        value[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(deg)]))[0]
        return value

    # Sample 0 has a +6 deg outlier while samples 1..4 agree at 0 deg.
    # Comparing against sample 0 gives sqrt(4/5)*6 = 5.37 deg; against SO(3) mean gives ~2.4 deg.
    eye = np.eye(4)
    poses = [rot_z(6.0), eye, eye, eye, eye]
    _, rot_rms = closure(poses, [eye] * 5, eye)
    assert np.degrees(rot_rms) < 3.0
    _, e2h_rms = e2h_closure([np.linalg.inv(p) for p in poses], [eye] * 5, eye)
    assert np.degrees(e2h_rms) < 3.0

    # Mount drift across eye-to-hand samples must be rejected rather than silently using sample 0.
    main = env["main"]
    rng = np.random.default_rng(17)

    def transform(rotation, translation):
        value = np.eye(4)
        value[:3, :3] = cv2.Rodrigues(np.asarray(rotation, dtype=float))[0]
        value[:3, 3] = translation
        return value

    def doc(value):
        return {
            "translation_m": value[:3, 3].tolist(),
            "quaternion_xyzw": env["matrix_quaternion"](value[:3, :3]),
        }

    desired = transform([0.2, -0.15, 0.1], [0.04, 0.05, 0.1])
    fixed = transform([-0.1, 0.3, -0.2], [0.5, -0.1, 0.8])
    mount = transform([0.02, 0.01, -0.1], [0.01, 0.02, 0.03])
    drifted_mount = transform([0.02, 0.01, -0.1], [0.01, 0.02, 0.045])  # +15 mm lift drift
    samples, targets = [], {}
    for index in range(10):
        base_gripper = transform(rng.uniform(-0.8, 0.8, 3), rng.uniform(-0.2, 0.2, 3))
        filename = f"{index}.jpg"
        (tmp_path / filename).write_bytes(b"image")
        targets[filename] = np.linalg.inv(desired) @ base_gripper @ fixed
        samples.append(
            {
                "file": filename,
                "T_base_from_gripper": doc(base_gripper),
                "T_base_from_mount": doc(mount if index < 5 else drifted_mount),
            }
        )
    save_manifest(
        tmp_path,
        {
            "calibration_type": "eye_to_hand",
            "camera_name": "forward",
            "base_frame": "base_link",
            "gripper_frame": "tool_link",
            "mount_link": "camera_mount",
            "samples": samples,
        },
    )
    monkeypatch.setitem(
        main.__globals__, "target_to_camera", lambda path, *args: targets[path.name]
    )
    monkeypatch.setitem(
        main.__globals__,
        "load_camera_info_document",
        lambda path: {
            "camera_name": "forward",
            "frame_id": "camera_optical",
            "distortion_model": "plumb_bob",
        },
    )
    with pytest.raises(ValueError, match="[Mm]ount.*changed|rigid"):
        invoke(
            monkeypatch,
            main,
            "--capture-dir",
            tmp_path,
            "--intrinsics",
            "unused.yaml",
            "--board",
            BOARD,
            "--optical-frame",
            "camera_optical",
            "--min-valid-samples",
            "5",
            "--output",
            tmp_path / "extrinsics.yaml",
        )


def test_hand_eye_pnp_rejects_reprojection_outlier_and_accepts_valid_planar_pose(
    tmp_path, monkeypatch
):
    env = runpy.run_path(str(PACKAGE / "scripts/calibrate_hand_eye"))
    target_to_camera = env["target_to_camera"]
    img_path = tmp_path / "frame.jpg"
    cv2.imwrite(str(img_path), np.zeros((480, 640, 3), dtype=np.uint8))
    obj = np.zeros((54, 1, 3), np.float32)
    obj[:, 0, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 0.025
    matrix = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    rvec = np.array([0.2, -0.3, 0.1])
    tvec = np.array([-0.1, -0.05, 0.65])
    projected, _ = cv2.projectPoints(obj, rvec, tvec, matrix, np.zeros(5))
    intrinsics = {
        "image_width": 640,
        "image_height": 480,
        "distortion_model": "plumb_bob",
        "camera_matrix": {"data": matrix.reshape(-1).tolist()},
        "distortion_coefficients": {"data": [0.0, 0.0, 0.0, 0.0, 0.0]},
    }
    monkeypatch.setitem(
        target_to_camera.__globals__,
        "detect_board",
        lambda image, board: BoardDetection(obj, projected, 54),
    )
    pose = target_to_camera(img_path, load_board(BOARD), intrinsics)
    assert pose[2, 3] == pytest.approx(0.65, abs=1e-4)

    # Corrupted detections producing >3 px reprojection RMS must be rejected.
    corrupted = projected.copy()
    corrupted[::2, 0, 0] += 25.0
    monkeypatch.setitem(
        target_to_camera.__globals__,
        "detect_board",
        lambda image, board: BoardDetection(obj, corrupted, 54),
    )
    with pytest.raises(ValueError, match="reprojection"):
        target_to_camera(img_path, load_board(BOARD), intrinsics)

    # Equidistant fisheye PnP with non-zero distortion recovers accurate pose and rejects outliers.
    fisheye_dist = np.array([-0.08, 0.02, -0.005, 0.001], dtype=np.float64)
    fish_proj, _ = cv2.fisheye.projectPoints(
        obj.astype(np.float64), rvec, tvec, matrix, fisheye_dist
    )
    fisheye_intrinsics = {
        "image_width": 640,
        "image_height": 480,
        "distortion_model": "equidistant",
        "camera_matrix": {"data": matrix.reshape(-1).tolist()},
        "distortion_coefficients": {"data": fisheye_dist.tolist()},
    }
    monkeypatch.setitem(
        target_to_camera.__globals__,
        "detect_board",
        lambda image, board: BoardDetection(obj, fish_proj.astype(np.float32), 54),
    )
    fish_pose = target_to_camera(img_path, load_board(BOARD), fisheye_intrinsics)
    assert fish_pose[2, 3] == pytest.approx(0.65, abs=1e-4)
    fish_corrupted = fish_proj.copy()
    fish_corrupted[::2, 0, 0] += 25.0
    monkeypatch.setitem(
        target_to_camera.__globals__,
        "detect_board",
        lambda image, board: BoardDetection(obj, fish_corrupted.astype(np.float32), 54),
    )
    with pytest.raises(ValueError, match="reprojection"):
        target_to_camera(img_path, load_board(BOARD), fisheye_intrinsics)


def test_intrinsic_solver_rejects_unphysical_principal_point_aspect_and_folded_distortion():
    env = runpy.run_path(str(PACKAGE / "scripts/calibrate_camera_intrinsics"))
    validate_intrinsics = env["validate_intrinsics"]
    good_k = np.array([[600.0, 0.0, 320.0], [0.0, 605.0, 240.0], [0.0, 0.0, 1.0]])
    validate_intrinsics(good_k, np.zeros((1, 5)), (640, 480), "plumb_bob")
    validate_intrinsics(good_k, np.zeros((4, 1)), (640, 480), "equidistant")

    # Valid wide-angle barrel plumb_bob (strictly monotonic; fails 5-iter undistortPoints).
    wide_barrel_k = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
    validate_intrinsics(
        wide_barrel_k, np.array([[-0.35, 0.08, 0.0, 0.0, 0.0]]), (640, 480), "plumb_bob"
    )
    # Valid pincushion plumb_bob monotonic inside the sensor even if it folds outside.
    pincushion_k = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    validate_intrinsics(
        pincushion_k, np.array([[0.30, -0.05, 0.0, 0.0, 0.0]]), (640, 480), "plumb_bob"
    )
    # Valid wide-angle 160 deg, 180 deg, 110 deg (neg k4), and stereographic (pos k1) fisheye pass.
    fish_160_k = np.array([[285.0, 0.0, 320.0], [0.0, 285.0, 240.0], [0.0, 0.0, 1.0]])
    validate_intrinsics(
        fish_160_k, np.array([[0.02], [-0.01], [0.0], [0.0]]), (640, 480), "equidistant"
    )
    fish_180_k = np.array([[200.0, 0.0, 320.0], [0.0, 200.0, 240.0], [0.0, 0.0, 1.0]])
    validate_intrinsics(fish_180_k, np.zeros((4, 1)), (640, 480), "equidistant")
    validate_intrinsics(
        fish_180_k, np.array([[0.0833], [0.0], [0.0], [0.0]]), (640, 480), "equidistant"
    )
    fish_110_k = np.array([[420.0, 0.0, 320.0], [0.0, 420.0, 240.0], [0.0, 0.0, 1.0]])
    validate_intrinsics(
        fish_110_k, np.array([[0.0], [0.0], [0.0], [-0.04]]), (640, 480), "equidistant"
    )

    bad_cx = np.array([[600.0, 0.0, 700.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="principal point"):
        validate_intrinsics(bad_cx, np.zeros((1, 5)), (640, 480), "plumb_bob")

    bad_aspect = np.array([[600.0, 0.0, 320.0], [0.0, 200.0, 240.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="aspect ratio"):
        validate_intrinsics(bad_aspect, np.zeros((1, 5)), (640, 480), "plumb_bob")

    # Corner-folded barrel plumb_bob (peaks at r_u=0.976, r_d=0.651 < 0.80 corner).
    with pytest.raises(ValueError, match="folds"):
        validate_intrinsics(
            pincushion_k, np.array([[-0.35, 0.0, 0.0, 0.0, 0.0]]), (640, 480), "plumb_bob"
        )
    # Folded equidistant fisheye (k4=-0.015 folds at 73.6 deg inside the 160 deg frame).
    with pytest.raises(ValueError, match="folds"):
        validate_intrinsics(
            fish_160_k, np.array([[0.0], [0.0], [0.0], [-0.015]]), (640, 480), "equidistant"
        )
    # Extreme non-invertible tangential distortion fails the round-trip invertibility check.
    non_invertible = np.array([[0.0, 0.0, 2.0, 2.0, 0.0]])
    with pytest.raises(ValueError, match="invert|folds"):
        validate_intrinsics(good_k, non_invertible, (640, 480), "plumb_bob")


def test_camera_capture_board_gate_skips_blank_frames_and_saves_detected_frames(
    tmp_path, monkeypatch
):
    main = script("capture_camera_calibration")
    env = main.__globals__
    pattern = np.zeros((24, 32, 3), dtype=np.uint8)
    pattern[::4, ::4] = 255
    jpeg = cv2.imencode(".jpg", pattern)[1].tobytes()
    frames = [
        dict(
            schema_version=1,
            camera_name="forward",
            encoding="jpeg",
            sequence=seq,
            width=32,
            height=24,
            capture_monotonic_s=float(seq),
            capture_unix_ns=10**18 + seq,
            host_session_id="session1",
        )
        for seq in (1, 2)
    ]

    class Socket:
        def setsockopt(self, *args):
            pass

        def connect(self, *args):
            pass

        def poll(self, *args):
            return bool(frames)

        def recv_multipart(self):
            return [b"camera/forward", json.dumps(frames.pop(0)).encode(), jpeg]

        def close(self, **kwargs):
            pass

    class Context:
        def socket(self, *args):
            return Socket()

        def term(self):
            pass

    detections = iter(
        [
            None,
            BoardDetection(
                np.zeros((12, 1, 3), np.float32), np.ones((12, 1, 2), np.float32) * 10.0, 12
            ),
        ]
    )
    monkeypatch.setattr(env["zmq"], "Context", lambda: Context())
    monkeypatch.setitem(env, "detect_board", lambda image, board: next(detections))
    ticks = iter(np.arange(0.0, 30.0, 0.5))
    monkeypatch.setattr(env["time"], "monotonic", lambda: float(next(ticks)))
    assert (
        invoke(
            monkeypatch,
            main,
            "--host",
            "127.0.0.1",
            "--camera",
            "forward",
            "--board",
            BOARD,
            "--output",
            tmp_path / "capture",
            "--count",
            "1",
            "--min-interval-sec",
            "0",
            "--timeout-sec",
            "5",
            "--no-preview",
        )
        == 0
    )
    manifest = yaml.safe_load((tmp_path / "capture/manifest.yaml").read_text())
    assert [sample["sequence"] for sample in manifest["samples"]] == [2]
    assert manifest["samples"][0]["detected_points"] == 12


def test_hand_eye_capture_board_gate_skips_frames_without_visible_target(tmp_path, monkeypatch):
    env = runpy.run_path(str(PACKAGE / "scripts/capture_hand_eye_samples"))
    cls = env["HandEyeCapture"]
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import CompressedImage

    args = SimpleNamespace(
        camera="wrist_right",
        count=2,
        output=tmp_path,
        calibration_type="eye_in_hand",
        image_topic="/image",
        base_frame="base_link",
        gripper_frame="tool",
        mount_link="camera_mount",
        stationary_translation_mm=1.5,
        stationary_rotation_deg=0.75,
        stationary_dwell_sec=0.4,
        fixed_mount_translation_mm=2.0,
        fixed_mount_rotation_deg=1.0,
        min_translation_m=0.015,
        min_rotation_deg=8.0,
        board_config=load_board(BOARD),
    )

    def lookup(parent, child, stamp, **kwargs):
        transform = TransformStamped()
        transform.transform.rotation.w = 1.0
        return transform

    detections = iter(
        [
            None,
            BoardDetection(
                np.zeros((16, 1, 3), np.float32), np.ones((16, 1, 2), np.float32) * 10.0, 16
            ),
        ]
    )
    monkeypatch.setitem(
        cls.on_image.__globals__, "detect_board", lambda image, board: next(detections)
    )
    node = SimpleNamespace(
        args=args,
        samples=[],
        last_capture_ns=0,
        image_frame=None,
        stop_requested=False,
        stable_reference=None,
        stable_since_ns=None,
        last_board_warning_monotonic=0.0,
        preview_status="",
        show_preview=lambda jpeg, detection=None: None,
        buffer=SimpleNamespace(lookup_transform=lookup),
        get_logger=lambda: SimpleNamespace(info=lambda text: None, warning=lambda text: None),
    )
    node.save_capture = lambda: cls.save_capture(node)
    jpeg = cv2.imencode(".jpg", np.zeros((24, 32, 3), dtype=np.uint8))[1].tobytes()

    def send(sec, nanosec):
        message = CompressedImage()
        message.header.frame_id = "right_camera_optical"
        message.header.stamp.sec = sec
        message.header.stamp.nanosec = nanosec
        message.data = jpeg
        cls.on_image(node, message)

    send(10, 0)
    send(10, 500_000_000)  # stationary dwell reached, but detect_board returns None -> skipped!
    assert not node.samples
    assert "target" in node.preview_status.lower() or "board" in node.preview_status.lower()
    send(11, 0)  # stationary dwell still met, detect_board succeeds -> saved!
    assert len(node.samples) == 1
    assert node.samples[0]["detected_points"] == 16


def test_camera_capture_sharpness_and_corner_shift_gates(tmp_path, monkeypatch):
    main = script("capture_camera_calibration")
    env = main.__globals__
    blurry_jpeg = cv2.imencode(".jpg", np.full((32, 48, 3), 120, dtype=np.uint8))[1].tobytes()
    sharp = np.zeros((32, 48, 3), dtype=np.uint8)
    sharp[::4, ::4] = 255
    sharp_jpeg = cv2.imencode(".jpg", sharp)[1].tobytes()

    obj = np.zeros((4, 1, 3), np.float32)
    obj[:, 0, :2] = [[0.0, 0.0], [0.025, 0.0], [0.0, 0.025], [0.025, 0.025]]
    base_pts = np.array([[[5.0, 5.0]], [[15.0, 5.0]], [[5.0, 15.0]], [[15.0, 15.0]]], np.float32)

    # Frame 1: blurry -> rejected.
    # Frame 2: sharp at base_pts -> saved (#1).
    # Frame 3: sharp at base_pts + 3 px (< 15 px shift) -> rejected as duplicate.
    # Frame 4: sharp at base_pts + 20 px (>= 15 px shift) -> saved (#2).
    packets = [
        (1, blurry_jpeg, BoardDetection(obj, base_pts, 4)),
        (2, sharp_jpeg, BoardDetection(obj, base_pts, 4)),
        (3, sharp_jpeg, BoardDetection(obj, base_pts + 3.0, 4)),
        (4, sharp_jpeg, BoardDetection(obj, base_pts + 20.0, 4)),
    ]
    detections = [item[2] for item in packets]
    wire = [
        [
            b"camera/forward",
            json.dumps(
                dict(
                    schema_version=1,
                    camera_name="forward",
                    encoding="jpeg",
                    sequence=seq,
                    width=48,
                    height=32,
                    capture_monotonic_s=float(seq),
                    capture_unix_ns=10**18 + seq,
                    host_session_id="session1",
                )
            ).encode(),
            payload,
        ]
        for seq, payload, _ in packets
    ]

    class Socket:
        def setsockopt(self, *args):
            pass

        def connect(self, *args):
            pass

        def poll(self, *args):
            return bool(wire)

        def recv_multipart(self):
            return wire.pop(0)

        def close(self, **kwargs):
            pass

    class Context:
        def socket(self, *args):
            return Socket()

        def term(self):
            pass

    det_iter = iter(detections)
    monkeypatch.setattr(env["zmq"], "Context", lambda: Context())
    monkeypatch.setitem(env, "detect_board", lambda image, board: next(det_iter))
    ticks = iter(np.arange(0.0, 30.0, 0.5))
    monkeypatch.setattr(env["time"], "monotonic", lambda: float(next(ticks)))
    assert (
        invoke(
            monkeypatch,
            main,
            "--host",
            "127.0.0.1",
            "--camera",
            "forward",
            "--board",
            BOARD,
            "--output",
            tmp_path / "gated",
            "--count",
            "2",
            "--min-interval-sec",
            "0",
            "--min-sharpness",
            "25",
            "--min-corner-shift-px",
            "15",
            "--timeout-sec",
            "5",
            "--no-preview",
        )
        == 0
    )
    manifest = yaml.safe_load((tmp_path / "gated/manifest.yaml").read_text())
    assert [sample["sequence"] for sample in manifest["samples"]] == [2, 4]
    assert all(sample["sharpness"] >= 25.0 for sample in manifest["samples"])


def test_hand_eye_capture_inspects_timestamp_mode_and_rejects_receipt_under_host_wall(tmp_path):
    from collections import deque

    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String

    env = runpy.run_path(str(PACKAGE / "scripts/capture_hand_eye_samples"))
    cls = env["HandEyeCapture"]

    def make_node(requested_mode):
        warnings, errors = [], []
        args = SimpleNamespace(
            camera="forward",
            count=2,
            output=tmp_path / requested_mode,
            calibration_type="eye_to_hand",
            image_topic="/image",
            base_frame="base_link",
            gripper_frame="tool",
            mount_link="front_camera",
            stationary_translation_mm=1.5,
            stationary_rotation_deg=0.75,
            stationary_dwell_sec=0.4,
            fixed_mount_translation_mm=2.0,
            fixed_mount_rotation_deg=1.0,
            min_translation_m=0.015,
            min_rotation_deg=8.0,
            timestamp_mode=requested_mode,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        node = SimpleNamespace(
            args=args,
            samples=[],
            last_capture_ns=0,
            image_frame="forward_camera_optical",
            stop_requested=False,
            stable_reference=None,
            stable_since_ns=None,
            reported_timestamp_mode=None,
            observed_timestamp_mode=None,
            timestamp_mode_error=None,
            last_camera_clock=None,
            recent_image_stamps=deque(maxlen=16),
            recent_clock_stamps=deque(maxlen=16),
            clock_messages_seen=0,
            clock_matches=0,
            _warned_timestamp_mode=False,
            preview_status="",
            show_preview=lambda jpeg: None,
            get_logger=lambda: SimpleNamespace(
                info=lambda text: None,
                warning=warnings.append,
                error=errors.append,
            ),
        )
        node.check_timestamp_mode = lambda: cls.check_timestamp_mode(node)
        node.save_capture = lambda: cls.save_capture(node)
        return node, warnings, errors

    diag = DiagnosticArray()
    status = DiagnosticStatus(name="alohamini_camera/forward")
    status.values = [KeyValue(key="timestamp_mode", value="receipt")]
    diag.status = [status]

    # host_wall requested + camera reports receipt -> error set and on_image fails cleanly.
    node_hw, _, errors_hw = make_node("host_wall")
    cls.on_diagnostics(node_hw, diag)
    assert node_hw.timestamp_mode_error is not None and errors_hw
    msg = CompressedImage()
    msg.header.frame_id = "forward_camera_optical"
    msg.header.stamp.sec = 10
    msg.data = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    with pytest.raises(RuntimeError, match="receipt"):
        cls.on_image(node_hw, msg)

    # receipt requested + camera reports receipt -> warns and records honest manifest requirement.
    node_rcpt, warnings_rcpt, _ = make_node("receipt")
    cls.on_diagnostics(node_rcpt, diag)
    assert node_rcpt.timestamp_mode_error is None and warnings_rcpt
    node_rcpt.save_capture()
    manifest_rcpt = yaml.safe_load((node_rcpt.args.output / "manifest.yaml").read_text())
    assert manifest_rcpt["timestamp_mode"]["effective"] == "receipt"
    assert manifest_rcpt["timestamp_requirement"] == "receipt_time_stationary_only"

    # Matching /alohamini/camera_clock stamps confirm host_wall mode.
    node_clock, _, _ = make_node("host_wall")
    node_clock.recent_image_stamps.append(10_000_000_000)
    cls.on_camera_clock(
        node_clock,
        String(
            data=json.dumps(
                {
                    "camera_name": "forward",
                    "host_session_id": "s1",
                    "capture_unix_ns": 10_000_000_000,
                    "capture_monotonic_s": 1.0,
                }
            )
        ),
    )
    assert node_clock.observed_timestamp_mode == "host_wall"
    node_clock.save_capture()
    manifest_hw = yaml.safe_load((node_clock.args.output / "manifest.yaml").read_text())
    assert manifest_hw["timestamp_requirement"] == "host_capture_time_with_synchronized_clocks"


def test_intrinsic_solver_prunes_outlier_views_and_enforces_equidistant_charuco_corners(
    tmp_path, monkeypatch
):
    main = script("calibrate_camera_intrinsics")
    env = main.__globals__
    rng = np.random.default_rng(77)
    obj = np.zeros((54, 1, 3), np.float32)
    obj[:, 0, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 0.025
    matrix = np.array([[600.0, 0.0, 320.0], [0.0, 605.0, 240.0], [0.0, 0.0, 1.0]])
    detections = []
    for index in range(21):
        points, _ = cv2.projectPoints(
            obj,
            rng.uniform(-0.5, 0.5, 3),
            rng.uniform([-0.12, -0.10, 0.5], [0.0, 0.0, 0.9]),
            matrix,
            np.zeros(5),
        )
        if index == 20:
            points = points.copy()
            points[::2, 0, 0] += 35.0  # Gross outlier view
        detections.append((tmp_path / f"{index}.jpg", BoardDetection(obj, points, 54)))

    monkeypatch.setitem(env, "detect_points", lambda *args: ((640, 480), list(detections), []))
    output = tmp_path / "pruned.yaml"
    assert (
        invoke(
            monkeypatch,
            main,
            "--capture-dir",
            tmp_path,
            "--board",
            BOARD,
            "--camera",
            "forward",
            "--frame-id",
            "forward_camera_optical",
            "--min-frames",
            "20",
            "--max-view-error-px",
            "3.0",
            "--output",
            output,
        )
        == 0
    )
    report = load_camera_info_document(output)["calibration_report"]
    assert report["valid_images"] == 20
    assert [item["file"] for item in report["pruned_outliers"]] == ["20.jpg"]
    assert report["rms_px"] < 0.01

    # Requiring 21 frames after pruning the outlier must fail clearly.
    with pytest.raises(ValueError, match="remain after pruning"):
        invoke(
            monkeypatch,
            main,
            "--capture-dir",
            tmp_path,
            "--board",
            BOARD,
            "--camera",
            "forward",
            "--frame-id",
            "forward_camera_optical",
            "--min-frames",
            "21",
            "--max-view-error-px",
            "3.0",
            "--output",
            tmp_path / "too_few.yaml",
        )

    # Validate minimum_charuco_corners for equidistant fisheye (>= 12 corners enforced).
    charuco_board = load_board(
        PACKAGE / "config/cameras/boards/charuco_9x7_26mm_18p7_ids300_330.yaml"
    )
    eff_board, eff_min = env["effective_board_config"](charuco_board, "equidistant")
    assert eff_min == 12 and eff_board["minimum_charuco_corners"] == 12
    tiny_charuco = {
        **charuco_board,
        "squares_x": 4,
        "squares_y": 3,
        "minimum_charuco_corners": 6,
    }
    with pytest.raises(ValueError, match="at least 12 inner corners"):
        env["effective_board_config"](tiny_charuco, "equidistant")
    bad_min = {**charuco_board, "minimum_charuco_corners": 2}
    with pytest.raises(ValueError, match="between 4"):
        env["effective_board_config"](bad_min, "plumb_bob")


def test_intrinsic_solver_fix_k3_flag_and_validation(tmp_path, monkeypatch):
    main = script("calibrate_camera_intrinsics")
    rng = np.random.default_rng(42)
    obj = np.zeros((54, 1, 3), np.float32)
    obj[:, 0, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 0.025
    true_k = np.array([[380.0, 0.0, 320.0], [0.0, 380.0, 240.0], [0.0, 0.0, 1.0]])
    true_d = np.array([-0.31, 0.08, 0.0, 0.0, 0.0], dtype=np.float64)
    detections = []
    for index in range(20):
        points, _ = cv2.projectPoints(
            obj,
            rng.uniform(-0.45, 0.45, 3),
            rng.uniform([-0.22, -0.16, 0.24], [0.02, 0.02, 0.42]),
            true_k,
            true_d,
        )
        detections.append((tmp_path / f"{index:02d}.jpg", BoardDetection(obj, points, 54)))
    # Add subpixel noise so free-k3 fits a nonzero k3 while --fix-k3 pins k3=0.0.
    noisy_detections = [
        (
            p,
            BoardDetection(
                det.object_points,
                det.image_points + rng.normal(0.0, 0.1, det.image_points.shape).astype(np.float32),
                det.point_count,
            ),
        )
        for p, det in detections
    ]
    monkeypatch.setitem(
        main.__globals__, "detect_points", lambda *args: ((640, 480), noisy_detections, [])
    )

    output = tmp_path / "intrinsics_k3_0.yaml"
    assert (
        invoke(
            monkeypatch,
            main,
            "--capture-dir",
            tmp_path,
            "--board",
            BOARD,
            "--camera",
            "forward",
            "--frame-id",
            "forward_camera_optical",
            "--model",
            "plumb_bob",
            "--fix-k3",
            "--min-frames",
            "10",
            "--output",
            output,
        )
        == 0
    )
    doc = load_camera_info_document(output)
    assert doc["distortion_coefficients"]["data"][4] == 0.0
    assert doc["calibration_report"]["fix_k3"] is True
    assert doc["calibration_report"]["rms_px"] < 0.6

    # When plumb_bob without --fix-k3 folds, the error message must guide users to --fix-k3.
    monkeypatch.setitem(
        main.__globals__,
        "calibrate_with_pruning",
        lambda dets, size, model, **kw: (
            dets,
            0.4,
            np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
            np.array([[-0.35, 0.0, 0.0, 0.0, 0.0]]),
            [0.4] * len(dets),
            [],
        ),
    )
    with pytest.raises(ValueError, match="retry with --fix-k3"):
        invoke(
            monkeypatch,
            main,
            "--capture-dir",
            tmp_path,
            "--board",
            BOARD,
            "--camera",
            "forward",
            "--frame-id",
            "forward_camera_optical",
            "--model",
            "plumb_bob",
            "--min-frames",
            "10",
            "--output",
            tmp_path / "folded.yaml",
        )

    with pytest.raises(ValueError, match="--fix-k3 only applies"):
        invoke(
            monkeypatch,
            main,
            "--capture-dir",
            tmp_path,
            "--board",
            BOARD,
            "--camera",
            "forward",
            "--frame-id",
            "forward_camera_optical",
            "--model",
            "equidistant",
            "--fix-k3",
        )

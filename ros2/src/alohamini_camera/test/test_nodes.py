import io
import json
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import rclpy
import yaml
import zmq
from alohamini_camera.camera_node import AlohaMiniCameraNode
from alohamini_camera.extrinsics_node import CameraExtrinsicsNode, load_extrinsic
from alohamini_camera.protocol import parse_camera_message
from PIL import Image as PilImage
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from test_protocol import camera_info

from alohamini.hardware.camera import JpegSnapshot
from alohamini.model import get_robot_model
from alohamini.paths import WorkspacePaths
from alohamini.runtime.camera_stream import encode_camera_stream_message


@pytest.fixture
def ros(monkeypatch):
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.setenv("ROS_DOMAIN_ID", "83")
    rclpy.init(args=[])
    nodes = []

    def create(cls=AlohaMiniCameraNode, **parameters):
        node = cls(
            parameter_overrides=[Parameter(name, value=value) for name, value in parameters.items()]
        )
        nodes.append(node)
        return node

    yield create
    for node in reversed(nodes):
        node.destroy_node()
    rclpy.shutdown()


@pytest.fixture
def publisher():
    with zmq.Context() as context, context.socket(zmq.PUB) as socket:
        socket.linger = 0
        port = socket.bind_to_random_port("tcp://127.0.0.1")
        yield socket, port


def parts(session="session-a", sequence=1, camera="forward"):
    output = io.BytesIO()
    PilImage.new("RGB", (16, 8), (255, 0, 0)).save(output, format="JPEG", quality=70)
    return encode_camera_stream_message(
        camera,
        JpegSnapshot(time.monotonic(), output.getvalue(), 16, 8),
        sequence,
        host_session_id=session,
    )


def camera(ros, publisher, tmp_path, **parameters):
    return ros(host="127.0.0.1", port=publisher[1], calibration_dir=str(tmp_path), **parameters)


def test_native_model_assets_and_storage_paths_work_in_ros_install():
    model = get_robot_model("alohamini2pro")
    assert model.description_path("collision").is_file()
    assert model.actuators[0].name == "arm_left_shoulder_pan"
    assert WorkspacePaths().calibration.name == "calibration"


@pytest.mark.parametrize("selection", [
    "[auto]", "[forward, wrist_right]", "[forward_left, forward_right, wrist_right]",
])
def test_launch_entry_accepts_default_and_explicit_camera_selection(
    publisher, tmp_path, monkeypatch, selection
):
    from ament_index_python.packages import get_package_share_directory
    from launch import LaunchDescription, LaunchService
    from launch.actions import (
        EmitEvent,
        IncludeLaunchDescription,
        RegisterEventHandler,
        TimerAction,
    )
    from launch.event_handlers import OnProcessExit
    from launch.events import Shutdown
    from launch.launch_description_sources import PythonLaunchDescriptionSource

    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.setenv("ROS_DOMAIN_ID", "83")
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path / "logs"))
    entry = Path(get_package_share_directory("alohamini_camera")) / "launch/camera.launch.py"
    exits = []
    service = LaunchService()
    service.include_launch_description(
        LaunchDescription(
            [
                RegisterEventHandler(
                    OnProcessExit(on_exit=lambda event, context: exits.append(event.returncode))
                ),
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(str(entry)),
                    launch_arguments={
                        "host": "127.0.0.1",
                        "port": str(publisher[1]),
                        "cameras": selection,
                        "calibration_dir": str(tmp_path),
                    }.items(),
                ),
                TimerAction(
                    period=1.0, actions=[EmitEvent(event=Shutdown(reason="test complete"))]
                ),
            ]
        )
    )
    assert service.run() == 0
    assert exits == [0]


def test_host_restart_resets_all_camera_sequences_and_rejects_retired_messages(
    ros, publisher, tmp_path
):
    node = camera(ros, publisher, tmp_path)
    node.publish_frame(parse_camera_message(parts(sequence=100)))
    node.publish_frame(parse_camera_message(parts(sequence=200, camera="wrist_right")))
    node.publish_frame(parse_camera_message(parts(session="session-b")))
    assert node.last_sequence["forward"] == 1
    assert node.last_sequence["wrist_right"] == 0
    assert node.last_frame_monotonic["wrist_right"] is None
    node.publish_frame(parse_camera_message(parts(sequence=201, camera="wrist_right")))
    assert node.host_session_id == "session-b"
    assert node.last_sequence["wrist_right"] == 0
    node.publish_frame(parse_camera_message(parts(session="session-b", camera="wrist_right")))
    assert node.last_sequence["wrist_right"] == 1
    assert node.dropped["wrist_right"] == 1


def test_duplicate_or_malformed_frames_do_not_advance_session_or_publish(ros, publisher, tmp_path):
    node = camera(ros, publisher, tmp_path)
    frame = parse_camera_message(parts(sequence=5))
    node.publish_frame(frame)
    node.publish_frame(frame)
    assert node.received["forward"] == 1
    with pytest.raises(ValueError):
        node.publish_frame(replace(frame, host_session_id="bad-session", width=32))
    assert node.host_session_id == "session-a"
    assert node.received["forward"] == 1


def test_raw_decode_is_demand_driven_and_unused_cameras_are_not_stale_errors(
    ros, publisher, tmp_path
):
    node = camera(ros, publisher, tmp_path)
    with patch.object(PilImage.Image, "convert", side_effect=AssertionError("unrequested decode")):
        node.publish_frame(parse_camera_message(parts()))
    diagnostics = Mock()
    node.diagnostic_pub = diagnostics
    node.publish_diagnostics()
    statuses = diagnostics.publish.call_args.args[0].status
    assert [status.name for status in statuses] == ["alohamini_camera/forward"]
    assert node.raw_published["forward"] == 0
    assert not node.info_publishers


def test_candidate_default_does_not_publish_camera_info_but_explicit_candidate_fails(
    ros, publisher, tmp_path
):
    path = tmp_path / "intrinsics/forward.yaml"
    path.parent.mkdir()
    document = camera_info()
    document["status"] = "candidate_intrinsics_requires_review"
    path.write_text(yaml.safe_dump(document))
    node = camera(ros, publisher, tmp_path)
    node.publish_frame(parse_camera_message(parts()))
    assert "forward" not in node.info_publishers
    with pytest.raises(ValueError, match="not accepted"):
        camera(ros, publisher, tmp_path, **{"forward.camera_info_url": str(path)})


def test_wrong_optical_frame_is_not_silently_overwritten(ros, publisher, tmp_path):
    path = tmp_path / "wrong.yaml"
    document = camera_info()
    document["frame_id"] = "other_camera_optical"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="optical frame"):
        camera(ros, publisher, tmp_path, **{"forward.camera_info_url": str(path)})


def test_zmq_to_real_ros_messages_preserves_rgb_topics_and_capture_time(ros, publisher, tmp_path):
    path = tmp_path / "intrinsics/forward.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(camera_info()))
    node = camera(ros, publisher, tmp_path, timestamp_mode="host_wall")
    observer = Node("camera_test_observer")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(observer)
    received = {"compressed": [], "raw": [], "info": [], "clock": []}
    for message_type, topic, key in (
        (CompressedImage, "/alohamini/cameras/forward/image_raw/compressed", "compressed"),
        (Image, "/alohamini/cameras/forward/image_raw", "raw"),
        (CameraInfo, "/alohamini/cameras/forward/camera_info", "info"),
        (String, "/alohamini/camera_clock", "clock"),
    ):
        observer.create_subscription(message_type, topic, received[key].append, 2)
    try:
        deadline = time.monotonic() + 3
        while (
            node.raw_publishers["forward"].get_subscription_count() == 0
            and time.monotonic() < deadline
        ):
            executor.spin_once(timeout_sec=0.02)
        assert node.raw_publishers["forward"].get_subscription_count() > 0
        message = parts()
        publisher[0].send_multipart(message)
        while not all(received.values()) and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        assert all(received.values())
        compressed, raw, info = (received[key][0] for key in ("compressed", "raw", "info"))
        assert bytes(compressed.data) == message[2]
        assert raw.encoding == "rgb8" and (raw.width, raw.height, raw.step) == (16, 8, 48)
        assert raw.data[0] > 240 and raw.data[2] < 10
        assert compressed.header == raw.header == info.header
        assert info.header.frame_id == "forward_camera_optical"
        ns = compressed.header.stamp.sec * 1_000_000_000 + compressed.header.stamp.nanosec
        assert ns == json.loads(message[1])["capture_unix_ns"]
        anchor = json.loads(received["clock"][0].data)
        original = json.loads(message[1])
        for key in ("host_session_id", "capture_unix_ns", "capture_monotonic_s"):
            assert anchor[key] == original[key]
    finally:
        executor.shutdown()
        observer.destroy_node()


@pytest.mark.parametrize("selection", [["auto"], ["forward_left", "forward_right", "wrist_right"]])
def test_dual_front_zmq_stream_reaches_distinct_ros_topics_without_intrinsics(
    ros, publisher, tmp_path, selection
):
    node = camera(ros, publisher, tmp_path, camera_names=selection)
    observer = Node("dual_front_observer")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(observer)
    received = {name: [] for name in ("forward_left", "forward_right", "wrist_right")}
    messages = {name: parts(camera=name, sequence=index + 1)
                for index, name in enumerate(received)}
    for name in received:
        observer.create_subscription(
            CompressedImage, f"/alohamini/cameras/{name}/image_raw/compressed",
            received[name].append, 2,
        )
    try:
        deadline = time.monotonic() + 5
        while not all(received.values()) and time.monotonic() < deadline:
            for message in messages.values():
                publisher[0].send_multipart(message)
            executor.spin_once(timeout_sec=0.02)
        assert all(received.values())
        for name in received:
            assert bytes(received[name][0].data) == messages[name][2]
            assert received[name][0].header.frame_id == node.frame_ids[name]
        assert node.frame_ids["forward_left"] != node.frame_ids["forward_right"]
        assert not node.info_publishers
    finally:
        executor.shutdown()
        observer.destroy_node()


def test_realsense_stream_keeps_its_own_optical_frame_and_intrinsics(ros, publisher, tmp_path):
    calibration = tmp_path / "intrinsics"
    calibration.mkdir()
    (calibration / "forward.yaml").write_text(yaml.safe_dump(camera_info()))
    node = camera(ros, publisher, tmp_path)
    assert node.camera_info_documents["forward"] is not None
    assert node.camera_info_documents["forward_d435i"] is None
    assert node.frame_ids["forward_d435i"] == "forward_d435i_camera_optical"
    node.publish_frame(parse_camera_message(parts(camera="forward_d435i")))
    assert node.received["forward_d435i"] == 1
    assert node.received["forward"] == 0


def test_camera_yaml_config_declares_forward_d435i():
    config_path = Path(__file__).resolve().parents[1] / "config/camera.yaml"
    params = yaml.safe_load(config_path.read_text())["alohamini_camera"]["ros__parameters"]
    assert params["forward_d435i"]["namespace"] == "/alohamini/cameras/forward_d435i"
    assert params["forward_d435i"]["frame_id"] == "forward_d435i_camera_optical"


def extrinsic_document():
    return {
        "status": "accepted_hand_eye",
        "mount_link": "front_camera",
        "optical_frame": "forward_camera_optical",
        "T_mount_link_from_camera_optical": {
            "xyz_m": [0.01, 0.02, 0.03],
            "quaternion_xyzw": [0, 0, 0, 1],
        },
    }


def test_extrinsics_preserve_parent_child_translation_and_explicit_quaternion_order(ros, tmp_path):
    path = tmp_path / "forward.yaml"
    document = extrinsic_document()
    path.write_text(yaml.safe_dump(document))
    assert load_extrinsic(path) == (
        "front_camera",
        "forward_camera_optical",
        [0.01, 0.02, 0.03],
        [0, 0, 0, 1],
    )
    transform = document["T_mount_link_from_camera_optical"]
    transform.pop("quaternion_xyzw")
    transform["quaternion_wxyz"] = [1, 0, 0, 0]
    path.write_text(yaml.safe_dump(document))
    assert load_extrinsic(path)[-1] == [0, 0, 0, 1]
    with patch("alohamini_camera.extrinsics_node.StaticTransformBroadcaster") as broadcaster:
        ros(CameraExtrinsicsNode, extrinsics_csv=str(path))
    message = broadcaster.return_value.sendTransform.call_args.args[0][0]
    assert (
        message.header.frame_id == "front_camera"
        and message.child_frame_id == "forward_camera_optical"
    )
    assert message.transform.translation.x == 0.01 and message.transform.rotation.w == 1


@pytest.mark.parametrize(
    "change",
    [
        {"status": "manual_candidate"},
        {"optical_frame": "front_camera"},
        {"T_mount_link_from_camera_optical": {"xyz_m": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 0]}},
    ],
)
def test_invalid_or_unaccepted_extrinsics_are_rejected(tmp_path, change):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({**extrinsic_document(), **change}))
    with pytest.raises(ValueError):
        load_extrinsic(path)


def test_duplicate_tf_children_are_rejected_before_publishing(ros, tmp_path):
    path = tmp_path / "forward.yaml"
    path.write_text(yaml.safe_dump(extrinsic_document()))
    with patch("alohamini_camera.extrinsics_node.StaticTransformBroadcaster") as broadcaster:
        with pytest.raises(ValueError, match="duplicate"):
            ros(CameraExtrinsicsNode, extrinsics_csv=f"{path},{path}")
        broadcaster.return_value.sendTransform.assert_not_called()


def test_extrinsics_node_resolves_camera_name_relative_path_and_validates_matrix(ros, tmp_path):
    ext_dir = tmp_path / "extrinsics"
    ext_dir.mkdir()
    (ext_dir / "forward.yaml").write_text(yaml.safe_dump(extrinsic_document()))
    d435i_dir = ext_dir / "forward_d435i"
    d435i_dir.mkdir()
    d435i_doc = {
        **extrinsic_document(),
        "camera_name": "forward_d435i",
        "optical_frame": "forward_d435i_camera_optical",
    }
    (d435i_dir / "12345.yaml").write_text(yaml.safe_dump(d435i_doc))

    with patch("alohamini_camera.extrinsics_node.StaticTransformBroadcaster") as broadcaster:
        ros(
            CameraExtrinsicsNode,
            calibration_dir=str(tmp_path),
            extrinsics_csv="forward,forward_d435i/12345.yaml",
        )
    published = broadcaster.return_value.sendTransform.call_args.args[0]
    assert [m.child_frame_id for m in published] == [
        "forward_camera_optical",
        "forward_d435i_camera_optical",
    ]

    with patch("alohamini_camera.extrinsics_node.StaticTransformBroadcaster"):
        with pytest.raises(FileNotFoundError):
            ros(CameraExtrinsicsNode, calibration_dir=str(tmp_path), extrinsics_csv="missing_cam")
        with pytest.raises(ValueError, match="escapes"):
            ros(
                CameraExtrinsicsNode,
                calibration_dir=str(tmp_path),
                extrinsics_csv="../escape.yaml",
            )
        outside = tmp_path / "outside.yaml"
        outside.write_text(yaml.safe_dump(extrinsic_document()))
        (ext_dir / "linked.yaml").symlink_to(outside)
        with pytest.raises(ValueError, match="escapes"):
            ros(
                CameraExtrinsicsNode,
                calibration_dir=str(tmp_path),
                extrinsics_csv="linked",
            )

    # Inconsistent matrix inside T_mount_link_from_camera_optical must be rejected.
    bad_matrix_doc = extrinsic_document()
    bad_matrix_doc["T_mount_link_from_camera_optical"]["matrix"] = [
        [1.0, 0.0, 0.0, 0.99],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    bad_path = tmp_path / "bad_matrix.yaml"
    bad_path.write_text(yaml.safe_dump(bad_matrix_doc))
    with pytest.raises(ValueError, match="disagree"):
        load_extrinsic(bad_path)


def test_camera_and_extrinsics_nodes_fallback_to_bundled_model_defaults(
    ros, publisher, tmp_path, monkeypatch
):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    ws_cameras = tmp_path / "calibration" / "cameras"

    # Default workspace with no local files falls back automatically under use_model_defaults='auto'.
    node = ros(
        AlohaMiniCameraNode,
        host="127.0.0.1",
        port=publisher[1],
        calibration_dir=str(ws_cameras),
    )
    for cam in ("forward", "chest", "backward", "wrist_left", "wrist_right"):
        assert node.camera_info_documents[cam] is not None
        assert node.camera_info_documents[cam]["status"] == "accepted_model_default"
        assert cam in node.info_publishers
    assert node.camera_info_documents["forward_d435i"] is None

    with patch("alohamini_camera.extrinsics_node.StaticTransformBroadcaster") as broadcaster:
        ros(
            CameraExtrinsicsNode,
            calibration_dir=str(ws_cameras),
            extrinsics_csv="forward,chest,wrist_left,wrist_right",
        )
    published = broadcaster.return_value.sendTransform.call_args.args[0]
    assert [m.child_frame_id for m in published] == [
        "forward_camera_optical",
        "chest_camera_optical",
        "left_camera_optical",
        "right_camera_optical",
    ]

    # A local candidate file in workspace is NOT bypassed by bundled defaults.
    intr_dir = ws_cameras / "intrinsics"
    intr_dir.mkdir(parents=True)
    cand = camera_info()
    cand["status"] = "candidate_intrinsics_requires_review"
    (intr_dir / "forward.yaml").write_text(yaml.safe_dump(cand))
    node_cand = ros(
        AlohaMiniCameraNode,
        host="127.0.0.1",
        port=publisher[1],
        calibration_dir=str(ws_cameras),
    )
    assert node_cand.camera_info_documents["forward"] is None
    assert "forward" not in node_cand.info_publishers
    assert node_cand.camera_info_documents["chest"]["status"] == "accepted_model_default"

    # Explicit use_model_defaults='false' and boolean False disable bundled fallback.
    for val in ("false", False):
        node_off = ros(
            AlohaMiniCameraNode,
            host="127.0.0.1",
            port=publisher[1],
            calibration_dir=str(ws_cameras),
            use_model_defaults=val,
        )
        assert not node_off.info_publishers

    # Single-component '<camera>.yaml' entries also fall back cleanly (matching docs/ros2.md).
    with patch("alohamini_camera.extrinsics_node.StaticTransformBroadcaster") as broadcaster:
        ros(
            CameraExtrinsicsNode,
            calibration_dir=str(ws_cameras),
            extrinsics_csv="forward.yaml,wrist_right.yaml",
        )
    published_yaml = broadcaster.return_value.sendTransform.call_args.args[0]
    assert [m.child_frame_id for m in published_yaml] == [
        "forward_camera_optical",
        "right_camera_optical",
    ]

    # Extrinsics node rejects invalid robot_model and respects use_model_defaults=False.
    with patch("alohamini_camera.extrinsics_node.StaticTransformBroadcaster"):
        with pytest.raises(ValueError):
            ros(
                CameraExtrinsicsNode,
                calibration_dir=str(ws_cameras),
                robot_model="bogus_model",
                extrinsics_csv="forward",
            )
        with pytest.raises(FileNotFoundError):
            ros(
                CameraExtrinsicsNode,
                calibration_dir=str(ws_cameras),
                use_model_defaults=False,
                extrinsics_csv="forward",
            )


@pytest.mark.parametrize("defaults_arg", ["false", "true"])
def test_camera_launch_accepts_boolean_string_use_model_defaults(
    publisher, tmp_path, monkeypatch, defaults_arg
):
    from ament_index_python.packages import get_package_share_directory
    from launch import LaunchDescription, LaunchService
    from launch.actions import (
        EmitEvent,
        IncludeLaunchDescription,
        RegisterEventHandler,
        TimerAction,
    )
    from launch.event_handlers import OnProcessExit
    from launch.events import Shutdown
    from launch.launch_description_sources import PythonLaunchDescriptionSource

    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.setenv("ROS_DOMAIN_ID", "83")
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path / "logs"))
    entry = Path(get_package_share_directory("alohamini_camera")) / "launch/camera.launch.py"
    exits = []
    service = LaunchService()
    service.include_launch_description(
        LaunchDescription(
            [
                RegisterEventHandler(
                    OnProcessExit(on_exit=lambda event, context: exits.append(event.returncode))
                ),
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(str(entry)),
                    launch_arguments={
                        "host": "127.0.0.1",
                        "port": str(publisher[1]),
                        "cameras": "[forward]",
                        "calibration_dir": str(tmp_path),
                        "use_model_defaults": defaults_arg,
                        "enable_extrinsics": "true" if defaults_arg == "true" else "false",
                        "extrinsics": "forward" if defaults_arg == "true" else "",
                    }.items(),
                ),
                TimerAction(
                    period=1.0, actions=[EmitEvent(event=Shutdown(reason="test complete"))]
                ),
            ]
        )
    )
    assert service.run() == 0
    assert exits and all(code == 0 for code in exits)

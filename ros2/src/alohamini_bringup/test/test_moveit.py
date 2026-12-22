import os
import signal
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from alohamini_validation.validate_moveit import (
    Validator,
    check_collision_states,
    matrix_to_quaternion,
    model_context,
)
from alohamini_validation.validate_target import _arm_coordinates, plan_target
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, PlanningSceneComponents
from moveit_msgs.srv import GetMotionPlan, GetPlanningScene, GetPositionFK, GetPositionIK
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from test_hardware import host as host
from test_hardware import ros as ros
from test_trajectory import robot as robot
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from alohamini.model import get_robot_model


@pytest.mark.parametrize(
    "description,semantic,root,virtual_base",
    [
        ("collision", "semantic", "base_link", False),
        ("planning", "semantic_planning", "root", True),
    ],
)
def test_validator_uses_served_model_joints_and_keeps_the_lift_reference(
    description, semantic, root, virtual_base
):
    model = get_robot_model("alohamini2pro")
    frame, state, actual_semantic = model_context(
        model.description_xml(description), model.description_xml(semantic)
    )
    assert frame == root
    assert actual_semantic.tag == "robot"
    active = {
        joint.attrib["name"]
        for joint in ET.fromstring(model.description_xml(description)).findall("joint")
        if joint.attrib["type"] != "fixed" and joint.find("mimic") is None
    }
    request = GetPositionFK.Request()
    context = SimpleNamespace(default_state=state)
    Validator.fill_state(context, request.robot_state, {"left_shoulder_pan": 0.1})
    positions = dict(
        zip(
            request.robot_state.joint_state.name,
            request.robot_state.joint_state.position,
            strict=True,
        )
    )
    assert positions.keys() == active
    assert positions["vertical_move"] == 0.5
    assert positions["left_shoulder_pan"] == 0.1
    assert ("root_x_axis_joint" in positions) is virtual_base
    with pytest.raises(ValueError, match="absent from the served MoveIt model"):
        Validator.fill_state(context, request.robot_state, {"unknown_joint": 0.0})


def test_target_validation_rejects_a_centered_lift_on_a_stale_moveit_node():
    description = get_robot_model("alohamini2pro").description_tree("collision")
    description.find("joint[@name='vertical_move']/limit").attrib.update(lower="-0.3", upper="0.3")
    node = SimpleNamespace(description_xml=ET.tostring(description))
    sample = dict(robot_model="alohamini2pro", height_m=0.1, minimum_m=0, maximum_m=0.6, age_s=0)
    with pytest.raises(ValueError, match="MoveIt lift coordinates"):
        _arm_coordinates(node, "right_Base", [0, 0, 0], sample)


def test_offline_rviz_targets_only_offline_move_group():
    package = Path(get_package_share_directory("alohamini_moveit_config"))
    config = yaml.safe_load((package / "config/plan_only.rviz").read_text())
    planning = next(
        display
        for display in config["Visualization Manager"]["Displays"]
        if display["Class"] == "moveit_rviz_plugin/MotionPlanning"
    )
    assert planning["Move Group Namespace"] == "/alohamini_plan_only"
    # This is a node-local parameter, also used to construct a node name.
    assert planning["Robot Description"] == "robot_description"
    assert planning["Planning Scene Topic"].startswith("/alohamini_plan_only/")


def test_moveit_executes_through_the_native_host_bridge(robot, tmp_path):
    node, _, state, until = robot
    client = ActionClient(node, ExecuteTrajectory, "/execute_trajectory")
    state_client = node.create_client(GetPlanningScene, "/get_planning_scene")
    log_path = tmp_path / "moveit_execution.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [
                "ros2",
                "launch",
                "alohamini_moveit_config",
                "move_group.launch.py",
                "use_rviz:=false",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            until(client.server_is_ready, timeout=15)
            validator = Validator(namespace="/")
            try:
                assert validator.root_frame == "base_link"
                assert "root_x_axis_joint" not in validator.default_state
                seed = [0.0, -1.571, 1.571, 0.0, 0.0, 0.0]
                for side in ("left", "right"):
                    base, tcp = validator.fk_in_model(side, seed)
                    validator.default_state["vertical_move"] = 0.4
                    lower_base, lower_tcp = validator.fk_in_model(side, seed)
                    np.testing.assert_allclose(
                        lower_base[:3, 3] - base[:3, 3], [0, 0, -0.1], atol=1e-12
                    )
                    np.testing.assert_allclose(
                        lower_tcp[:3, 3] - tcp[:3, 3], [0, 0, -0.1], atol=1e-12
                    )
                    validator.default_state["vertical_move"] = 0.5
                    target = validator.fk(side, seed)
                    recovered = validator.ik(side, target, seed)
                    np.testing.assert_allclose(validator.fk(side, recovered), target, atol=1e-4)
                baseline_path = Path(get_package_share_directory("alohamini_validation"))
                baseline = yaml.safe_load(
                    (baseline_path / "config/collision_baseline.yaml").read_text()
                )
                assert set(check_collision_states(validator, baseline)) == set(
                    baseline["state_validity"]
                )
            finally:
                validator.destroy_node()
            for resource, target in (
                ("left_arm", 0.1),
                ("right_arm", 0.1),
                ("lift", 0.31),
                ("left_gripper", -0.1),
                ("right_gripper", -0.1),
            ):
                goal = ExecuteTrajectory.Goal()
                joints = node.commands.resources[resource].joints
                # Validation above spins a separate node. Resume the bridge's
                # executor and wait for MoveIt's state monitor to catch up.
                until(state_client.service_is_ready)
                deadline = time.monotonic() + 5
                while True:
                    observed = node.observation_count
                    until(lambda observed=observed: node.observation_count > observed)
                    query = GetPlanningScene.Request()
                    query.components.components = PlanningSceneComponents.ROBOT_STATE
                    current = state_client.call_async(query)
                    until(current.done)
                    state_message = current.result().scene.robot_state.joint_state
                    reported = dict(zip(state_message.name, state_message.position, strict=True))
                    if all(
                        joint in reported
                        and abs(reported[joint] - node.commands.positions[joint]) < 0.001
                        for joint in joints
                    ):
                        break
                    assert time.monotonic() < deadline, "MoveIt state monitor did not catch up"
                start = [reported[joint] for joint in joints]
                end = [target, *start[1:]]
                goal.trajectory.joint_trajectory.joint_names = list(joints)
                goal.trajectory.joint_trajectory.points = [
                    JointTrajectoryPoint(positions=start, time_from_start=Duration()),
                    JointTrajectoryPoint(
                        positions=end,
                        time_from_start=Duration(nanosec=100_000_000),
                    ),
                ]
                request = client.send_goal_async(goal)
                until(request.done)
                handle = request.result()
                assert handle.accepted, log_path.read_text()
                result = handle.get_result_async()
                until(result.done, timeout=10)
                assert result.result().status == GoalStatus.STATUS_SUCCEEDED, log_path.read_text()
                assert result.result().result.error_code.val == MoveItErrorCodes.SUCCESS
                assert node.commands.positions[joints[0]] == pytest.approx(target, abs=0.03)
            assert state["commands"]
            assert len({command["_command"]["client_id"] for command in state["commands"]}) == 1
        finally:
            client.destroy()
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)
                pytest.fail(log_path.read_text())
    assert process.returncode == 0, log_path.read_text()


@pytest.mark.parametrize("joycon_preview", [False, True])
def test_offline_moveit_plans_without_publishing_hardware_state(ros, tmp_path, joycon_preview):
    node = Node("moveit_migration_test")
    preview_tf = Buffer()
    # Only the listener uses the preview namespace; the global leak probes stay on /tf.
    listener_node = Node("preview_tf_observer", cli_args=[
        "--ros-args", "-r", "/tf:=/alohamini_plan_only/tf",
        "-r", "/tf_static:=/alohamini_plan_only/tf_static",
    ])
    listener = TransformListener(preview_tf, listener_node)
    states, hardware_states, hardware_tf = [], [], []
    node.create_subscription(JointState, "/alohamini_plan_only/joint_states", states.append, 10)
    node.create_subscription(JointState, "/joint_states", hardware_states.append, 10)
    node.create_subscription(TFMessage, "/tf", hardware_tf.append, 10)
    planner = node.create_client(GetMotionPlan, "/alohamini_plan_only/plan_kinematic_path")
    parameters = node.create_client(GetParameters, "/alohamini_plan_only/move_group/get_parameters")
    fk = node.create_client(GetPositionFK, "/alohamini_plan_only/compute_fk")
    ik = node.create_client(GetPositionIK, "/alohamini_plan_only/compute_ik")
    log_path = tmp_path / "moveit.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [
                "ros2",
                "launch",
                "alohamini_joycon_teleop",
                "preview.launch.py",
                "use_rviz:=false",
                "start_native_reader:=false",
            ]
            if joycon_preview
            else [
                "ros2",
                "launch",
                "alohamini_moveit_config",
                "plan_only.launch.py",
                "use_rviz:=false",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        def until(predicate):
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and process.poll() is None:
                if predicate():
                    return
                rclpy.spin_once(node, timeout_sec=0.02)
                rclpy.spin_once(listener_node, timeout_sec=0.01)
            pytest.fail(log_path.read_text())

        try:
            until(lambda: states and planner.service_is_ready() and parameters.service_is_ready())
            setting = parameters.call_async(
                GetParameters.Request(names=["allow_trajectory_execution"])
            )
            until(setting.done)
            assert setting.result().values[0].bool_value is False
            state = states[-1]
            assert not any(name.startswith("root_") for name in state.name)
            frame = "preview_world" if joycon_preview else "base_link"
            until(lambda: preview_tf.can_transform(frame, "left_tcp", rclpy.time.Time()))
            until(lambda: fk.service_is_ready() and ik.service_is_ready())
            fk_request = GetPositionFK.Request()
            fk_request.header.frame_id = "base_link"
            fk_request.fk_link_names = ["left_tcp"]
            fk_request.robot_state.joint_state = state
            fk_result = fk.call_async(fk_request)
            until(fk_result.done)
            assert fk_result.result().error_code.val == MoveItErrorCodes.SUCCESS
            ik_request = GetPositionIK.Request()
            ik_request.ik_request.group_name = "left_arm"
            ik_request.ik_request.ik_link_name = "left_tcp"
            ik_request.ik_request.pose_stamped = fk_result.result().pose_stamped[0]
            ik_request.ik_request.robot_state.joint_state = state
            ik_request.ik_request.avoid_collisions = True
            ik_request.ik_request.timeout.sec = 1
            ik_result = ik.call_async(ik_request)
            until(ik_result.done)
            assert ik_result.result().error_code.val == MoveItErrorCodes.SUCCESS
            request = GetMotionPlan.Request()
            request.motion_plan_request.group_name = "left_arm"
            request.motion_plan_request.num_planning_attempts = 1
            request.motion_plan_request.allowed_planning_time = 3.0
            request.motion_plan_request.max_velocity_scaling_factor = 0.1
            request.motion_plan_request.max_acceleration_scaling_factor = 0.1
            request.motion_plan_request.start_state.joint_state = state
            positions = dict(zip(state.name, state.position, strict=True))
            constraint = Constraints()
            for joint in (
                "shoulder_pan",
                "shoulder_lift",
                "elbow_flex",
                "wrist_flex",
                "wrist_yaw_joint",
                "wrist_roll",
            ):
                name = f"left_{joint}"
                constraint.joint_constraints.append(
                    JointConstraint(
                        joint_name=name,
                        position=positions[name],
                        tolerance_above=0.001,
                        tolerance_below=0.001,
                        weight=1.0,
                    )
                )
            request.motion_plan_request.goal_constraints = [constraint]
            result = planner.call_async(request)
            until(result.done)
            response = result.result().motion_plan_response
            assert response.error_code.val == MoveItErrorCodes.SUCCESS, log_path.read_text()
            assert response.trajectory.joint_trajectory.points
            if not joycon_preview:
                validator = Validator()
                try:
                    q = [0.12, -1.4, 1.45, 0.05, 0.1, 0.05]
                    goal = validator.fk("right", q)
                    _, in_base = validator.fk_in_model("right", q)
                    lift = dict(robot_model="alohamini2pro", height_m=0.5, minimum_m=0.1,
                                maximum_m=0.55, age_s=0.012)
                    point = in_base[:3, 3].tolist()
                    lower, _, _ = _arm_coordinates(
                        validator, "right_Base", point, {**lift, "height_m": 0.4}
                    )
                    assert lower == pytest.approx(goal[:3, 3] + [0, 0, 0.1])
                    sample = {
                        "frame_id": "base_link", "camera_name": "forward_d435i", "lift": lift,
                        "camera_serial": "test", "sequence": 1, "host_session_id": "test",
                        "class_id": 1, "timestamp": time.time(), "confidence": 0.9,
                        "x": point[0], "y": point[1], "z": point[2],
                    }
                    report = plan_target(
                        validator, validator.create_client(GetMotionPlan, "plan_kinematic_path"),
                        sample, arm="right", camera="forward_d435i", serial="test", class_id=1,
                        quaternion=matrix_to_quaternion(goal), offset=[0., 0., 0.],
                    )
                    assert report["points"] > 1 and report["executed"] is False
                    assert report["target_xyz_m"] == pytest.approx(goal[:3, 3])
                    assert report["vertical_move_m"] == pytest.approx(0.5)
                finally:
                    validator.destroy_node()
            for executable in ("validate_moveit", "validate_tf"):
                validation = subprocess.run(
                    ["ros2", "run", "alohamini_validation", executable],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                assert validation.returncode == 0, validation.stdout + validation.stderr
                assert "[PASS]" in validation.stdout
            assert not hardware_states and not hardware_tf
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)
                pytest.fail(f"MoveIt launch did not stop: {log_path.read_text()}")
            finally:
                listener.unregister()
                listener_node.destroy_node()
                node.destroy_node()
    assert process.returncode == 0, log_path.read_text()


def test_validate_target_projects_one_tick_homed_lift_for_moveit_start_state():
    model = get_robot_model("alohamini2pro")
    node = SimpleNamespace(description_xml=model.description_xml("collision"))
    one_tick_m = -0.131 / 4096
    sample = dict(
        robot_model="alohamini2pro",
        height_m=one_tick_m,
        minimum_m=0.0,
        maximum_m=0.6,
        age_s=0.01,
    )
    xyz_at_bounce, raw_position, planning_position = _arm_coordinates(
        node, "right_Base", [0.4, 0.0, 0.5], sample
    )
    xyz_at_zero, zero_raw, _ = _arm_coordinates(
        node, "right_Base", [0.4, 0.0, 0.5], {**sample, "height_m": 0.0}
    )
    assert raw_position == pytest.approx(one_tick_m)
    assert zero_raw == 0.0
    assert planning_position == 0.0
    assert xyz_at_bounce[2] == pytest.approx(xyz_at_zero[2] - one_tick_m, abs=1e-7)
    with pytest.raises(ValueError, match="physical range"):
        _arm_coordinates(node, "right_Base", [0.4, 0.0, 0.5], {**sample, "height_m": -0.01})

"""Validate one calibrated detection against the isolated, nonexecuting MoveIt graph."""

import argparse
import json
import math
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
import zmq
from geometry_msgs.msg import Pose
from moveit_msgs.msg import Constraints, MoveItErrorCodes, OrientationConstraint, PositionConstraint
from moveit_msgs.srv import GetMotionPlan
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from shape_msgs.msg import SolidPrimitive

from alohamini.calibration.lift import LiftCalibration
from alohamini.model.joint_spec import ModelJointSpecification
from alohamini.perception.rgbd import LiftSample
from alohamini.perception.target import TARGET_ENDPOINT, target_position

from .validate_assets import UrdfKinematics
from .validate_moveit import ARM_SUFFIXES, Validator, orientation_error, pose_matrix


def _receive(class_id):
    with zmq.Context() as context, context.socket(zmq.SUB) as sub:
        sub.linger = 0
        sub.maxmsgsize = 8192
        sub.rcvhwm = 4
        sub.subscribe(b"")
        sub.connect(TARGET_ENDPOINT)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if sub.poll(100):
                message = sub.recv_json()
                if isinstance(message, dict) and message.get("class_id") == class_id:
                    return message
    raise TimeoutError("No matching local detection in 10 seconds")


def _arm_coordinates(node, frame, xyz, lift):
    """Use the served robot model at the measured lift position of the camera frame."""
    sample = LiftSample.from_dict(lift)
    description = ET.fromstring(node.description_xml)
    spec = ModelJointSpecification.from_model(sample.robot_model)
    if description.get("name") != spec.geometry_model.description_tree("collision").get("name"):
        raise ValueError("Camera Host and MoveIt use different robot geometry")
    joint = spec.joints["vertical_move"]
    limits = description.find("joint[@name='vertical_move']/limit")
    if limits is None or (float(limits.get("lower")), float(limits.get("upper"))) != (
        joint.lower, joint.upper
    ):
        raise ValueError("MoveIt lift coordinates differ from the current model")
    conversion = LiftCalibration.from_joint(joint, sample.minimum_m, sample.maximum_m)
    position = conversion.height_to_position(sample.height_m)
    planning_position = joint.project_feedback(position)
    base_from_arm = UrdfKinematics(description).fk("base_link", frame, {"vertical_move": position})
    return np.linalg.solve(base_from_arm, [*xyz, 1.0])[:3], position, planning_position


def plan_target(node, planner, message, *, arm, camera, serial, class_id, quaternion, offset):
    """Plan a TCP pose in the arm base frame. No controller or execution client is created."""
    frame = f"{arm}_Base"
    if not np.isfinite(offset).all() or not math.isclose(
        np.linalg.norm(quaternion), 1, abs_tol=1e-5
    ):
        raise ValueError("Expected a finite offset and unit TCP quaternion (xyzw)")
    fixed = isinstance(message, dict) and message.get("frame_id") == "base_link"
    xyz = target_position(
        message,
        frame="base_link" if fixed else frame,
        camera=camera,
        serial=serial,
        class_id=class_id,
        now=time.time(),
    )
    if fixed:
        xyz, lift_position, planning_lift_position = _arm_coordinates(
            node, frame, xyz, message.get("lift")
        )
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = map(float, np.add(xyz, offset))
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(
        float, quaternion
    )
    position = PositionConstraint()
    orientation = OrientationConstraint()
    for constraint in (position, orientation):
        constraint.link_name = f"{arm}_tcp"
        constraint.header.frame_id = frame
        constraint.weight = 1.0
    position.constraint_region.primitives = [
        SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.002])
    ]
    position.constraint_region.primitive_poses = [pose]
    orientation.orientation = pose.orientation
    orientation.absolute_x_axis_tolerance = 0.01
    orientation.absolute_y_axis_tolerance = 0.01
    orientation.absolute_z_axis_tolerance = 0.01
    request = GetMotionPlan.Request()
    goal = request.motion_plan_request
    goal.group_name = f"{arm}_arm"
    goal.start_state.is_diff = True
    if fixed:
        goal.start_state.joint_state.name = ["vertical_move"]
        goal.start_state.joint_state.position = [planning_lift_position]
    goal.goal_constraints = [
        Constraints(position_constraints=[position], orientation_constraints=[orientation])
    ]
    goal.allowed_planning_time = 3.0
    goal.num_planning_attempts = 1
    goal.max_velocity_scaling_factor = goal.max_acceleration_scaling_factor = 0.1
    response = node.call(planner, request).motion_plan_response
    trajectory = response.trajectory.joint_trajectory
    if response.error_code.val != MoveItErrorCodes.SUCCESS or not trajectory.points:
        raise RuntimeError(f"MoveIt planning failed with code {response.error_code.val}")
    end = dict(zip(trajectory.joint_names, trajectory.points[-1].positions, strict=True))
    actual = node.fk(arm, [end[f"{arm}_{name}"] for name in ARM_SUFFIXES])
    desired = pose_matrix(pose)
    error_m = float(np.linalg.norm(actual[:3, 3] - desired[:3, 3]))
    error_rad = orientation_error(actual, desired)
    if not (error_m <= 0.003 and error_rad <= 0.02):
        raise RuntimeError(f"TCP endpoint mismatch ({error_m:.5f} m, {error_rad:.5f} rad)")
    return {
        "frame_id": frame,
        "target_xyz_m": list(map(float, xyz)),
        **({"vertical_move_m": lift_position} if fixed else {}),
        "link": position.link_name,
        "points": len(trajectory.points),
        "position_error_m": error_m,
        "orientation_error_rad": error_rad,
        "executed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["left", "right"], required=True)
    parser.add_argument("--camera", default="forward_d435i")
    parser.add_argument("--serial", required=True)
    parser.add_argument("--class-id", type=int, required=True)
    parser.add_argument("--orientation-xyzw", nargs=4, type=float, required=True)
    parser.add_argument("--offset-m", nargs=3, type=float, default=[0.0, 0.0, 0.0])
    args = parser.parse_args()
    rclpy.init(args=[])
    node = None
    try:
        node = Validator()
        flag = node.call(
            node.parameters_client, GetParameters.Request(names=["allow_trajectory_execution"])
        ).values[0]
        if flag.type != ParameterType.PARAMETER_BOOL or flag.bool_value:
            raise RuntimeError("Expected a plan-only MoveIt instance")
        planner = node.create_client(GetMotionPlan, "plan_kinematic_path")
        if not planner.wait_for_service(timeout_sec=5):
            raise RuntimeError("MoveIt planning service unavailable")
        message = _receive(args.class_id)
        result = plan_target(
            node,
            planner,
            message,
            arm=args.arm,
            camera=args.camera,
            serial=args.serial,
            class_id=args.class_id,
            quaternion=args.orientation_xyzw,
            offset=args.offset_m,
        )
        print(json.dumps(result))
    except (RuntimeError, OSError, ValueError, zmq.ZMQError) as exc:
        parser.exit(1, f"validate_target: {exc}\n")
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()

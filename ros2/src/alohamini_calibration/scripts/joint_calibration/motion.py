"""One local, confirmed MoveIt plan at a time. No public controller endpoints."""

import time
from dataclasses import dataclass

import numpy as np
from moveit_msgs.msg import Constraints, DisplayTrajectory, JointConstraint, MoveItErrorCodes
from moveit_msgs.srv import GetMotionPlan

from alohamini.model.joint_spec import ModelJointSpecification
from alohamini.runtime.joint_trajectory import TerminalState, TrajectorySample

from .solver import ARM


@dataclass(frozen=True)
class Plan:
    start: dict
    points: tuple
    expires: float

    def check_start(self, positions):
        if time.monotonic() >= self.expires:
            raise ValueError("Plan expired. Replan.")
        for name, start in self.start.items():
            tolerance = 0.001 if name == "vertical_move" else 0.015
            if not abs(positions[name] - start) <= tolerance:
                raise ValueError("Robot moved. Replan.")


def _planning_start(start, model):
    if model is None:
        return dict(start)
    spec = ModelJointSpecification.from_model(model.robot_model)
    return {
        name: spec.joints[name].project_feedback(value) if name in spec.joints else value
        for name, value in start.items()
    }


def request_plan(start, target, *, model=None):
    projected = _planning_start(start, model)
    request = GetMotionPlan.Request()
    motion = request.motion_plan_request
    motion.group_name = "right_arm"
    motion.start_state.is_diff = True
    motion.start_state.joint_state.name = list(projected)
    motion.start_state.joint_state.position = list(projected.values())
    motion.allowed_planning_time = 3.0
    motion.num_planning_attempts = 1
    motion.max_velocity_scaling_factor = 0.25
    motion.max_acceleration_scaling_factor = 0.25
    goal = Constraints()
    for name, value in zip(ARM, target, strict=True):
        goal.joint_constraints.append(
            JointConstraint(
                joint_name=name,
                position=float(value),
                tolerance_above=0.001,
                tolerance_below=0.001,
                weight=1.0,
            )
        )
    motion.goal_constraints = [goal]
    return request


def checked_plan(response, start, target, model):
    if response.error_code.val != MoveItErrorCodes.SUCCESS or response.group_name != "right_arm":
        raise ValueError("MoveIt rejected this pose.")
    trajectory = response.trajectory
    path = trajectory.joint_trajectory
    if (
        trajectory.multi_dof_joint_trajectory.points
        or tuple(path.joint_names) != ARM
        or not 2 <= len(path.points) <= 2000
    ):
        raise ValueError("Expected one complete right-arm path.")
    values = np.array([point.positions for point in path.points], dtype=float)
    times = np.array([p.time_from_start.sec + p.time_from_start.nanosec / 1e9 for p in path.points])
    projected = _planning_start(start, model)
    initial = np.array([projected[n] for n in ARM])
    if (
        values.shape != (len(times), len(ARM))
        or not np.isfinite(values).all()
        or times[0] != 0
        or not 0.1 <= times[-1] <= 20
        or np.any(np.diff(times) <= 0)
        or np.max(np.abs(values[0] - initial)) > 0.01
        or np.max(np.abs(values[-1] - target)) > 0.003
    ):
        raise ValueError("Invalid timing, start or target.")
    # Reject long planning detours, jumps or a fast path even if within URDF limits.
    step = np.abs(np.diff(values, axis=0))
    if (
        np.max(step / np.diff(times)[:, None]) > 0.35
        or step.max() > 0.08
        or np.any(step.sum(axis=0) > np.abs(initial - target) + 0.10)
    ):
        raise ValueError("MoveIt path too fast or indirect.")
    points = []
    for t, row in zip(times, values, strict=True):
        positions = dict(zip(ARM, row.tolist(), strict=True))
        for name, value in positions.items():
            model.joints[name].check_position(value)
        points.append(TrajectorySample(float(t), positions))
    return Plan(start.copy(), tuple(points), time.monotonic() + 30.0)


class Planner:
    def __init__(self, node):
        self.client = node.create_client(GetMotionPlan, "/plan_kinematic_path")
        # MoveIt also publishes its own raw plan. Show only the checked path here.
        self.preview = node.create_publisher(
            DisplayTrajectory, "/alohamini_calibration/validated_path", 1
        )

    def plan(self, model, start, target, poll):
        for name, value in zip(ARM, target, strict=True):
            model.joints[name].check_position(value)
        if not self.client.service_is_ready() or not self.preview.get_subscription_count():
            raise ValueError("Wait for MoveIt and RViz.")
        future = self.client.call_async(request_plan(start, target, model=model))
        deadline = time.monotonic() + 6
        while not future.done():
            poll()
            if time.monotonic() > deadline:
                future.cancel()
                raise ValueError("Planning timed out.")
        result = future.result().motion_plan_response
        plan = checked_plan(result, start, target, model)
        self.preview.publish(
            DisplayTrajectory(
                model_id=model.tree.attrib["name"],
                trajectory_start=result.trajectory_start,
                trajectory=[result.trajectory],
            )
        )
        return plan


def execute_confirmed(commands, plan, poll):
    """poll returns the current measured positions, or raises on cancellation/fault."""
    plan.check_start(poll())
    enabled, message = commands.enable()
    if not enabled:
        raise RuntimeError(message)
    try:
        # Wait for feedback after the command connection handshake. A delayed
        # connection must never skip the start of the trajectory.
        plan.check_start(poll(fresh=True))
        epoch = commands.input_epoch
        goal = commands.start_goal("right_arm", ARM, plan.points, epoch)
        deadline = time.monotonic() + plan.points[-1].time_from_start + 2.0
        while True:
            poll()
            event, _, _ = commands.goal_status("right_arm", goal)
            if event is not None:
                if event.state != TerminalState.SUCCEEDED:
                    raise RuntimeError(event.message)
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Arm motion timed out.")
    finally:
        commands.disable()
    deadline = time.monotonic() + 2.0
    while commands.status()[1]:
        poll()
        if time.monotonic() > deadline:
            raise TimeoutError("Host stop not confirmed.")
    if commands.diagnostics()["command_fault"]:
        raise RuntimeError("Host did not confirm a clean stop.")

"""Reusable Host control lease and whole-body motion execution primitives."""

import time
from dataclasses import asdict

import numpy as np

from alohamini._validation import finite_number
from alohamini.apps.replay import ReplayGuard
from alohamini.apps.teleoperation import stop_owned_robot
from alohamini.calibration.lift import project_lift_feedback
from alohamini.client import control_feedback_valid
from alohamini.protocol import IDLE_LEASE

from .control_defaults import (
    ARM_GOAL_TOLERANCE_RAD,
    ARM_TRACKING_ERROR_RAD,
    COMMAND_CONFIRM_TIMEOUT_S,
    CONTROL_PERIOD_S,
    GOAL_TIME_TOLERANCE_S,
    IDLE_ACK_TIMEOUT_S,
    LIFT_GOAL_TOLERANCE_MM,
    LIFT_SPEED_M_S,
    MAX_BASE_THETA_DEG_S,
    MAX_BASE_XY_M_S,
    MAX_JOINT_STEP_RAD,
    MAX_JOINT_VELOCITY_RAD_S,
    MAX_TCP_LINEAR_VELOCITY_M_S,
    MAX_TCP_STEP_M,
    POLICY_MAX_BASE_THETA_DEG_S,
    POLICY_MAX_BASE_XY_M_S,
)
from .joint_trajectory import TerminalState, TrajectoryResource, TrajectorySample

LIFT_HEIGHT_FIELD = "lift_axis.height_mm"
LIFT_STOP_FIELD = "lift_axis.stop"
BASE_VELOCITY_FIELDS = ("x.vel", "y.vel", "theta.vel")


class HostControlSession:
    """Validate actual and requested poses on every Host command path."""

    def __init__(
        self,
        client,
        robot_model,
        *,
        read_feedback,
        fields,
        bounds_wire,
        space,
        spec,
        tcp_positions,
        lift_bounds_mm=None,
        operation="motion",
        ensure_writable=None,
        monotonic=None,
        sleep=None,
    ):
        if ensure_writable is not None:
            ensure_writable()
        self.client = client
        self.client_id = client.client_id
        self.robot_model = robot_model
        self._read_feedback = read_feedback
        self._fields = fields
        self._bounds_wire = bounds_wire
        self._space = space
        self._spec = spec
        self._tcp_positions = tcp_positions
        self._lift_bounds_mm = lift_bounds_mm
        self._monotonic = monotonic
        self._sleep = sleep
        self.identity = None
        self.guard = ReplayGuard(client, robot_model, operation=operation)

    def _now(self):
        return time.monotonic() if self._monotonic is None else self._monotonic()

    def _wait(self, duration_s):
        if self._sleep is None:
            time.sleep(duration_s)
        else:
            self._sleep(duration_s)

    def __enter__(self):
        self.refresh()
        return self

    def refresh(self, **kwargs):
        snapshot = self.client.refresh(**kwargs)
        self.guard.check(snapshot)
        self.q = self._read_feedback(snapshot)
        self.snapshot = snapshot
        return snapshot

    read = refresh

    def send_command(self, targets, *, based_on):
        self.guard.check(based_on)
        if not control_feedback_valid(self.snapshot):
            raise RuntimeError("Stale command feedback")
        if targets != {IDLE_LEASE: 1}:
            self._check(targets)
        identity = self.client.send_command(targets, based_on=based_on)
        if identity is None:
            raise RuntimeError("Host command was not queued")
        self.identity = identity
        return identity

    def _check(self, targets):
        goal = self.q.copy()
        arm_changed = False
        for field, value in targets.items():
            finite_number(value, field)
            if field in ("x.vel", "y.vel"):
                if abs(value) > POLICY_MAX_BASE_XY_M_S:
                    raise ValueError(f"Base linear velocity exceeds limit: {field}")
                continue
            if field == "theta.vel":
                if abs(value) > POLICY_MAX_BASE_THETA_DEG_S:
                    raise ValueError(f"Base angular velocity exceeds limit: {field}")
                continue
            if field == LIFT_HEIGHT_FIELD:
                if self._lift_bounds_mm is not None:
                    low_mm, high_mm = self._lift_bounds_mm
                    if not low_mm - 1e-3 <= value <= high_mm + 1e-3:
                        raise ValueError(f"Lift target exceeds installed range: {value}")
                continue
            if field == LIFT_STOP_FIELD and value == 1.0:
                continue
            if field not in self._fields:
                raise ValueError(f"Unsupported Host target field: {field}")
            joint = self._fields[field]
            lower, upper = self._bounds_wire[field]
            if not lower - 1e-6 <= value <= upper + 1e-6:
                raise ValueError(f"Target exceeds installed Host range: {field}")
            tick = self._space.units[joint].to_tick(value)
            position = self._space.encoders[joint].position_from_tick(
                tick, previous_position_rad=self.q[joint]
            )
            lower, upper = self._spec.joints[joint].command_limits
            if (
                not lower - 0.001 <= position <= upper + 0.001
                and abs(position - self.q[joint]) > 0.002
            ):
                raise ValueError(f"Target exceeds joint command limits: {field}")
            if abs(position - self.q[joint]) > MAX_JOINT_STEP_RAD:
                raise ValueError(f"Excessive joint step: {field}")
            goal[joint] = position
            arm_changed = True
        if arm_changed:
            delta = self._tcp_positions(goal) - self._tcp_positions(self.q)
            if np.linalg.norm(delta, axis=1).max() > MAX_TCP_STEP_M:
                raise ValueError("Excessive TCP step")

    def confirm(self, *, idle=False):
        timeout = IDLE_ACK_TIMEOUT_S if idle else COMMAND_CONFIRM_TIMEOUT_S
        deadline = self._now() + timeout
        while self._now() < deadline:
            snapshot = self.refresh()
            status = snapshot.payload["_safety"]
            if (
                status["command"] == asdict(self.identity)
                and status["control_owner"] == self.client_id
            ):
                if not idle or (
                    status["phase"] == "ready" and status.get("target_source") == "idle"
                ):
                    return snapshot
            self._wait(0.005)
        raise TimeoutError("Host did not confirm command")

    def __exit__(self, kind, error, traceback):
        if self.identity is None:
            return
        idle_confirmed = False
        try:
            if kind is None:
                self.send_command({IDLE_LEASE: 1}, based_on=self.confirm())
                self.confirm(idle=True)
                idle_confirmed = True
        except (TypeError, ValueError) as exc:
            error = exc
        finally:
            if not idle_confirmed:
                stop_owned_robot(self.client, self.robot_model, self.identity)
        # Once a command was queued, a validation failure during motion or handoff
        # must not be reported as a refusal with no motion.
        if isinstance(error, (TypeError, ValueError)):
            raise RuntimeError(f"Host motion interrupted: {error}") from error


def execute_joint_trajectory(
    session_factory,
    *,
    q,
    goal,
    space,
    spec,
    metadata,
    tcp_positions,
    dry_run=False,
    min_duration=None,
    operation="motion",
    monotonic=None,
    sleep=None,
):
    """Validate, time-pace, and execute a joint-space ramp over a HostControlSession."""
    now_fn = time.monotonic if monotonic is None else monotonic
    sleep_fn = time.sleep if sleep is None else sleep
    # Check the full joint interpolation before issuing the first command.
    projection = space.project_positions(goal, robot_metadata=metadata)
    if any(
        not name.endswith("_gripper") and abs(goal[name] - value) > 0.001
        for name, value in projection.positions.items()
    ):
        raise ValueError("Arm target exceeds the executable joint interval")
    goal = dict(projection.positions)
    space.host_targets_from_positions(goal, robot_metadata=metadata)
    span = max(abs(value - q[k]) for k, value in goal.items())
    count = max(1, int(np.ceil(span / 0.025)))
    previous = tcp_positions(q)
    duration = max(CONTROL_PERIOD_S, span / MAX_JOINT_VELOCITY_RAD_S)
    for i in range(1, count + 1):
        sample = {k: q[k] + (value - q[k]) * i / count for k, value in goal.items()}
        positions = tcp_positions(q | sample)
        duration = max(
            duration,
            float(np.linalg.norm(positions - previous, axis=1).max())
            * count
            / MAX_TCP_LINEAR_VELOCITY_M_S,
        )
        previous = positions
    if min_duration is not None:
        duration = max(duration, float(min_duration))
    if dry_run:
        return {"reachable": True, "executed": False, "joints": goal, "duration_s": duration}
    closing = {
        f"arm_{name}"
        for name, value in goal.items()
        if name.endswith("_gripper")
        and space.standard.joints[name].encode(value) < space.standard.joints[name].encode(q[name])
    }
    start_positions = dict(
        space.project_positions(
            {k: spec.joints[k].project_feedback(q[k]) for k in goal},
            robot_metadata=metadata,
        ).positions
    )
    resource = TrajectoryResource(
        operation,
        goal,
        ARM_TRACKING_ERROR_RAD,
        ARM_GOAL_TOLERANCE_RAD,
        GOAL_TIME_TOLERANCE_S,
        0.0,
    )
    with session_factory() as control:
        start = now_fn()
        handle = resource.activate(goal, [TrajectorySample(duration, goal)], start_positions, start)
        submitted = False
        while True:
            snapshot = control.refresh()
            actual = control.q
            now = now_fn()
            desired = resource.update(actual, True, now, allow_success=submitted)
            event = resource.terminal(handle)
            if event:
                if event.state != TerminalState.SUCCEEDED:
                    raise RuntimeError(event.message)
                break
            wire = space.host_targets_from_positions(desired, robot_metadata=metadata)
            control.send_command(wire, based_on=snapshot)
            reply = control.confirm()
            if closing.intersection(reply.payload["_safety"].get("gripper_holds", {})):
                break
            submitted = now - start >= duration
            sleep_fn(max(0, now + CONTROL_PERIOD_S - now_fn()))
    return {"reachable": True, "executed": True, "joints": goal, "duration_s": duration}


def execute_lift_move(
    session_factory,
    *,
    height_m,
    current_height_mm,
    lift_bounds_mm,
    seconds=None,
    dry_run=False,
    monotonic=None,
    sleep=None,
):
    """Validate, project boundary-jitter start feedback, and ramp lift height."""
    now_fn = time.monotonic if monotonic is None else monotonic
    sleep_fn = time.sleep if sleep is None else sleep
    if type(dry_run) is not bool:
        raise ValueError("dry_run must be boolean")
    if lift_bounds_mm is None:
        raise ValueError("Lift control requires Host reference calibration")
    finite_number(height_m, "height_m")
    target_mm = float(height_m) * 1000.0
    low_mm, high_mm = lift_bounds_mm
    if not low_mm - 1e-3 <= target_mm <= high_mm + 1e-3:
        raise ValueError(
            f"Lift height {height_m:.4f} m outside "
            f"[{low_mm / 1000.0:.4f}, {high_mm / 1000.0:.4f}] m"
        )
    target_mm = float(np.clip(target_mm, low_mm, high_mm))
    if seconds is not None:
        finite_number(seconds, "Motion duration")
        if not 0 < seconds <= 20:
            raise ValueError("Lift duration must be positive and at most 20 seconds")
    start_mm = (
        project_lift_feedback(current_height_mm / 1000.0, low_mm / 1000.0, high_mm / 1000.0)
        * 1000.0
    )
    duration = max(CONTROL_PERIOD_S, abs(target_mm - start_mm) / (1000.0 * LIFT_SPEED_M_S))
    if seconds is not None:
        duration = max(duration, float(seconds))
    if dry_run:
        return {
            "reachable": True,
            "executed": False,
            "height_m": target_mm / 1000.0,
            "duration_s": duration,
        }
    with session_factory() as control:
        start = now_fn()
        settle_deadline = start + duration + GOAL_TIME_TOLERANCE_S
        while True:
            snapshot = control.refresh()
            now = now_fn()
            alpha = min(1.0, (now - start) / duration) if duration > 0 else 1.0
            desired_mm = start_mm + (target_mm - start_mm) * alpha
            control.send_command({LIFT_HEIGHT_FIELD: desired_mm}, based_on=snapshot)
            reply = control.confirm()
            measured_mm = float(reply.payload[LIFT_HEIGHT_FIELD])
            if alpha >= 1.0 and abs(measured_mm - target_mm) <= LIFT_GOAL_TOLERANCE_MM:
                break
            if now >= settle_deadline:
                raise RuntimeError(
                    f"Lift did not reach {target_mm:.1f} mm (measured {measured_mm:.1f} mm)"
                )
            sleep_fn(max(0, now + CONTROL_PERIOD_S - now_fn()))
    return {
        "reachable": True,
        "executed": True,
        "height_m": target_mm / 1000.0,
        "duration_s": duration,
    }


def execute_base_motion(
    session_factory,
    *,
    vx=0.0,
    vy=0.0,
    vtheta_deg=0.0,
    duration_s=0.5,
    dry_run=False,
    monotonic=None,
    sleep=None,
):
    """Validate bounded omnidirectional velocity, drive for duration_s, then stop."""
    now_fn = time.monotonic if monotonic is None else monotonic
    sleep_fn = time.sleep if sleep is None else sleep
    if type(dry_run) is not bool:
        raise ValueError("dry_run must be boolean")
    for name, value in (
        ("vx", vx),
        ("vy", vy),
        ("vtheta_deg", vtheta_deg),
        ("duration_s", duration_s),
    ):
        finite_number(value, name)
    if abs(vx) > MAX_BASE_XY_M_S or abs(vy) > MAX_BASE_XY_M_S:
        raise ValueError(f"Base linear velocity must be within ±{MAX_BASE_XY_M_S:g} m/s")
    if abs(vtheta_deg) > MAX_BASE_THETA_DEG_S:
        raise ValueError(f"Base angular velocity must be within ±{MAX_BASE_THETA_DEG_S:g} deg/s")
    if not 0 < duration_s <= 5.0:
        raise ValueError("Base motion duration_s must be in (0, 5.0]")
    if dry_run:
        return {
            "reachable": True,
            "executed": False,
            "base_vel": [float(vx), float(vy), float(vtheta_deg)],
            "duration_s": float(duration_s),
        }
    command = {"x.vel": float(vx), "y.vel": float(vy), "theta.vel": float(vtheta_deg)}
    stop_cmd = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    with session_factory() as control:
        start = now_fn()
        deadline = start + float(duration_s)
        while True:
            snapshot = control.refresh()
            now = now_fn()
            if now >= deadline:
                break
            control.send_command(command, based_on=snapshot)
            control.confirm()
            sleep_fn(max(0, min(now + CONTROL_PERIOD_S, deadline) - now_fn()))
        control.send_command(stop_cmd, based_on=control.refresh())
        control.confirm()
    return {
        "reachable": True,
        "executed": True,
        "base_vel": [float(vx), float(vy), float(vtheta_deg)],
        "duration_s": float(duration_s),
    }

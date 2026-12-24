"""Unit tests for shared runtime control defaults and Host motion primitives."""

import inspect
import time
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest

from alohamini.apps.replay import TargetRanges
from alohamini.calibration.encoder import HostPositionUnits
from alohamini.calibration.joint_space import DeviceJointSpace, StandardJointSpace
from alohamini.datasets.record import state_names
from alohamini.inputs.keyboard import BASE_SPEED_LEVELS
from alohamini.model.joint_spec import ModelJointSpecification
from alohamini.protocol import IDLE_LEASE, HostSnapshot
from alohamini.runtime import control_defaults
from alohamini.runtime.host_commands import RobotCommands
from alohamini.runtime.host_motion import (
    LIFT_HEIGHT_FIELD,
    HostControlSession,
    execute_base_motion,
    execute_joint_trajectory,
    execute_lift_move,
)
from alohamini.schema import CommandIdentity
from alohamini.simulation.description import Description
from alohamini.trajectory.tcp_execution import TCPTrackingConfig
from tests.inference.test_replay import Clock
from tests.robots.test_model_coordinate_binding import standard_robot

MODEL = "alohamini2pro"


class _FakeHostClient:
    client_id = "test-runtime-motion"

    def __init__(self):
        self.clock = Clock()
        self.sent = []
        self.data = standard_robot(1000).payload
        self.status = self.data["_safety"]
        self.status["supports_idle_lease"] = True
        self.data[LIFT_HEIGHT_FIELD] = 300.0
        self.data["lift_axis.reference_sequence"] = 1
        metadata = self.data["_robot_metadata"]
        for name, tick in metadata["reference_calibration"]["reference_ticks"].items():
            motor = metadata["motors"][name]
            units = HostPositionUnits(
                **{k: motor[k] for k in ("normalization", "range_min", "range_max", "drive_mode")}
            )
            self.data[f"{name}.pos"] = units.from_tick(tick)

    def refresh(self, **kwargs):
        self.clock.sleep(0.001)
        now = self.clock.now
        payload = deepcopy(self.data)
        payload["_host_timing"] = {
            "state_sample_started_monotonic_s": now,
            "state_sample_finished_monotonic_s": now,
        }
        return HostSnapshot(payload, {}, now, now)

    read = refresh

    def send_command(self, targets, *, based_on):
        self.sent.append(dict(targets))
        identity = CommandIdentity(
            self.client_id, len(self.sent), "session", self.status["control_epoch"]
        )
        idle = targets == {IDLE_LEASE: 1}
        self.status.update(
            control_owner=self.client_id,
            command=asdict(identity),
            target_source="idle" if idle else "command",
            phase="ready" if idle else "active",
        )
        if not idle:
            self.data.update(targets)
        return identity


def _motion_fixture(monkeypatch):
    client = _FakeHostClient()
    monkeypatch.setattr(time, "monotonic", lambda: client.clock.now)
    monkeypatch.setattr(time, "sleep", client.clock.sleep)
    initial = client.refresh()
    metadata = deepcopy(initial.payload["_robot_metadata"])
    spec = ModelJointSpecification.from_model(MODEL)
    robot = Description(spec.geometry_model)
    height = spec.joints["vertical_move"]
    lift = dict(
        robot_model=spec.model.model_id,
        mechanism=dict(physical_min_mm=1000 * height.lower, physical_max_mm=1000 * height.upper),
        urdf=dict(q_at_physical_min_m=height.lower, q_at_physical_max_m=height.upper),
    )
    space = DeviceJointSpace.from_mappings(
        StandardJointSpace.from_specification(spec.model.model_id),
        metadata["reference_calibration"]["arms"],
        lift,
        metadata,
    )
    fields = {space.standard.joints[name].host_field: name for name in space.encoders}
    ranges = TargetRanges(state_names(MODEL), initial)
    bounds_wire = ranges.arm_bounds
    lift_bounds_mm = (float(ranges.lift_min), float(ranges.lift_max))

    def read_feedback(snapshot):
        return space.positions_from_observation(snapshot.payload, robot_metadata=metadata)

    def tcp_positions(q):
        poses = robot.forward(q)
        return np.stack([poses["left_tcp"][:3, 3], poses["right_tcp"][:3, 3]])

    def session_factory():
        return HostControlSession(
            client,
            MODEL,
            read_feedback=read_feedback,
            fields=fields,
            bounds_wire=bounds_wire,
            space=space,
            spec=spec,
            tcp_positions=tcp_positions,
            lift_bounds_mm=lift_bounds_mm,
            operation="runtime_test",
            monotonic=lambda: client.clock.now,
            sleep=client.clock.sleep,
        )

    return (
        client,
        metadata,
        spec,
        space,
        tcp_positions,
        lift_bounds_mm,
        read_feedback,
        session_factory,
    )


def test_control_defaults_are_shared_single_source_of_truth():
    params = inspect.signature(RobotCommands.__init__).parameters
    assert params["arm_tracking_error"].default == control_defaults.ARM_TRACKING_ERROR_RAD
    assert params["arm_goal_tolerance"].default == control_defaults.ARM_GOAL_TOLERANCE_RAD
    assert params["lift_goal_tolerance"].default == control_defaults.LIFT_GOAL_TOLERANCE_M
    assert params["goal_time_tolerance"].default == control_defaults.GOAL_TIME_TOLERANCE_S
    tcp_cfg = TCPTrackingConfig()
    assert tcp_cfg.max_joint_velocity == control_defaults.MAX_JOINT_VELOCITY_RAD_S
    assert tcp_cfg.max_tcp_linear_velocity == control_defaults.MAX_TCP_LINEAR_VELOCITY_M_S
    assert control_defaults.MAX_BASE_XY_M_S == float(BASE_SPEED_LEVELS[-1][0])
    assert control_defaults.MAX_BASE_THETA_DEG_S == float(BASE_SPEED_LEVELS[-1][1])


def test_host_motion_execute_lift_projects_negative_homed_jitter(monkeypatch):
    client, _, _, _, _, lift_bounds_mm, _, session_factory = _motion_fixture(monkeypatch)
    jitter_mm = -131.0 / 4096.0
    client.data[LIFT_HEIGHT_FIELD] = jitter_mm

    preview = execute_lift_move(
        session_factory,
        height_m=0.0,
        current_height_mm=jitter_mm,
        lift_bounds_mm=lift_bounds_mm,
        dry_run=True,
        monotonic=lambda: client.clock.now,
        sleep=client.clock.sleep,
    )
    assert preview["reachable"] is True and preview["executed"] is False and not client.sent

    result = execute_lift_move(
        session_factory,
        height_m=0.0,
        current_height_mm=jitter_mm,
        lift_bounds_mm=lift_bounds_mm,
        monotonic=lambda: client.clock.now,
        sleep=client.clock.sleep,
    )
    assert result["executed"] is True and client.data[LIFT_HEIGHT_FIELD] == pytest.approx(0.0)
    assert client.sent[-1] == {IDLE_LEASE: 1}

    client.data[LIFT_HEIGHT_FIELD] = jitter_mm
    slow = execute_lift_move(
        session_factory,
        height_m=0.15,
        current_height_mm=jitter_mm,
        lift_bounds_mm=lift_bounds_mm,
        seconds=10.0,
        monotonic=lambda: client.clock.now,
        sleep=client.clock.sleep,
    )
    assert slow["executed"] is True
    assert client.data[LIFT_HEIGHT_FIELD] == pytest.approx(150.0, abs=3.0)
    assert all(
        row[LIFT_HEIGHT_FIELD] >= 0.0 for row in client.sent if LIFT_HEIGHT_FIELD in row
    )

    with pytest.raises(ValueError, match="Lift height"):
        execute_lift_move(
            session_factory,
            height_m=1.5,
            current_height_mm=0.0,
            lift_bounds_mm=lift_bounds_mm,
            monotonic=lambda: client.clock.now,
            sleep=client.clock.sleep,
        )


def test_host_motion_execute_base_always_stops_before_idle_lease(monkeypatch):
    client, _, _, _, _, _, _, session_factory = _motion_fixture(monkeypatch)
    preview = execute_base_motion(
        session_factory,
        vx=0.15,
        vy=-0.05,
        vtheta_deg=30.0,
        duration_s=0.1,
        dry_run=True,
        monotonic=lambda: client.clock.now,
        sleep=client.clock.sleep,
    )
    assert preview["reachable"] is True and preview["executed"] is False and not client.sent

    result = execute_base_motion(
        session_factory,
        vx=0.15,
        vy=-0.05,
        vtheta_deg=30.0,
        duration_s=0.1,
        monotonic=lambda: client.clock.now,
        sleep=client.clock.sleep,
    )
    assert result["executed"] is True
    assert any(row.get("x.vel") == 0.15 and row.get("theta.vel") == 30.0 for row in client.sent)
    assert client.sent[-2] == {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    assert client.sent[-1] == {IDLE_LEASE: 1}

    with pytest.raises(ValueError, match="linear velocity"):
        execute_base_motion(
            session_factory,
            vx=0.8,
            duration_s=0.1,
            monotonic=lambda: client.clock.now,
            sleep=client.clock.sleep,
        )


def test_host_motion_control_session_refusal_vs_interruption(monkeypatch):
    client, _, _, _, _, _, _, session_factory = _motion_fixture(monkeypatch)
    # Validation failure BEFORE any command is sent raises ValueError cleanly (no stop needed).
    with pytest.raises(ValueError, match="Unsupported"), session_factory() as control:
        control.send_command({"unknown.field": 1.0}, based_on=control.snapshot)
    assert not client.sent

    # Validation failure AFTER a command was queued stops the robot and raises RuntimeError.
    with pytest.raises(RuntimeError, match="Host motion interrupted"), session_factory() as control:
        control.send_command(
            {"x.vel": 0.1, "y.vel": 0.0, "theta.vel": 0.0}, based_on=control.snapshot
        )
        control.confirm()
        control.send_command({"x.vel": 5.0}, based_on=control.snapshot)
    assert len(client.sent) == 2 and client.sent[-1] == {IDLE_LEASE: 1}
    assert client.status["phase"] == "ready"
    assert client.status["target_source"] == "idle"


def test_host_motion_execute_joint_trajectory_ramps_and_validates(monkeypatch):
    client, metadata, spec, space, tcp_positions, _, read_feedback, session_factory = (
        _motion_fixture(monkeypatch)
    )
    q = read_feedback(client.refresh())
    goal = {"left_shoulder_pan": q["left_shoulder_pan"] + 0.15}

    preview = execute_joint_trajectory(
        session_factory,
        q=q,
        goal=goal,
        space=space,
        spec=spec,
        metadata=metadata,
        tcp_positions=tcp_positions,
        dry_run=True,
        operation="runtime_test",
        monotonic=lambda: client.clock.now,
        sleep=client.clock.sleep,
    )
    assert preview["reachable"] is True and preview["executed"] is False and not client.sent

    result = execute_joint_trajectory(
        session_factory,
        q=q,
        goal=goal,
        space=space,
        spec=spec,
        metadata=metadata,
        tcp_positions=tcp_positions,
        operation="runtime_test",
        monotonic=lambda: client.clock.now,
        sleep=client.clock.sleep,
    )
    assert result["executed"] is True
    assert client.sent[-1] == {IDLE_LEASE: 1}
    final_q = read_feedback(client.refresh())
    assert final_q["left_shoulder_pan"] == pytest.approx(goal["left_shoulder_pan"], abs=0.01)

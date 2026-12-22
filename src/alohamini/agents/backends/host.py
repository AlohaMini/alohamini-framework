"""Native Host arm tools. Only the local caller can opt into motion."""

import time
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from alohamini._validation import finite_number
from alohamini.agents.types import arm_status, move_feedback, tcp_rotation
from alohamini.apps.evaluation import run_evaluation
from alohamini.apps.replay import ReplayGuard, TargetRanges
from alohamini.apps.teleoperation import stop_owned_robot
from alohamini.calibration.joint_space import DeviceJointSpace, StandardJointSpace
from alohamini.calibration.reference import reference_coordinates
from alohamini.client import HostClient, control_feedback_valid, wait_for_cameras
from alohamini.datasets.record import state_names
from alohamini.kinematics.arm import SerialArmKinematics
from alohamini.model.cameras import CAMERA_NAMES
from alohamini.model.joint_spec import ModelJointSpecification
from alohamini.protocol import IDLE_LEASE
from alohamini.runtime.joint_trajectory import TerminalState, TrajectoryResource, TrajectorySample
from alohamini.simulation.description import Description
from alohamini.simulation.frames import vector

from ._cameras import RGBD, Camera, RealSense

_SIDES = ("left", "right")
_PERIOD = 1 / 30
_LIFT = "lift_axis.height_mm"
_VELOCITIES = ("x.vel", "y.vel", "theta.vel")


def _coordinates(spec, metadata):
    signature, _ = reference_coordinates(metadata)
    if not spec.matches_arm_signature(signature):
        raise ValueError(
            "Host reference calibration differs from the installed joint specification"
        )
    height = spec.joints["vertical_move"]
    lift = dict(
        robot_model=spec.model.model_id,
        mechanism=dict(physical_min_mm=1000 * height.lower, physical_max_mm=1000 * height.upper),
        urdf=dict(q_at_physical_min_m=height.lower, q_at_physical_max_m=height.upper),
    )
    return DeviceJointSpace.from_mappings(
        StandardJointSpace.from_specification(spec.model.model_id),
        metadata["reference_calibration"]["arms"],
        lift,
        metadata,
    )


def _arm(arm):
    if arm not in _SIDES:
        raise ValueError("Choose left or right")
    return arm


class Backend:
    control_fps = 1 / _PERIOD

    def __init__(
        self,
        host,
        robot_model,
        *,
        cameras: dict[str, str],
        calibration: Path | None = None,
        allow_motion=False,
    ):
        if type(allow_motion) is not bool or (allow_motion and calibration is None):
            raise ValueError("Motion requires explicit permission and workspace calibration")
        if (
            "head" not in cameras
            or len(set(cameras.values())) != len(cameras)
            or set(cameras.values()) - set(CAMERA_NAMES)
        ):
            raise ValueError("Expected a head view and unique Host camera names")
        self.host, self.robot_model, self._motion = host, robot_model, allow_motion
        self.bounds = self.table = None
        paths = {}
        if calibration is not None:
            calibration = Path(calibration).expanduser()
            config = yaml.safe_load(calibration.read_text(encoding="utf-8"))
            if not isinstance(config, dict) or config.get("robot_model") != robot_model:
                raise ValueError("Calibration robot_model differs from the requested model")
            if allow_motion or {"table_z_m", "workspace_min_m", "workspace_max_m"} & config.keys():
                self.table = config.get("table_z_m")
                finite_number(self.table, "table_z_m")
                lower = vector(config.get("workspace_min_m"), 3, "workspace_min_m")
                upper = vector(config.get("workspace_max_m"), 3, "workspace_max_m")
                if np.any(lower >= upper) or lower[2] <= self.table:
                    raise ValueError("Expected a positive TCP workspace above table_z_m")
                self.bounds = lower, upper
            cameras_config = config.get("cameras", {})
            if not isinstance(cameras_config, dict):
                raise ValueError("Expected camera calibration mappings")
            for name, entries in cameras_config.items():
                if (
                    name not in CAMERA_NAMES
                    or not isinstance(entries, dict)
                    or any(not isinstance(v, str) or not v for v in entries.values())
                ):
                    raise ValueError("Expected a Host camera name mapped to calibration paths")
                paths[name] = {
                    k: calibration.parent / Path(v).expanduser() for k, v in entries.items()
                }
        self.rgb = {
            role: Camera(name, paths.get(name)) for role, name in cameras.items() if name != RGBD
        }
        self.depth_role = next((k for k, v in cameras.items() if v == RGBD), None)
        self.depth = RealSense(paths.get(RGBD)) if self.depth_role else None

    def __enter__(self):
        with ExitStack() as stack:
            client = self.client = stack.enter_context(
                HostClient(
                    self.host, expected_model=self.robot_model, timeout_s=0.25, request_window=1
                )
            )
            initial = client.connect_control() if self._motion else client.refresh()
            self.metadata = deepcopy(initial.payload["_robot_metadata"])
            self.space = None
            if self.metadata.get("reference_calibration") is not None:
                self.spec = ModelJointSpecification.from_model(self.robot_model)
                model = self.spec.geometry_model
                self.robot = Description(model)
                self.chains = {side: SerialArmKinematics.from_model(model, side) for side in _SIDES}
                self.space = _coordinates(self.spec, self.metadata)
                self.fields = {
                    self.space.standard.joints[name].host_field: name
                    for name in self.space.encoders
                }
                self.bounds_wire = TargetRanges(state_names(self.robot_model), initial).arm_bounds
            elif self._motion:
                raise ValueError("Arm motion requires Host reference calibration")
            self.reference = initial.payload.get("lift_axis.reference_sequence")
            if type(self.reference) is not int or self.reference < 0:
                raise ValueError("Expected a valid lift reference sequence")
            self.lift = initial.payload[_LIFT]
            self.expect_raw = "_motor_feedback" in initial.payload
            self.guard = ReplayGuard(client, self.robot_model, operation="agent")
            self.guard.check(initial)
            self.context = self.guard.context
            self.last_feedback = initial.received_s
            self.feedback_warning = None
            self.initial = self._feedback(initial)
            if self._motion and initial.payload["_safety"].get("supports_idle_lease") is not True:
                raise ValueError("Host must support supervised idle between tool calls")
            if self.depth:
                self.depth.connect(self.host, stack)
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def _feedback(self, snapshot, *, strict: bool | None = None):
        strict = self._motion if strict is None else strict
        payload = snapshot.payload
        safety = payload["_safety"]
        if not control_feedback_valid(snapshot):
            raise RuntimeError("Stale Host feedback")
        # An acknowledged idle lease can expire between model turns, never mid-move.
        if (
            safety["control_epoch"] != self.guard.context[1]
            and safety["control_owner"] is None
            and safety["phase"] == "ready"
        ):
            self.guard = ReplayGuard(self.client, self.robot_model, operation="agent")
        self.guard.check(snapshot)
        session, _, holds, watchdogs = self.guard.context
        if (session, holds, watchdogs) != (self.context[0], *self.context[2:]) or payload[
            "_robot_metadata"
        ] != self.metadata:
            raise RuntimeError("Host session, calibration or protection event changed")
        if strict and (
            payload.get("lift_axis.reference_sequence") != self.reference
            or abs(payload[_LIFT] - self.lift) > 1.0
        ):
            raise RuntimeError("Lift reference or height changed")
        if self.space is None:
            self.feedback_warning = None
            return None
        if snapshot.received_s - self.last_feedback > 0.25:
            self.space.reset()
        self.last_feedback = snapshot.received_s
        raw = payload.get("_motor_feedback")
        if self.expect_raw and not isinstance(raw, dict):
            if strict:
                raise RuntimeError("Host stopped returning raw motor feedback")
            self.space.reset()
            self.feedback_warning = "Host stopped returning raw motor feedback"
            return None
        ticks = None
        if raw is not None:
            ticks = {}
            for field, joint in self.fields.items():
                entry = raw.get("motors", {}).get(field.removesuffix(".pos"), {})
                position_raw = entry.get("position_raw")
                if (
                    raw.get("version") != 1
                    or type(position_raw) is not int
                    or not 0 <= position_raw < 4096
                    or entry.get("packet_error")
                    or entry.get("field_errors", {}).get("position_raw")
                ):
                    if strict:
                        raise RuntimeError(f"Invalid raw feedback for {joint}")
                    self.space.reset()
                    self.feedback_warning = f"Invalid raw feedback for {joint}"
                    return None
                ticks[joint] = position_raw
        q = self.space.positions_from_observation(
            payload, robot_metadata=self.metadata, post_offset_ticks=ticks
        )
        for name, value in q.items():
            if self.spec.joints[name].feedback_status(value) == "outside":
                if strict:
                    raise RuntimeError(f"Joint feedback outside model limits: {name}")
                self.space.reset()
                self.feedback_warning = f"Joint feedback outside model limits: {name}"
                return None
        if self._motion:
            self._tcp(q)
        self.feedback_warning = None
        return q

    def _check_xyz(self, xyz):
        if self.bounds is not None:
            lower, upper = self.bounds
            if np.any(xyz < lower) or np.any(xyz > upper):
                raise ValueError("TCP outside calibrated workspace")

    def _tcp(self, q):
        poses = self.robot.forward(q)
        xyz = np.stack([poses[f"{side}_tcp"][:3, 3] for side in _SIDES])
        self._check_xyz(xyz)
        return xyz

    def _state(self, snapshot):
        q = self._feedback(snapshot)
        if q is None:
            state = {
                "read_only": True,
                "frame": "base_link",
                "lift_m": snapshot.payload[_LIFT] / 1000,
                "host_positions": {
                    k: snapshot.payload[k]
                    for k in state_names(self.robot_model)
                    if k.endswith(".pos")
                },
                **{
                    side: arm_status(
                        dict(xyz=None, rotation=None, opening=None, gripper_rad=None, joints=None)
                    )
                    for side in _SIDES
                },
            }
            if self.feedback_warning is not None:
                state["feedback_warning"] = self.feedback_warning
            return state
        poses = self.robot.forward(q)
        holds = snapshot.payload["_safety"].get("gripper_holds", {})
        state = {"frame": "base_link", "lift_m": q["vertical_move"], "read_only": not self._motion}
        for side, chain in self.chains.items():
            grip = f"{side}_gripper"
            state[side] = arm_status(
                {
                    "xyz": poses[f"{side}_tcp"][:3, 3].tolist(),
                    "rotation": poses[f"{side}_tcp"][:3, :3].tolist(),
                    "joints": [q[name] for name in chain.joint_names],
                    "opening": self.space.standard.joints[grip].encode(q[grip]),
                    "gripper_rad": q[grip],
                    "contact": f"arm_{grip}" in holds,
                }
            )
        return state

    def state(self):
        return self._state(self.client.refresh())

    def action_contract(self):
        grip = self.space.standard.joints["left_gripper"] if self.space else None
        return {
            "robot_model": self.robot_model,
            "frame": "base_link",
            "gripper_closed_rad": grip.decode(0) if grip else None,
            "gripper_open_rad": grip.decode(1) if grip else None,
            "home_moves_gripper": False,
        }

    def describe(self):
        mode = (
            "Arm motion enabled." if self._motion else "Read-only. Only dry_run=True can check IK."
        )
        contract = self.action_contract()
        if self.space is None:
            mode = "Read-only. No Host reference calibration. TCP poses and IK unavailable."
        else:
            mode += (
                f" Gripper opening 0 closes ({contract['gripper_closed_rad']:g} rad), "
                f"1 opens ({contract['gripper_open_rad']:g} rad)."
            )
        limits = (
            ""
            if self.bounds is None
            else (
                f" Table Z {self.table} m. TCP bounds "
                f"{self.bounds[0].tolist()} to {self.bounds[1].tolist()}."
            )
        )
        return (
            f"{self.robot_model}: base_link, X forward, Y left, Z up. {mode}{limits} "
            "Home returns arm joints to the initial pose and preserves gripper targets. "
            "One wait tick is 1/30 s."
        )

    def cameras(self):
        if self.rgb:
            snapshot = wait_for_cameras(
                self.client, [c.name for c in self.rgb.values()], validate=self._feedback
            )
        else:
            snapshot = self.client.refresh()
        q = self._feedback(snapshot)
        poses = {"base_link": np.eye(4)} if q is None else self.robot.forward(q)
        views = {role: camera.view(snapshot, poses) for role, camera in self.rgb.items()}
        if self.depth:
            views[self.depth_role] = self.depth.view(snapshot)
        return views

    def wait(self, n):
        if type(n) is not int or not 1 <= n <= 200:
            raise ValueError("Wait requires 1 to 200 ticks")
        time.sleep(n * _PERIOD)
        return self.state()

    def verdict(self):
        return {"success": None}

    def _writable(self):
        if not self._motion:
            raise PermissionError("Host is read-only")

    def goto(self, arm, xyz, *, pitch=90.0, yaw=0.0, roll=0.0, dry_run=False):
        if type(dry_run) is not bool:
            raise ValueError("dry_run must be boolean")
        if not dry_run:
            self._writable()
        if self.space is None:
            raise ValueError("IK requires Host reference calibration")
        chain = self.chains[_arm(arm)]
        goal = np.eye(4)
        goal[:3, 3] = vector(xyz, 3, "TCP target")
        self._check_xyz(goal[:3, 3])
        goal[:3, :3] = tcp_rotation(pitch, yaw, roll)
        q = self._feedback(self.client.refresh(), strict=True)
        base = self.robot.forward(q)[chain.frame]
        joints = chain.inverse(
            np.linalg.inv(base) @ goal, [q[k] for k in chain.joint_names], backend="dls"
        )
        result = self._move(
            q, dict(zip(chain.joint_names, joints.tolist(), strict=True)), dry_run=dry_run
        )
        if dry_run:
            return result
        return move_feedback(result[arm], goal[:3, 3], goal[:3, :3], steps=None, path="joint")

    def gripper(self, arm, opening):
        self._writable()
        joint = f"{_arm(arm)}_gripper"
        target = self.space.standard.joints[joint].decode(opening)
        state = self._move(self._feedback(self.client.refresh(), strict=True), {joint: target})[
            arm
        ]
        return dict(state, goal=opening)

    def home(self, arm="both"):
        self._writable()
        sides = _SIDES if arm == "both" else (_arm(arm),)
        target = {k: self.initial[k] for side in sides for k in self.chains[side].joint_names}
        return self._move(self._feedback(self.client.refresh(), strict=True), target)

    def _move(self, q, goal, *, dry_run=False):
        # Check the full joint interpolation before issuing the first command.
        projection = self.space.project_positions(goal, robot_metadata=self.metadata)
        if any(
            not name.endswith("_gripper") and abs(goal[name] - value) > 0.001
            for name, value in projection.positions.items()
        ):
            raise ValueError("Arm target exceeds the executable joint interval")
        goal = dict(projection.positions)
        self.space.host_targets_from_positions(goal, robot_metadata=self.metadata)
        span = max(abs(value - q[k]) for k, value in goal.items())
        count = max(1, int(np.ceil(span / 0.025)))
        previous = self._tcp(q)
        duration = max(_PERIOD, span / 0.8)
        for i in range(1, count + 1):
            sample = {k: q[k] + (value - q[k]) * i / count for k, value in goal.items()}
            positions = self._tcp(q | sample)
            duration = max(
                duration, float(np.linalg.norm(positions - previous, axis=1).max()) * count / 0.08
            )
            previous = positions
        if dry_run:
            return {"reachable": True, "executed": False, "joints": goal, "duration_s": duration}
        self._writable()
        closing = {
            f"arm_{name}"
            for name, value in goal.items()
            if name.endswith("_gripper")
            and self.space.standard.joints[name].encode(value)
            < self.space.standard.joints[name].encode(q[name])
        }
        start_positions = dict(
            self.space.project_positions(
                {k: self.spec.joints[k].project_feedback(q[k]) for k in goal},
                robot_metadata=self.metadata,
            ).positions
        )
        resource = TrajectoryResource("agent", goal, 0.12, 0.01, 1.0, 0.0)
        start = time.monotonic()
        handle = resource.activate(
            goal, [TrajectorySample(duration, goal)], start_positions, start
        )
        with _Control(self) as control:
            submitted = False
            while True:
                snapshot = control.refresh()
                actual = control.q
                now = time.monotonic()
                desired = resource.update(actual, True, now, allow_success=submitted)
                event = resource.terminal(handle)
                if event:
                    if event.state != TerminalState.SUCCEEDED:
                        raise RuntimeError(event.message)
                    break
                wire = self.space.host_targets_from_positions(desired, robot_metadata=self.metadata)
                control.send_command(wire, based_on=snapshot)
                reply = control.confirm()
                if closing.intersection(reply.payload["_safety"].get("gripper_holds", {})):
                    break
                submitted = now - start >= duration
                time.sleep(max(0, now + _PERIOD - time.monotonic()))
        return self.state()

    def run_policy(self, policy, *, fps, duration_s):
        self._writable()
        with _Control(self) as control:
            submitted = run_evaluation(
                control, policy, self.robot_model, fps=fps, duration_s=duration_s
            )
        return {"submitted": submitted, "state": self.state()}


class _Control:
    """Validate actual and requested poses on every path, including policy preparation."""

    def __init__(self, backend):
        backend._writable()
        self.backend = backend
        self.client = backend.client
        self.client_id = self.client.client_id
        self.identity = None
        self.guard = ReplayGuard(self.client, backend.robot_model, operation="agent")

    def __enter__(self):
        self.refresh()
        return self

    def refresh(self, **kwargs):
        snapshot = self.client.refresh(**kwargs)
        self.guard.check(snapshot)
        self.q = self.backend._feedback(snapshot, strict=True)
        self.snapshot = snapshot
        return snapshot

    read = refresh

    def send_command(self, targets, *, based_on):
        self.guard.check(based_on)
        if not control_feedback_valid(self.snapshot):
            raise RuntimeError("Stale command feedback")
        if targets != {IDLE_LEASE: 1}:
            self._check(targets)
            # Policy vectors include a lift field. Never actuate the lift in arm tools.
            targets = {k: v for k, v in targets.items() if k != _LIFT}
        identity = self.client.send_command(targets, based_on=based_on)
        if identity is None:
            raise RuntimeError("Host command was not queued")
        self.identity = identity
        return identity

    def _check(self, targets):
        backend = self.backend
        goal = self.q.copy()
        for field, value in targets.items():
            finite_number(value, field)
            if field in _VELOCITIES and value == 0:
                continue
            if field == _LIFT and abs(value - backend.lift) <= 1.0:
                continue
            if field not in backend.fields:
                raise ValueError(f"Only stationary arm control is available: {field}")
            joint = backend.fields[field]
            lower, upper = backend.bounds_wire[field]
            if not lower - 1e-6 <= value <= upper + 1e-6:
                raise ValueError(f"Target exceeds installed Host range: {field}")
            tick = backend.space.units[joint].to_tick(value)
            position = backend.space.encoders[joint].position_from_tick(
                tick, previous_position_rad=self.q[joint]
            )
            lower, upper = backend.spec.joints[joint].command_limits
            if (
                not lower - 0.001 <= position <= upper + 0.001
                and abs(position - self.q[joint]) > 0.002
            ):
                raise ValueError(f"Target exceeds joint command limits: {field}")
            if abs(position - self.q[joint]) > 0.12:
                raise ValueError(f"Excessive joint step: {field}")
            goal[joint] = position
        if np.linalg.norm(backend._tcp(goal) - backend._tcp(self.q), axis=1).max() > 0.03:
            raise ValueError("Excessive TCP step")

    def confirm(self, *, idle=False):
        deadline = time.monotonic() + 0.3
        while time.monotonic() < deadline:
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
            time.sleep(0.005)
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
                stop_owned_robot(self.client, self.backend.robot_model, self.identity)
        # Once a command was queued, a validation failure during motion or handoff
        # must not be reported as a refusal with no motion.
        if isinstance(error, (TypeError, ValueError)):
            raise RuntimeError(f"Host motion interrupted: {error}") from error

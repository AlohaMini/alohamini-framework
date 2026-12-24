"""Native Host whole-body tools aligned with platform trajectory and safety limits."""

import time
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from alohamini._validation import finite_number
from alohamini.agents.types import arm_status, move_feedback, tcp_rotation
from alohamini.apps.evaluation import run_evaluation
from alohamini.apps.replay import ReplayGuard, TargetRanges
from alohamini.calibration.camera_extrinsics import (
    load_extrinsic_document,
    resolve_camera_calibration_pair,
)
from alohamini.calibration.joint_space import DeviceJointSpace, StandardJointSpace
from alohamini.calibration.reference import reference_coordinates
from alohamini.client import HostClient, control_feedback_valid, wait_for_cameras
from alohamini.datasets.record import state_names
from alohamini.kinematics.arm import SerialArmKinematics
from alohamini.model.cameras import CAMERA_NAMES
from alohamini.model.joint_spec import ModelJointSpecification
from alohamini.paths import WorkspacePaths
from alohamini.runtime.control_defaults import CONTROL_FPS, CONTROL_PERIOD_S
from alohamini.runtime.host_motion import (
    BASE_VELOCITY_FIELDS,
    LIFT_HEIGHT_FIELD,
    HostControlSession,
    execute_base_motion,
    execute_joint_trajectory,
    execute_lift_move,
)
from alohamini.simulation.description import Description
from alohamini.simulation.frames import vector

from ._cameras import RGBD, Camera, RealSense

_SIDES = ("left", "right")
_Control = HostControlSession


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
    control_fps = float(CONTROL_FPS)

    def __init__(
        self,
        host,
        robot_model,
        *,
        cameras: dict[str, str],
        calibration: Path | None = None,
        allow_motion=False,
    ):
        if type(allow_motion) is not bool:
            raise ValueError("allow_motion must be boolean")
        if (
            "head" not in cameras
            or len(set(cameras.values())) != len(cameras)
            or set(cameras.values()) - set(CAMERA_NAMES)
        ):
            raise ValueError("Expected a head view and unique Host camera names")
        self.host, self.robot_model, self._motion = host, robot_model, allow_motion
        self.table = None
        paths = {}
        if calibration is not None:
            if isinstance(calibration, str) and calibration == "default":
                workspace_cameras = WorkspacePaths().calibration / "cameras"
                for name in cameras.values():
                    if name == RGBD:
                        # Leave RealSense unset so it uses serial-first default_camera_transform().
                        continue
                    pair = resolve_camera_calibration_pair(
                        workspace_cameras,
                        name,
                        robot_model=robot_model,
                        fallback_to_default=True,
                    )
                    if pair is not None:
                        ext_doc = load_extrinsic_document(pair[1])
                        ext_model = ext_doc.get("robot_model")
                        if ext_model is not None and ext_model != robot_model:
                            raise ValueError(
                                f"{name}: calibration robot_model ({ext_model}) differs from "
                                f"requested model ({robot_model})"
                            )
                        supported = ext_doc.get("supported_robot_models")
                        if supported is not None and (
                            not isinstance(supported, list) or robot_model not in supported
                        ):
                            raise ValueError(
                                f"{name}: calibration does not support robot_model ({robot_model})"
                            )
                        paths[name] = {"intrinsics": pair[0], "extrinsics": pair[1]}
            else:
                calibration = Path(calibration).expanduser()
                config = yaml.safe_load(calibration.read_text(encoding="utf-8"))
                if not isinstance(config, dict) or config.get("robot_model") != robot_model:
                    raise ValueError("Calibration robot_model differs from the requested model")
                if "table_z_m" in config and config["table_z_m"] is not None:
                    self.table = config["table_z_m"]
                    finite_number(self.table, "table_z_m")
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
            self.lift_bounds_mm = None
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
                ranges = TargetRanges(state_names(self.robot_model), initial)
                self.bounds_wire = ranges.arm_bounds
                self.lift_bounds_mm = (float(ranges.lift_min), float(ranges.lift_max))
            elif self._motion:
                raise ValueError(
                    "Motion requires Host reference calibration "
                    "(verify default calibration is loaded on the Raspberry Pi Host)"
                )
            self.reference = initial.payload.get("lift_axis.reference_sequence")
            if type(self.reference) is not int or self.reference < 0:
                raise ValueError("Expected a valid lift reference sequence")
            self.lift = float(initial.payload[LIFT_HEIGHT_FIELD])
            self.expect_raw = "_motor_feedback" in initial.payload
            self.guard = ReplayGuard(client, self.robot_model, operation="agent")
            self.guard.check(initial)
            self.context = self.guard.context
            self.last_feedback = initial.received_s
            self.feedback_warning = None
            self.initial = self._feedback(initial)
            if self._motion and initial.payload["_safety"].get("supports_idle_lease") is not True:
                raise ValueError(
                    "Host must support supervised idle between tool calls "
                    "(update Raspberry Pi Host to a version supporting supports_idle_lease)"
                )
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
        if strict and payload.get("lift_axis.reference_sequence") != self.reference:
            raise RuntimeError("Lift reference changed")
        self.lift = float(payload[LIFT_HEIGHT_FIELD])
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
        self.feedback_warning = None
        return q

    def _tcp_positions(self, q):
        poses = self.robot.forward(q)
        return np.stack([poses[f"{side}_tcp"][:3, 3] for side in _SIDES])

    def _state(self, snapshot):
        q = self._feedback(snapshot)
        base_vel = [float(snapshot.payload.get(k, 0.0)) for k in BASE_VELOCITY_FIELDS]
        if q is None:
            state = {
                "read_only": True,
                "frame": "base_link",
                "lift_m": snapshot.payload[LIFT_HEIGHT_FIELD] / 1000,
                "base_vel": base_vel,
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
        state = {
            "frame": "base_link",
            "lift_m": q["vertical_move"],
            "base_vel": base_vel,
            "read_only": not self._motion,
        }
        if self.lift_bounds_mm is not None:
            state["lift_limits_m"] = [
                self.lift_bounds_mm[0] / 1000.0,
                self.lift_bounds_mm[1] / 1000.0,
            ]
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
            "Whole-body motion enabled (arms, grippers, lift and base)."
            if self._motion
            else "Read-only. Only dry_run=True can check IK."
        )
        contract = self.action_contract()
        if self.space is None:
            mode = "Read-only. No Host reference calibration. TCP poses and IK unavailable."
        else:
            mode += (
                f" Gripper opening 0 closes ({contract['gripper_closed_rad']:g} rad), "
                f"1 opens ({contract['gripper_open_rad']:g} rad)."
            )
        limits = f" Table Z {self.table} m." if self.table is not None else ""
        if self.lift_bounds_mm is not None:
            limits += (
                f" Lift range [{self.lift_bounds_mm[0] / 1000.0:g}, "
                f"{self.lift_bounds_mm[1] / 1000.0:g}] m."
            )
        return (
            f"{self.robot_model}: base_link, X forward, Y left, Z up. {mode}{limits} "
            "Host enforces joint limits, current/torque protection and a 2 s watchdog. "
            "Home returns arm joints to the initial pose and preserves gripper targets. "
            "One wait tick is 1/30 s."
        )

    def cameras(self):
        if self.rgb:
            snapshot = wait_for_cameras(
                self.client,
                [c.name for c in self.rgb.values()],
                timeout_s=2.0,
                validate=self._feedback,
                retry_timeouts=True,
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
        time.sleep(n * CONTROL_PERIOD_S)
        return self.state()

    def verdict(self):
        return {"success": None}

    def _writable(self):
        if not self._motion:
            raise PermissionError("Host is read-only")

    def _solve_arm_ik(self, q, arm, xyz, *, pitch=90.0, yaw=0.0, roll=0.0):
        chain = self.chains[_arm(arm)]
        goal = np.eye(4)
        goal[:3, 3] = vector(xyz, 3, "TCP target")
        goal[:3, :3] = tcp_rotation(pitch, yaw, roll)
        base = self.robot.forward(q)[chain.frame]
        joints = chain.inverse(
            np.linalg.inv(base) @ goal, [q[k] for k in chain.joint_names], backend="dls"
        )
        return goal, dict(zip(chain.joint_names, joints.tolist(), strict=True))

    def goto(self, arm, xyz, *, pitch=90.0, yaw=0.0, roll=0.0, dry_run=False):
        if type(dry_run) is not bool:
            raise ValueError("dry_run must be boolean")
        if not dry_run:
            self._writable()
        if self.space is None:
            raise ValueError("IK requires Host reference calibration")
        q = self._feedback(self.client.refresh(), strict=True)
        goal, targets = self._solve_arm_ik(q, arm, xyz, pitch=pitch, yaw=yaw, roll=roll)
        result = self._move(q, targets, dry_run=dry_run)
        if dry_run:
            return result
        return move_feedback(result[arm], goal[:3, 3], goal[:3, :3], steps=None, path="joint")

    def move_arms(self, poses, seconds=None, *, dry_run=False):
        if type(dry_run) is not bool:
            raise ValueError("dry_run must be boolean")
        if not dry_run:
            self._writable()
        if self.space is None:
            raise ValueError("IK requires Host reference calibration")
        if not isinstance(poses, dict) or not poses or poses.keys() - set(_SIDES):
            raise ValueError("Specify left, right or both as named arm poses")
        if seconds is not None:
            finite_number(seconds, "Motion duration")
            if not 0 < seconds <= 10:
                raise ValueError("Motion duration must be positive and at most 10 seconds")
        q = self._feedback(self.client.refresh(), strict=True)
        targets = {}
        for side, spec in poses.items():
            if not isinstance(spec, dict) or "xyz" not in spec:
                raise ValueError(f"Expected a pose dict with xyz for {side}")
            _, arm_targets = self._solve_arm_ik(
                q,
                side,
                spec["xyz"],
                pitch=spec.get("pitch", 90.0),
                yaw=spec.get("yaw", 0.0),
                roll=spec.get("roll", 0.0),
            )
            targets.update(arm_targets)
        return self._move(q, targets, dry_run=dry_run, min_duration=seconds)

    def gripper(self, arm, opening):
        self._writable()
        joint = f"{_arm(arm)}_gripper"
        target = self.space.standard.joints[joint].decode(opening)
        state = self._move(self._feedback(self.client.refresh(), strict=True), {joint: target})[
            arm
        ]
        return dict(state, goal=opening)

    def set_grippers(self, openings, seconds=None):
        self._writable()
        if not isinstance(openings, dict) or not openings or openings.keys() - set(_SIDES):
            raise ValueError("Specify left, right or both as named gripper openings")
        if seconds is not None:
            finite_number(seconds, "Motion duration")
            if not 0 < seconds <= 10:
                raise ValueError("Motion duration must be positive and at most 10 seconds")
        targets = {}
        for side, value in openings.items():
            if isinstance(value, str):
                value = {"open": 1.0, "close": 0.0}.get(value)
            finite_number(value, "gripper opening")
            if not 0 <= value <= 1:
                raise ValueError("Gripper opening must be in [0,1]")
            joint = f"{side}_gripper"
            targets[joint] = self.space.standard.joints[joint].decode(value)
        return self._move(
            self._feedback(self.client.refresh(), strict=True), targets, min_duration=seconds
        )

    def _control_session(self):
        return _Control(
            self.client,
            self.robot_model,
            read_feedback=lambda snapshot: self._feedback(snapshot, strict=True),
            fields=self.fields,
            bounds_wire=self.bounds_wire,
            space=self.space,
            spec=self.spec,
            tcp_positions=self._tcp_positions,
            lift_bounds_mm=self.lift_bounds_mm,
            operation="agent",
            ensure_writable=self._writable,
        )

    def set_lift(self, height_m, *, seconds=None, dry_run=False):
        if type(dry_run) is not bool:
            raise ValueError("dry_run must be boolean")
        if not dry_run:
            self._writable()
        if self.lift_bounds_mm is None:
            raise ValueError("Lift control requires Host reference calibration")
        self._feedback(self.client.refresh(), strict=True)
        result = execute_lift_move(
            self._control_session,
            height_m=height_m,
            current_height_mm=self.lift,
            lift_bounds_mm=self.lift_bounds_mm,
            seconds=seconds,
            dry_run=dry_run,
        )
        return result if dry_run else self.state()

    def move_base(self, vx=0.0, vy=0.0, vtheta_deg=0.0, *, duration_s=0.5, dry_run=False):
        if type(dry_run) is not bool:
            raise ValueError("dry_run must be boolean")
        if not dry_run:
            self._writable()
        result = execute_base_motion(
            self._control_session,
            vx=vx,
            vy=vy,
            vtheta_deg=vtheta_deg,
            duration_s=duration_s,
            dry_run=dry_run,
        )
        return result if dry_run else self.state()

    def home(self, arm="both"):
        self._writable()
        sides = _SIDES if arm == "both" else (_arm(arm),)
        target = {k: self.initial[k] for side in sides for k in self.chains[side].joint_names}
        return self._move(self._feedback(self.client.refresh(), strict=True), target)

    def _move(self, q, goal, *, dry_run=False, min_duration=None):
        if not dry_run:
            self._writable()
        result = execute_joint_trajectory(
            self._control_session,
            q=q,
            goal=goal,
            space=self.space,
            spec=self.spec,
            metadata=self.metadata,
            tcp_positions=self._tcp_positions,
            dry_run=dry_run,
            min_duration=min_duration,
            operation="agent",
        )
        return result if dry_run else self.state()

    def run_policy(self, policy, *, fps, duration_s):
        self._writable()
        with self._control_session() as control:
            submitted = run_evaluation(
                control, policy, self.robot_model, fps=fps, duration_s=duration_s
            )
        return {"submitted": submitted, "state": self.state()}

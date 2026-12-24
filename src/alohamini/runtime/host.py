# SPDX-License-Identifier: Apache-2.0
"""50 Hz Host with bounded ZMQ work, supervisor control, and pre-encoded camera caches."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict

from alohamini.calibration.lift import LIFT_FEEDBACK_TOLERANCE_M
from alohamini.calibration.servo import MotorCalibration
from alohamini.errors import ProtocolError
from alohamini.kinematics import OmniBaseKinematics
from alohamini.model import RobotModel
from alohamini.perception.rgbd import MAX_LIFT_AGE_S, LiftSample
from alohamini.protocol import (
    CONTROL_PROTOCOL_VERSION,
    IDLE_LEASE,
    command_target_keys,
    decode_command,
    encode_reply,
)
from alohamini.runtime._terminal_panel import (
    ANSI_BOLD,
    ANSI_CYAN,
    ANSI_DIM,
    ANSI_GREEN,
    ANSI_YELLOW,
    LivePanel,
    short_motor_label,
    style_text,
)
from alohamini.runtime.arm_contact import ArmJointSpec
from alohamini.runtime.arm_control import ArmController, PositionFeedforward
from alohamini.runtime.base_lift_control import BaseLiftController
from alohamini.runtime.camera_stream import CameraStreamPublisher
from alohamini.runtime.lifecycle import (
    CycleResult,
    HostPhase,
    HostStatus,
    HostSupervisor,
    IdleLease,
)
from alohamini.runtime.lift_control import LiftAxisSpec
from alohamini.runtime.robot_control import RobotController
from alohamini.schema import BodyVelocity, RobotCommand
from alohamini.software_version import software_identity

logger = logging.getLogger(__name__)


def _fault_message(status: HostStatus) -> str | None:
    trip = status.current_trip
    if trip is None:
        return status.fault
    reason = status.fault or f"{trip.cause}: {trip.motor}"
    return (
        f"{reason}; current={trip.current_a:.3f} A; threshold={trip.limit_a:.3f} A; "
        f"duration>={trip.duration_s:.3f} s"
    )


_CURRENT_SHORT_LABELS = {
    "shoulder_pan": "pan",
    "shoulder_lift": "lift",
    "elbow_flex": "elbow",
    "wrist_flex": "w_flex",
    "wrist_yaw": "w_yaw",
    "wrist_roll": "w_roll",
    "gripper": "grip",
    "base_left_wheel": "fl",
    "base_back_wheel": "back",
    "base_right_wheel": "fr",
    "lift_axis": "lift",
}


def format_host_currents_report(model: RobotModel, peak_currents_ma: Mapping[str, float]) -> str:
    """Format grouped 1-second signed peak currents across all model actuators."""
    best_motor: str | None = None
    best_value: float | None = None
    best_abs = -1.0
    for motor in model.actuators:
        raw = peak_currents_ma.get(motor.name)
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        value = float(raw)
        if not math.isfinite(value):
            continue
        magnitude = abs(value)
        if magnitude > best_abs:
            best_abs = magnitude
            best_motor = motor.name
            best_value = value
    peak_text = (
        f"{best_motor}:{best_value:+.0f}mA"
        if best_motor is not None and best_value is not None
        else "n/a"
    )

    def _entry(motor_name: str, short_key: str) -> str:
        label = _CURRENT_SHORT_LABELS.get(short_key, short_key)
        raw = peak_currents_ma.get(motor_name)
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return f"{label}=n/a"
        value = float(raw)
        return f"{label}=n/a" if not math.isfinite(value) else f"{label}={value:+.0f}"

    left, right, body = [], [], []
    for motor in model.actuators:
        name = motor.name
        if name.startswith("arm_left_"):
            left.append(_entry(name, name.removeprefix("arm_left_")))
        elif name.startswith("arm_right_"):
            right.append(_entry(name, name.removeprefix("arm_right_")))
        else:
            body.append(_entry(name, name))
    lines = [f"[HOST CURRENTS 1s-peak mA] peak={peak_text}"]
    if left:
        lines.append(f"  left : {' '.join(left)}")
    if right:
        lines.append(f"  right: {' '.join(right)}")
    if body:
        lines.append(f"  body : {' '.join(body)}")
    return "\n".join(lines)


def format_host_panel(
    model: RobotModel,
    *,
    phase: str,
    owner: str | None,
    loop_hz: float,
    target_hz: int = 50,
    overruns: int = 0,
    dropped: int = 0,
    rejected: int = 0,
    peak_currents_ma: Mapping[str, float] | None = None,
    timing_averages_ms: Mapping[str, float] | None = None,
    camera_summaries: Sequence[str] = (),
    color: bool = False,
) -> list[str]:
    """Build a compact fixed status panel for Host monitoring on interactive TTYs."""
    sep = style_text("  |  ", ANSI_DIM, enabled=color)
    title = style_text("AlohaMini Host", ANSI_BOLD, enabled=color)
    badge_color = ANSI_GREEN if phase in ("active", "ready") else ANSI_YELLOW
    badge = style_text(f"[{phase.upper()}]", badge_color, enabled=color)
    owner_text = f"owner {owner}" if owner else "idle"
    header = f"{title}  {badge}  {owner_text}"
    if peak_currents_ma is not None:
        header += f"{sep}1s peak (mA)"

    rate_label = style_text(f"{'Rate':<6}", ANSI_CYAN, enabled=color)
    rate_line = (
        f"  {rate_label} {f'loop {loop_hz:5.1f}/{target_hz} Hz':<16}"
        f"{sep}overruns {overruns}  drop {dropped}  rej {rejected}"
    )
    lines = [header, rate_line]

    if peak_currents_ma is not None:
        best_motor: str | None = None
        best_value: float | None = None
        best_abs = -1.0
        for motor in model.actuators:
            raw = peak_currents_ma.get(motor.name)
            if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
                continue
            value = float(raw)
            if not math.isfinite(value):
                continue
            if abs(value) > best_abs:
                best_abs = abs(value)
                best_motor = motor.name
                best_value = value
        peak_text = (
            f"{short_motor_label(best_motor)} {best_value:+.0f}mA"
            if best_motor is not None and best_value is not None
            else "n/a"
        )

        def _fmt_ma(name: str) -> str:
            raw = peak_currents_ma.get(name)
            if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
                return "n/a"
            value = float(raw)
            return "n/a" if not math.isfinite(value) else f"{value:+.0f}"

        lift_val = _fmt_ma("lift_axis")
        lift_text = f"{lift_val}mA" if lift_val != "n/a" else "n/a"
        base_parts = [
            f"{_CURRENT_SHORT_LABELS.get(motor.name, motor.name)}:{_fmt_ma(motor.name)}"
            for motor in model.actuators
            if motor.name.startswith("base_")
        ]
        base_text = " ".join(base_parts) if base_parts else "n/a"
        peak_label = style_text(f"{'Peak':<6}", ANSI_CYAN, enabled=color)
        lines.append(
            f"  {peak_label} {peak_text:<16}{sep}lift {lift_text:<7}{sep}base {base_text}"
        )

        for side_label, prefix in (("Left", "arm_left_"), ("Right", "arm_right_")):
            items = [
                f"{_CURRENT_SHORT_LABELS.get(m.name.removeprefix(prefix), m.name)}:"
                f"{_fmt_ma(m.name)}"
                for m in model.actuators
                if m.name.startswith(prefix)
            ]
            if items:
                arm_label = style_text(f"{side_label:<6}", ANSI_CYAN, enabled=color)
                lines.append(f"  {arm_label} {' '.join(items)}")

    if timing_averages_ms is not None:
        time_label = style_text(f"{'Time':<6}", ANSI_CYAN, enabled=color)
        lines.append(
            f"  {time_label} obs {timing_averages_ms.get('robot_observation', 0.0):.1f} | "
            f"act {timing_averages_ms.get('robot_action', 0.0):.1f} | "
            f"bus L {timing_averages_ms.get('left_bus', 0.0):.1f} "
            f"R {timing_averages_ms.get('right_bus', 0.0):.1f} | "
            f"send {timing_averages_ms.get('response_send', 0.0):.1f} | "
            f"loop {timing_averages_ms.get('loop', 0.0):.1f} ms"
        )
    if camera_summaries:
        cams_label = style_text(f"{'Cams':<6}", ANSI_CYAN, enabled=color)
        lines.append(f"  {cams_label} {' | '.join(camera_summaries)}")
    return lines


class RecordingCameraBuffer:
    """Deployed per-recording pairing over bounded, nonblocking JPEG histories.

    Each camera supplies read_frame_history(): (Host monotonic timestamp, JPEG).
    Camera capture and JPEG encoding must happen outside the control thread.
    Timestamps describe camera read completion, not a hardware exposure clock.
    """

    MAX_SESSIONS = 8
    MAX_AGE_S = 0.1
    MAX_SKEW_S = 1 / 30

    def __init__(self) -> None:
        self._cursors: OrderedDict[tuple[bytes, bytes], dict[str, float]] = OrderedDict()

    def select(self, histories, identity: bytes, token: bytes, *, now: float) -> dict:
        parts = token.split(b":")
        if len(parts) != 3 or parts[-1] != b"record" or not 0 < len(parts[1]) <= 64:
            raise ProtocolError("Invalid recording request token")
        key = (identity, parts[1])
        if key not in self._cursors:
            self._cursors[key] = dict.fromkeys(histories, now)
        self._cursors.move_to_end(key)
        while len(self._cursors) > self.MAX_SESSIONS:
            self._cursors.popitem(last=False)
        cursor = self._cursors[key]
        queues = {
            name: deque(
                (stamp, jpeg)
                for stamp, jpeg in history
                if cursor.get(name, now) < stamp <= now and now - stamp <= self.MAX_AGE_S
            )
            for name, history in histories.items()
        }
        while queues and all(queues.values()):
            anchor_name = next(iter(queues))
            anchor = queues[anchor_name][0][0]
            if any(queue[-1][0] < anchor for queue in queues.values()):
                break
            candidates = {
                name: min(queue, key=lambda item: abs(item[0] - anchor))
                for name, queue in queues.items()
            }
            stamps = [item[0] for item in candidates.values()]
            if max(stamps) - min(stamps) <= self.MAX_SKEW_S:
                cursor.update({name: pair[0] for name, pair in candidates.items()})
                return candidates
            queues[anchor_name].popleft()
        return {}


class NativeHost:
    """Own configured devices and serve the deployed command/state protocol.

    Low-level start() opens and inspects existing hardware settings, without calibration
    writes, torque enable or homing. A verified lift reference is a separate local
    task; unknown height is never reported as zero. This is not a hard-real-time
    scheduler or an authentication boundary: bind only on a trusted robot network.
    runtime.startup.open_host supplies the complete calibrated startup sequence.

    Cameras are owned cache producers with start/close/read_frame_history methods.
    read_frame_history must return at most eight timestamp/JPEG pairs immediately,
    without device I/O, waiting for frames, or encoding work.
    """

    PERIOD_S = 1 / 50

    def __init__(
        self,
        model: RobotModel,
        devices: Mapping,
        joints: Sequence[ArmJointSpec],
        lift: LiftAxisSpec,
        *,
        cameras: Mapping | None = None,
        bind_host: str = "127.0.0.1",
        command_port: int = 5555,
        state_port: int = 5556,
        camera_port: int = 5557,
        motor_calibrations: Mapping[str, MotorCalibration] | None = None,
        reference_calibration: Mapping | None = None,
        right_arm_pid: str = "default",
        right_arm_feedforward: PositionFeedforward | None = None,
    ) -> None:
        if not isinstance(model, RobotModel):
            raise TypeError("Expected RobotModel")
        if (
            not isinstance(bind_host, str)
            or not bind_host
            or any(c.isspace() or c in "/:[]" for c in bind_host)
        ):
            raise ValueError("Provide a bind IPv4 address or hostname")
        for port in (command_port, state_port, camera_port):
            if type(port) is not int or not 1 <= port <= 65535:
                raise ValueError("Ports must be integers in [1, 65535]")
        if command_port == state_port:
            raise ValueError("Command and state ports must differ")
        if cameras and camera_port in (command_port, state_port):
            raise ValueError("Camera, command and state ports must differ")
        actual = [motor for device in devices.values() for motor in device.actuators]
        if len(actual) != len(model.actuators) or set(actual) != set(model.actuators):
            raise ValueError("Devices must match the complete configured robot model")
        self._joints = {spec.actuator.name: spec for spec in joints}
        arm_names = {m.name for m in model.actuators if m.name.startswith("arm_")}
        self._arm_buses = {
            name: device for device in devices.values() for name in device.position_units
        }
        position_units = {
            name: device.position_units[name] for name, device in self._arm_buses.items()
        }
        if set(self._joints) != arm_names or set(position_units) != arm_names:
            raise ValueError("Provide physical calibration and wire units for every arm joint")
        by_name = {motor.name: motor for motor in model.actuators}
        if (
            lift.actuator != by_name["lift_axis"]
            or lift.lead_m_per_revolution != model.lift_lead_m_per_rev
        ):
            raise ValueError("Lift specification does not match the robot model")
        self.model = model
        self._motor_buses = dict(devices)
        self._keys = command_target_keys(model.model_id) | {IDLE_LEASE}
        insets = {}
        if reference_calibration is not None:
            from alohamini.model.joint_spec import ModelJointSpecification

            spec = ModelJointSpecification.from_model(model)
            if not spec.matches_arm_signature(reference_calibration.get("specification_sha256")):
                raise ValueError("Reference calibration differs from the model joint specification")
            insets = {
                row.host_field.removesuffix(".pos"): row.command_inset
                for row in spec.joints.values() if row.unit == "rad"
            }
        self.control = RobotController(
            ArmController(
                devices,
                joints,
                command_insets_rad=insets,
                position_feedforward=right_arm_feedforward,
            ),
            BaseLiftController(
                devices,
                wheels=tuple(by_name[f"base_{side}_wheel"] for side in ("left", "back", "right")),
                kinematics=OmniBaseKinematics(model.wheel_radius_m, model.base_radius_m),
                lift=lift,
            ),
        )
        self.supervisor = HostSupervisor(
            devices,
            model.actuators,
            control=self.control,
            max_transient_feedback_misses=2,
            max_transient_feedback_gap_s=0.10,
        )
        self._cameras = dict(cameras or {})
        if len(self._cameras) > 16 or any(
            not isinstance(name, str) or not name or len(name) > 64 or name.startswith("_")
            for name in self._cameras
        ):
            raise ValueError("Provide at most 16 named cameras")
        self._camera_buffer = RecordingCameraBuffer()
        self._rgbd_heights = (
            deque(maxlen=8)
            if any(
                getattr(getattr(camera, "config", None), "realsense_depth", False) is True
                for camera in self._cameras.values()
            )
            else None
        )
        self._camera_stream = (
            CameraStreamPublisher(
                self._cameras,
                port=camera_port,
                bind_host=bind_host,
                host_session_id=self.supervisor.status.host_session_id,
                lift_at_capture=self._lift_at_capture if self._rgbd_heights is not None else None,
            )
            if self._cameras
            else None
        )
        self._attempted_cameras = []
        self._context = self._commands = self._states = None
        self._endpoints = (f"tcp://{bind_host}:{command_port}", f"tcp://{bind_host}:{state_port}")
        self._used = self._started = self._closed = False
        self._thread = threading.get_ident()
        self._last_identity = None
        self._accepted_at = None
        self._requested = {}
        # A short applied-only history is independent of command ownership and rejection handling.
        self._applied_actions = deque(maxlen=8)
        self._last_error = None
        self._rejected = self._dropped_responses = self._overruns = 0
        # Diagnostics only; the supervisor remains the sole watchdog authority.
        self._watchdog_last_applied_s = None
        self._watchdog_rejected_baseline = 0
        self._pending_responses = deque()
        self._sequence = 0
        self.timing_ms: dict[str, float] = {}
        # Report the profiles owned by the buses, including the slower grippers.
        # The legacy summary is scoped to ordinary arm joints; per-motor values
        # remain authoritative when a caller configures different joint profiles.
        profiles = {
            name: device.position_profiles[name] for name, device in self._arm_buses.items()
        }
        arm_profiles = {
            profile for name, profile in profiles.items() if not name.endswith("_gripper")
        }
        arm_profile = {
            "motor_names": [name for name in profiles if not name.endswith("_gripper")]
        }
        if len(arm_profiles) == 1:
            profile = next(iter(arm_profiles))
            arm_profile.update(
                arm_goal_velocity=profile.goal_velocity, arm_acceleration=profile.acceleration
            )
        if right_arm_pid != "default" or right_arm_feedforward is not None:
            arm_profile.update(
                right_arm_pid=right_arm_pid, right_arm_gravity=right_arm_feedforward is not None
            )
        self._metadata = {
            "schema_version": 1,
            "robot_model": model.model_id,
            "cameras": list(self._cameras),
            "arm_profile": arm_profile,
            "lift_axis": {
                "soft_min_mm": 0.0,
                "soft_max_mm": 600.0,
                "descent_floor_mm": 5.0,
                "ticks_per_revolution": 4096,
                "lead_mm_per_revolution": lift.lead_m_per_revolution * 1000,
                "direction_sign": lift.direction,
            },
            "motors": {
                name: {
                    "id": self._joints[name].actuator.motor_id,
                    "model": self._joints[name].actuator.motor_model,
                    **asdict(units),
                }
                for name, units in position_units.items()
            },
        }
        if motor_calibrations is not None:
            if motor_calibrations.keys() != by_name.keys():
                raise ValueError("Metadata calibration must cover the complete robot")
            for name, motor in by_name.items():
                calibration = motor_calibrations[name]
                if (
                    not isinstance(calibration, MotorCalibration)
                    or calibration.id != motor.motor_id
                ):
                    raise ValueError(f"Metadata calibration identity mismatch: {name}")
                normalization = (
                    position_units[name].normalization
                    if name in position_units
                    else "degrees"
                    if name == "lift_axis"
                    else "range_m100_100"
                )
                units = calibration.position_units(normalization)
                if name in position_units and units != position_units[name]:
                    raise ValueError(f"Metadata calibration range/direction mismatch: {name}")
                self._metadata["motors"][name] = {
                    "id": motor.motor_id,
                    "model": motor.motor_model,
                    **asdict(units),
                    "homing_offset": calibration.homing_offset,
                }
        if reference_calibration is not None:
            self._metadata["reference_calibration"] = deepcopy(dict(reference_calibration))
        for name, profile in profiles.items():
            self._metadata["motors"][name]["motion_profile"] = asdict(profile)
        self._software = dict(software_identity())
        self._target_source = "startup"

    def _check_thread(self) -> None:
        if threading.get_ident() != self._thread:
            raise RuntimeError("Host must run on its owning thread")

    def begin_lift_homing(self) -> None:
        """Schedule local startup homing; run/step keeps servicing feedback and ZMQ.

        Devices must already be configured and enabled by the local startup flow.
        This is not exposed as a remote command. Clear the mechanical descent path
        before calling; current contact cannot identify a physical limit switch.
        """
        self._check_thread()
        status = self.supervisor.status
        if (
            not self._started
            or self._closed
            or status.phase not in (HostPhase.STARTING, HostPhase.READY)
            or status.control_owner is not None
        ):
            raise RuntimeError("Lift homing requires an idle local Host startup")
        self.control.begin_lift_homing()

    def __enter__(self) -> NativeHost:
        self.start()
        return self

    def __exit__(self, _exc_type, exc, _traceback) -> None:
        if exc is None:
            self.close()
        else:
            self._close_after_error(exc)

    def _close_after_error(self, primary: BaseException) -> None:
        """Report cleanup failures without replacing the operation that failed first."""
        try:
            self.close()
        except BaseException as cleanup:
            if not isinstance(primary, Exception):
                primary.add_note(f"Host cleanup failed: {cleanup}")
                logger.error("Host cleanup failed: %s", cleanup)
            elif not isinstance(cleanup, Exception):
                cleanup.add_note(f"Host failed: {type(primary).__name__}: {primary}")
                raise
            else:
                raise RuntimeError(
                    f"Host failed: {type(primary).__name__}: {primary}; cleanup failed: {cleanup}"
                ) from primary

    def start(self) -> None:
        self._check_thread()
        if self._used or self._closed:
            raise RuntimeError("Create a new Host instance for each session")
        self._used = True
        import zmq

        try:
            self._context = zmq.Context()
            self._commands = self._context.socket(zmq.PULL)
            self._states = self._context.socket(zmq.ROUTER)
            for socket in (self._commands, self._states):
                socket.setsockopt(zmq.LINGER, 0)
                socket.setsockopt(zmq.MAXMSGSIZE, 8192)
            self._commands.setsockopt(zmq.CONFLATE, 1)
            self._states.setsockopt(zmq.SNDHWM, 3)
            self._states.setsockopt(zmq.RCVHWM, 3)
            self._states.setsockopt(zmq.ROUTER_MANDATORY, 1)
            self._commands.bind(self._endpoints[0])
            self._states.bind(self._endpoints[1])
            # Bind before opening hardware, so occupied ports cannot leave motors running.
            if self._camera_stream is not None:
                self._camera_stream.start()
            for camera in self._cameras.values():
                self._attempted_cameras.append(camera)
                camera.start()
            self.supervisor.start()
            self._started = True
        except BaseException as exc:
            self._close_after_error(exc)
            raise

    def close(self, *, hold_positions: bool = True) -> None:
        self._check_thread()
        if self._closed:
            return
        self._closed = True
        errors = []
        try:
            # Mechanical cleanup precedes camera or network cleanup.
            status = self.supervisor.close(hold_positions=hold_positions)
            if status.cleanup_failures:
                errors.append(
                    RuntimeError(
                        "; ".join(
                            f"{failure.source_id}.{failure.operation}: {failure.error}"
                            for failure in status.cleanup_failures
                        )
                    )
                )
        except BaseException as exc:
            errors.append(exc)
        if self._camera_stream is not None:
            try:
                self._camera_stream.close()
            except BaseException as exc:
                errors.append(exc)
        for camera in self._attempted_cameras:
            try:
                camera.close()
            except BaseException as exc:
                errors.append(exc)
        for socket in (self._commands, self._states):
            if socket is not None:
                try:
                    socket.close(linger=0)
                except BaseException as exc:
                    errors.append(exc)
        if self._context is not None:
            try:
                self._context.term()
            except BaseException as exc:
                errors.append(exc)
        self._pending_responses.clear()
        # Preserve interrupts, but only after every resource has been attempted.
        for error in errors:
            if not isinstance(error, Exception):
                raise error
        if errors:
            raise RuntimeError("Host cleanup failed: " + "; ".join(map(str, errors))) from errors[0]

    @staticmethod
    def _receive(socket, *, max_frames: int) -> list[bytes] | None:
        import zmq

        try:
            first = socket.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
            return None
        parts = [first]
        while socket.getsockopt(zmq.RCVMORE):
            if len(parts) >= max_frames:
                # Cannot drain an unbounded multipart message in the control thread.
                # Fail the session and stop devices instead of blocking supervision.
                raise ProtocolError("Inbound multipart frame count exceeds limit")
            parts.append(socket.recv(flags=zmq.NOBLOCK))
        return parts

    def _submission(self, data: bytes):
        identity, targets = decode_command(data, allowed_targets=self._keys)
        if IDLE_LEASE in targets:
            return IdleLease(identity), targets
        positions = {}
        for bus in self._motor_buses.values():
            positions.update(bus.prepare_position_targets({
                name: targets[f"{name}.pos"]
                for name in bus.position_units
                if f"{name}.pos" in targets
            }))
        # Deployed send_action zeros omitted base axes on every new wire command.
        # This differs intentionally from RobotCommand's explicit partial-target API.
        command = RobotCommand(
            positions,
            BodyVelocity(
                targets.get("x.vel", 0),
                targets.get("y.vel", 0),
                math.radians(targets.get("theta.vel", 0)),
            ),
            targets["lift_axis.height_mm"] / 1000 if "lift_axis.height_mm" in targets else None,
            lift_stop="lift_axis.stop" in targets,
        )
        return self.control.submission(identity, command), targets

    def _wire_positions(self, values: Mapping[str, float]) -> dict[str, float]:
        if not values.keys() <= self._arm_buses.keys():
            raise ValueError("Unknown arm position in controller report")
        positions = {}
        for bus in self._motor_buses.values():
            converted = bus.position_targets_to_units({
                name: values[name] for name in bus.position_units if name in values
            })
            positions.update({f"{name}.pos": value for name, value in converted.items()})
        return positions

    def _record_applied_action(self) -> None:
        """Snapshot controller targets after acceptance, in the recording's physical units."""
        targets = self._wire_positions(self.control.arms.sent_targets)
        base = self.control.base_lift.base_target
        if base is not None:
            body = base.body_velocity
            targets.update({
                "x.vel": body.x_m_s,
                "y.vel": body.y_m_s,
                "theta.vel": math.degrees(body.yaw_rad_s),
            })
        height = self.control.base_lift.lift_target_height_m
        if height is not None:
            targets["lift_axis.height_mm"] = height * 1000
        number = self._applied_actions[-1]["result_id"] + 1 if self._applied_actions else 1
        self._applied_actions.append({"result_id": number, "status": "applied", "targets": targets})

    def _lift_at_capture(self, stamp: float) -> LiftSample | None:
        """Camera thread. Only use feedback received on or before this camera read."""
        limits = self._metadata["lift_axis"]
        lo, hi = limits["soft_min_mm"] / 1000, limits["soft_max_mm"] / 1000
        for received, height in reversed(tuple(self._rgbd_heights)):
            if received <= stamp:
                if (
                    stamp - received <= MAX_LIFT_AGE_S
                    and lo - LIFT_FEEDBACK_TOLERANCE_M - 1e-12
                    <= height
                    <= hi + LIFT_FEEDBACK_TOLERANCE_M + 1e-12
                ):
                    return LiftSample(self.model.model_id, height, lo, hi, stamp - received)
                break
        return None

    def _payload(self, result: CycleResult) -> dict:
        status = result.status
        feedback_valid = result.feedback_valid and status.phase in (
            HostPhase.READY,
            HostPhase.ACTIVE,
        )
        holds = {
            name.removesuffix(".pos"): value
            for name, value in self._wire_positions(self.control.arms.contact_holds).items()
        }
        motors, positions, currents = {}, {}, {}
        for batch in result.feedback:
            # Fault reports can contain a batch whose source identity failed
            # supervision. Route available registers by installed motor names,
            # as before, without trusting that source or hiding the Host fault.
            for bus in self._motor_buses.values():
                normalized = bus.feedback_positions(batch)
                positions.update({f"{name}.pos": value for name, value in normalized.items()})
            for name, sample in batch.samples.items():
                motors[name] = {
                    **sample.registers,
                    "packet_error": sample.packet_error,
                    "sample_started_s": batch.request_started_s,
                    "sample_finished_s": batch.received_s,
                    "field_errors": dict(sample.field_errors),
                }
                if sample.current_a is not None:
                    currents[name] = sample.current_a * 1000
                    motors[name]["current_ma"] = currents[name]
        body = self.control.base_lift.measured_base_velocity
        if feedback_valid and body is not None:
            positions.update(
                {
                    "x.vel": body.x_m_s,
                    "y.vel": body.y_m_s,
                    "theta.vel": math.degrees(body.yaw_rad_s),
                }
            )
        height = self.control.base_lift.lift_height_m if feedback_valid else None
        if height is not None:
            positions["lift_axis.height_mm"] = height * 1000
        # Serial replies may arrive in any order; the public state order must not.
        state_keys = [f"{m.name}.pos" for m in self.model.actuators if m.name.startswith("arm_")]
        state_keys += ["x.vel", "y.vel", "theta.vel", "lift_axis.height_mm"]
        positions = {key: positions[key] for key in state_keys if key in positions}
        motors = {m.name: motors[m.name] for m in self.model.actuators if m.name in motors}
        started = min((b.request_started_s for b in result.feedback), default=None)
        finished = max((b.received_s for b in result.feedback), default=None)
        clock_reference = time.monotonic()
        unix_reference = time.time_ns()
        return {
            **positions,
            **{
                f"lift_axis.{key}": value
                for key, value in (
                    self.control.base_lift.lift_calibration_feedback.items()
                    if feedback_valid
                    else {"homed": False}.items()
                )
            },
            "_robot_metadata": self._metadata,
            "_software": self._software,
            "_motor_feedback": {"version": 1, "motors": motors},
            "_host_timing": {
                "state_sequence": self._sequence,
                "state_sample_monotonic_s": finished,
                "state_sample_started_monotonic_s": started,
                "state_sample_finished_monotonic_s": finished,
                "state_sample_unix_ns": (
                    unix_reference - round((clock_reference - (started + finished) / 2) * 1e9)
                    if started is not None
                    else None
                ),
                "host_clock_reference": {"monotonic_s": clock_reference, "unix_ns": unix_reference},
                "camera_capture_monotonic_s": {},
                "clock_id": status.host_session_id,
            },
            "_safety": {
                "version": CONTROL_PROTOCOL_VERSION,
                "sampled_at_monotonic_s": time.monotonic(),
                "phase": status.phase.value,
                "fault": _fault_message(status),
                "current_trip": asdict(status.current_trip) if status.current_trip else None,
                "feedback_valid": feedback_valid,
                "host_session_id": status.host_session_id,
                "control_epoch": status.control_epoch,
                "control_owner": status.control_owner,
                "supports_idle_lease": True,
                "watchdog_events": status.watchdog_events,
                "watchdog_active": self._target_source == "watchdog"
                and status.control_owner is None,
                "command_watchdog_timeout_s": self.supervisor.COMMAND_WATCHDOG_TIMEOUT_S,
                "command": asdict(self._last_identity) if self._last_identity else {},
                "target_source": self._target_source,
                "requested_targets": dict(self._requested),
                "applied_actions": list(self._applied_actions),
                "accepted_targets": self._wire_positions(self.control.arms.sent_targets),
                "accepted_at_monotonic_s": self._accepted_at,
                "joint_holds": {
                    name: value for name, value in holds.items() if not name.endswith("gripper")
                },
                "gripper_holds": {
                    name: value for name, value in holds.items() if name.endswith("gripper")
                },
                "gripper_control": self.control.arms.gripper_status,
                "joint_hold_events": self.control.arms.joint_hold_events,
                "joint_stall_currents_a": self.control.arms.joint_stall_currents_a,
                "currents_ma": currents,
                "lift_reference_valid": height is not None,
                "lift_homing_phase": self.control.base_lift.lift_homing_phase,
                "lift_reference_source": (
                    (
                        "current_contact"
                        if self.control.base_lift.lift_homing_phase == "complete"
                        else "local_reference"
                    )
                    if height is not None
                    else None
                ),
                "rejected_commands": self._rejected,
                "last_command_error": self._last_error,
            },
        }

    def _camera_images(self, payload: dict, identity: bytes, token: bytes) -> dict:
        if token.endswith(b":state"):
            return {}
        histories, errors = {}, {}
        now = time.monotonic()
        for name, camera in self._cameras.items():
            camera_started = time.perf_counter()
            try:
                history = tuple(camera.read_frame_history())
                if len(history) > 8:
                    raise ValueError("Camera history exceeds eight frames")
                previous = -math.inf
                for stamp, jpeg in history:
                    if (
                        isinstance(stamp, bool)
                        or not isinstance(stamp, (int, float))
                        or not math.isfinite(stamp)
                        or not previous < stamp <= now
                        or not isinstance(jpeg, bytes)
                        or not 0 < len(jpeg) <= 8 * 1024 * 1024
                    ):
                        raise ValueError("Invalid timestamp/JPEG history")
                    previous = stamp
                histories[name] = history
            except Exception as exc:
                histories[name] = ()
                errors[name] = str(exc)
            finally:
                self.timing_ms[f"camera_cache_{name}"] = (
                    time.perf_counter() - camera_started
                ) * 1e3
        if token.endswith(b":record"):
            selected = self._camera_buffer.select(histories, identity, token, now=now)
            payload["_camera_buffer"] = {"version": 1, "pending": bool(histories) and not selected}
        else:
            selected = {
                name: history[-1]
                for name, history in histories.items()
                if history and now - history[-1][0] <= 0.5
            }
        payload["_host_timing"]["camera_capture_monotonic_s"] = {
            name: pair[0] for name, pair in selected.items()
        }
        states = {}
        details = {}
        for name, camera in self._cameras.items():
            health = self._camera_health(camera, now)
            if health is not None:
                cam_state, cam_detail = health
                if name in errors and cam_state in ("ready", "starting", "waking"):
                    cam_state = "error"
                    cam_detail = errors[name]
                states[name] = cam_state
                if cam_detail:
                    details[name] = cam_detail
            elif name in errors:
                states[name] = "error"
                details[name] = errors[name]
            elif name in selected:
                states[name] = "ready"
            else:
                states[name] = "unavailable"
        payload["_camera_status"] = {
            "unavailable": [
                name
                for name in histories
                if not histories[name] or now - histories[name][-1][0] > 0.5
            ],
            "errors": errors,
            "states": states,
            **({"details": details} if details else {}),
        }
        return {name: pair[1] for name, pair in selected.items()}

    def step(self) -> CycleResult:
        """One control cycle: at most one command and one observation request."""
        self._check_thread()
        if not self._started or self._closed:
            raise RuntimeError("Host must be started")

        self.timing_ms = {}
        try:
            request_started = time.perf_counter()
            request = (
                self._receive(self._states, max_frames=2)
                if len(self._pending_responses) < 8
                else None
            )
            request_done = time.perf_counter()
            submission, targets = None, {}

            def poll_command():
                nonlocal submission, targets
                command_started = time.perf_counter()
                message = self._receive(self._commands, max_frames=1)
                if message is not None:
                    try:
                        submission, targets = self._submission(message[0])
                    except (ProtocolError, ValueError) as exc:
                        self._rejected += 1
                        self._last_error = str(exc)
                self.timing_ms["command"] = (time.perf_counter() - command_started) * 1e3
                return submission

            self.timing_ms["request_poll"] = (request_done - request_started) * 1e3
            before = self.control.arms.sent_targets
            watchdog_events = self.supervisor.status.watchdog_events
            result = self.supervisor.cycle(poll_command=poll_command)
            if self._rgbd_heights is not None:
                height = self.control.base_lift.lift_height_m
                if (
                    height is None
                    or not result.feedback_valid
                    or result.status.phase not in (HostPhase.READY, HostPhase.ACTIVE)
                ):
                    self._rgbd_heights.clear()
                else:
                    for batch in result.feedback:
                        if "lift_axis" in batch.samples:
                            self._rgbd_heights.append((batch.received_s, height))
                            break
            self.timing_ms.update(self.supervisor.timing_ms)
            if self.control.arms.sent_targets and (
                result.command_applied or before != self.control.arms.sent_targets
            ):
                self._accepted_at = time.monotonic()
                self._target_source = "command" if result.command_applied else "protection"
            self._sequence += 1
            if (
                self._last_identity
                and self._last_identity.control_epoch != result.status.control_epoch
            ):
                self._last_identity = None
                self._applied_actions.clear()
                self._requested.clear()
                self._accepted_at = None
                if self._target_source != "idle" or result.status.watchdog_events > watchdog_events:
                    self._target_source = "watchdog"
            if result.command_applied:
                self._last_identity = submission.identity
                if isinstance(submission, IdleLease):
                    self._target_source = "idle"
                    self._requested.clear()
                    self._accepted_at = None
                else:
                    self._target_source = "command"
                    self._record_applied_action()
                    self._requested.update(targets)
                    self._requested.update(
                        {key: targets.get(key, 0.0) for key in ("x.vel", "y.vel", "theta.vel")}
                    )
                self._last_error = None
                self._watchdog_last_applied_s = time.monotonic()
                self._watchdog_rejected_baseline = self._rejected
            elif submission is not None:
                self._rejected += 1
                self._last_error = result.command_error or "Command identity or lease rejected"
            if result.status.watchdog_events > watchdog_events:
                # Include rejections from this cycle. Format only on expiry, after
                # the existing stop operation; no extra network or hardware I/O.
                rejected = self._rejected - self._watchdog_rejected_baseline
                elapsed = (
                    time.monotonic() - self._watchdog_last_applied_s
                    if self._watchdog_last_applied_s is not None
                    else float("nan")
                )
                logger.warning(
                    "Host command watchdog expired; stopping motion; "
                    "reason=%s; since_last_applied=%.3fs; timeout=%.3fs; "
                    "rejected_since_last_applied=%d; last_rejection=%s",
                    "commands rejected" if rejected else "no new command received",
                    elapsed,
                    self.supervisor.COMMAND_WATCHDOG_TIMEOUT_S,
                    rejected,
                    self._last_error if rejected else "none",
                )
            if request is not None:
                if len(request) == 2 and 0 < len(request[1]) <= 256:
                    identity, token = request
                    payload = self._payload(result)
                    try:
                        images = self._camera_images(payload, identity, token)
                    except ProtocolError:
                        images = {}
                        payload["_camera_status"] = {"error": "Invalid recording request"}
                    pack_started = time.perf_counter()
                    try:
                        reply = encode_reply(payload, images)
                    except ProtocolError as exc:
                        if not images:
                            raise
                        # A large image group must not interrupt motor supervision.
                        # State serialization errors remain fatal if this also fails.
                        payload["_host_timing"]["camera_capture_monotonic_s"] = {}
                        payload["_camera_status"] = {
                            "unavailable": list(self._cameras),
                            "error": str(exc),
                        }
                        if token.endswith(b":record"):
                            payload["_camera_buffer"] = {"version": 1, "pending": True}
                        reply = encode_reply(payload, {})
                    self.timing_ms["response_pack"] = (time.perf_counter() - pack_started) * 1e3
                    self._pending_responses.append([identity, token, *reply])
            send_started = time.perf_counter()
            self._flush_responses()
            self.timing_ms["response_send"] = (time.perf_counter() - send_started) * 1e3
            return result
        except BaseException as exc:
            self._close_after_error(exc)
            raise

    def _flush_responses(self) -> None:
        """Retry bounded replies without blocking control or other clients."""
        import zmq

        for _ in range(len(self._pending_responses)):
            parts = self._pending_responses.popleft()
            try:
                self._states.send_multipart(parts, flags=zmq.NOBLOCK)
            except zmq.ZMQError as exc:
                if exc.errno == zmq.EAGAIN:
                    self._pending_responses.append(parts)
                elif exc.errno == zmq.EHOSTUNREACH:
                    self._dropped_responses += 1
                else:
                    raise

    @staticmethod
    def _camera_health(camera, now: float) -> tuple[str, str | None] | None:
        status_fn = getattr(camera, "status", None)
        if not callable(status_fn):
            return None
        try:
            result = status_fn(now=now)
        except Exception:
            return None
        if (
            isinstance(result, tuple)
            and len(result) == 2
            and isinstance(result[0], str)
            and (result[1] is None or isinstance(result[1], str))
        ):
            return result
        return None

    def _log_camera_startup_summary(self) -> None:
        """Log a non-blocking snapshot of camera readiness when Host enters ready state."""
        if not self._cameras:
            return
        now = time.monotonic()
        parts = []
        all_ready = True
        degraded = False
        for name, camera in self._cameras.items():
            health = self._camera_health(camera, now)
            cam_state, cam_detail = health if health is not None else ("ready", None)
            if cam_state != "ready":
                all_ready = False
                if cam_state not in ("starting", "waking"):
                    degraded = True
                parts.append(
                    f"{name}={cam_state} ({cam_detail})" if cam_detail else f"{name}={cam_state}"
                )
            else:
                parts.append(f"{name}=ready")
        if all_ready:
            logger.info("Cameras ready: %s", ", ".join(self._cameras))
        elif degraded:
            logger.warning("Camera status: %s", ", ".join(parts))
        else:
            logger.info("Camera status: %s", ", ".join(parts))

    def run(
        self,
        stop_event: threading.Event | None = None,
        *,
        profile_timing: bool = False,
        print_currents: bool = False,
    ) -> None:
        """Run at 50 Hz without catch-up bursts; faults and exceptions end the session."""
        if type(profile_timing) is not bool or type(print_currents) is not bool:
            raise ValueError("profile_timing and print_currents must be booleans")
        stop = stop_event if stop_event is not None else threading.Event()
        try:
            if not self._started:
                self.start()
            deadline = time.monotonic()
            timing_report_start_t = time.perf_counter()
            current_report_start_t = timing_report_start_t
            timing_loop_count = timing_command_count = 0
            panel_loop_count = 0
            timing_totals_ms: dict[str, float] = {}
            action_timing_totals_ms: dict[str, float] = {}
            current_peaks_ma: dict[str, float] = {}
            camera_report_stats = {}
            panel = LivePanel() if (print_currents or profile_timing) else None
            use_panel = bool(panel is not None and panel.is_interactive())
            homing_phase = self.control.base_lift.lift_homing_phase
            if homing_phase is None:
                self._log_camera_startup_summary()
                logger.info("Waiting for commands...")
            while not stop.is_set():
                loop_start_t = time.perf_counter()
                result = self.step()
                if result.status.phase is HostPhase.FAULT:
                    raise RuntimeError(_fault_message(result.status))
                phase = self.control.base_lift.lift_homing_phase
                if phase != homing_phase:
                    if phase == "complete":
                        logger.info("Lift axis homed to 0mm.")
                        self._log_camera_startup_summary()
                        logger.info("Waiting for commands...")
                    homing_phase = phase
                now = time.monotonic()
                deadline += self.PERIOD_S
                if now > deadline:
                    missed = math.floor((now - deadline) / self.PERIOD_S) + 1
                    self._overruns += missed
                    deadline += missed * self.PERIOD_S
                sleep_started = time.perf_counter()
                stop.wait(max(0.0, deadline - time.monotonic()))
                loop_done_t = time.perf_counter()
                if not print_currents and not profile_timing:
                    continue
                panel_loop_count += 1
                if print_currents and result.feedback_valid:
                    for batch in result.feedback:
                        for name, sample in batch.samples.items():
                            if sample.current_a is None:
                                continue
                            ma = sample.current_a * 1000.0
                            if name not in current_peaks_ma or abs(ma) > abs(
                                current_peaks_ma[name]
                            ):
                                current_peaks_ma[name] = ma
                if profile_timing:
                    # Accumulate per-cycle timings and emit averages once per second.
                    loop_timings_ms = {
                        **self.timing_ms,
                        "sleep": (loop_done_t - sleep_started) * 1e3,
                        "loop": (loop_done_t - loop_start_t) * 1e3,
                    }
                    for name, value_ms in loop_timings_ms.items():
                        timing_totals_ms[name] = timing_totals_ms.get(name, 0.0) + value_ms
                    timing_loop_count += 1
                    if result.command_applied:
                        action_timings = {
                            **self.control.timing_ms,
                            "total": self.timing_ms["robot_action"],
                        }
                        for name, value_ms in action_timings.items():
                            action_timing_totals_ms[name] = (
                                action_timing_totals_ms.get(name, 0.0) + value_ms
                            )
                        timing_command_count += 1
                if use_panel:
                    panel_elapsed_s = loop_done_t - timing_report_start_t
                    if panel_elapsed_s >= 1.0:
                        averages = (
                            {
                                name: total / timing_loop_count
                                for name, total in timing_totals_ms.items()
                            }
                            if profile_timing and timing_loop_count
                            else None
                        )
                        cam_summaries: list[str] = []
                        if profile_timing:
                            for name, camera in self._cameras.items():
                                if not hasattr(camera, "timing_stats"):
                                    continue
                                stats = camera.timing_stats()
                                previous = camera_report_stats.get(name, dict.fromkeys(stats, 0))
                                count = stats["frames"] - previous["frames"]
                                if count > 0:
                                    encode = (stats["encode_ms"] - previous["encode_ms"]) / count
                                    cam_fps = count / panel_elapsed_s
                                    cam_summaries.append(
                                        f"{name} {cam_fps:.0f}FPS ({encode:.1f}ms)"
                                    )
                                camera_report_stats[name] = stats
                        panel.render(
                            format_host_panel(
                                self.model,
                                phase=result.status.phase.value,
                                owner=result.status.control_owner,
                                loop_hz=panel_loop_count / panel_elapsed_s,
                                overruns=self._overruns,
                                dropped=self._dropped_responses,
                                rejected=self._rejected,
                                peak_currents_ma=current_peaks_ma if print_currents else None,
                                timing_averages_ms=averages,
                                camera_summaries=cam_summaries,
                                color=panel.supports_color(),
                            )
                        )
                        current_peaks_ma.clear()
                        timing_report_start_t = loop_done_t
                        current_report_start_t = loop_done_t
                        panel_loop_count = timing_loop_count = timing_command_count = 0
                        timing_totals_ms.clear()
                        action_timing_totals_ms.clear()
                    continue
                if print_currents and loop_done_t - current_report_start_t >= 1.0:
                    print(
                        format_host_currents_report(self.model, current_peaks_ma),
                        flush=True,
                    )
                    current_peaks_ma.clear()
                    current_report_start_t = loop_done_t
                if not profile_timing:
                    continue
                timing_elapsed_s = loop_done_t - timing_report_start_t
                if timing_elapsed_s >= 1.0:
                    averages = {
                        name: total / timing_loop_count for name, total in timing_totals_ms.items()
                    }
                    image_text = " ".join(
                        f"{name}={value:.1f}"
                        for name, value in averages.items()
                        if name.startswith("camera_cache_")
                    )
                    # A bus read now includes positions, base/lift and currents;
                    # reporting separate old read costs would double-count it.
                    print(
                        f"[HOST TIMING avg ms/loop] Hz={timing_loop_count / timing_elapsed_s:.1f} "
                        f"cmd={averages.get('command', 0.0):.1f} "
                        f"robot_obs={averages.get('robot_observation', 0.0):.1f} "
                        f"robot_action={averages.get('robot_action', 0.0):.1f} "
                        f"left_bus={averages.get('left_bus', 0.0):.1f} "
                        f"right_bus={averages.get('right_bus', 0.0):.1f} {image_text} "
                        f"pack={averages.get('response_pack', 0.0):.1f} "
                        f"send={averages.get('response_send', 0.0):.1f} "
                        f"sleep={averages['sleep']:.1f} loop={averages['loop']:.1f} "
                        f"overruns={self._overruns} dropped={self._dropped_responses} "
                        f"rejected={self._rejected}",
                        flush=True,
                    )
                    if timing_command_count:
                        action_averages = {
                            name: total / timing_command_count
                            for name, total in action_timing_totals_ms.items()
                        }
                        action_text = " ".join(
                            f"{name}={value:.1f}" for name, value in action_averages.items()
                        )
                        print(
                            f"[HOST ACTION avg ms/control-cycle] n={timing_command_count} "
                            f"{action_text}",
                            flush=True,
                        )
                    # JPEG work is asynchronous: report per-frame worker cost,
                    # never charge it to the Host thread's loop latency.
                    for name, camera in self._cameras.items():
                        if not hasattr(camera, "timing_stats"):
                            continue
                        stats = camera.timing_stats()
                        previous = camera_report_stats.get(name, dict.fromkeys(stats, 0))
                        count = stats["frames"] - previous["frames"]
                        if count > 0:
                            capture = (stats["capture_ms"] - previous["capture_ms"]) / count
                            encode = (stats["encode_ms"] - previous["encode_ms"]) / count
                            print(
                                f"[HOST CAMERA avg ms/frame][{name}] n={count} "
                                f"capture={capture:.1f} encode={encode:.1f}",
                                flush=True,
                            )
                        stream_count = stats.get("stream_frames", 0) - previous.get(
                            "stream_frames", 0
                        )
                        if stream_count > 0:
                            stream_encode = (
                                stats["stream_encode_ms"] - previous.get("stream_encode_ms", 0)
                            ) / stream_count
                            print(
                                f"[HOST CAMERA STREAM avg ms/frame][{name}] n={stream_count} "
                                f"encode={stream_encode:.1f}",
                                flush=True,
                            )
                        camera_report_stats[name] = stats
                    timing_report_start_t = loop_done_t
                    timing_loop_count = timing_command_count = 0
                    timing_totals_ms.clear()
                    action_timing_totals_ms.clear()
        except BaseException as exc:
            if "panel" in locals() and panel is not None:
                panel.finish()
            self._close_after_error(exc)
            raise
        else:
            if "panel" in locals() and panel is not None:
                panel.finish()
            self.close()

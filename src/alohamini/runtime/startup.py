# SPDX-License-Identifier: Apache-2.0
# Device defaults and startup sequence adapted from AlohaMini.configure/connect.
"""Assemble and start the robot from installed motor calibration."""

import logging
import math
import shlex
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from alohamini.calibration.procedure import ensure_calibration
from alohamini.calibration.reference import load_reference_profile
from alohamini.calibration.servo import load_motor_calibration
from alohamini.hardware.camera import CameraConfig, OpenCVCamera
from alohamini.hardware.feetech_device import (
    CalibrationMismatchError,
    FeetechBusDevice,
    PositionMotionProfile,
)
from alohamini.model import get_robot_model
from alohamini.paths import WorkspacePaths
from alohamini.runtime.arm_contact import (
    ArmJointSpec,
    GripperContactCalibration,
    JointContactCalibration,
)
from alohamini.runtime.host import NativeHost
from alohamini.runtime.lift_control import LiftAxisSpec
from alohamini.runtime.right_arm import TUNED_RIGHT_PID, right_arm_feedforward

logger = logging.getLogger(__name__)

_ARM_MOTION_PROFILE = PositionMotionProfile(goal_velocity=2400, acceleration=120)
_GRIPPER_MOTION_PROFILE = PositionMotionProfile(goal_velocity=2000, acceleration=100)


def arm_coordinates(motors, calibrations, use_degrees=False):
    """Share calibrated limits, gripper endpoints and action units with local arms."""
    joints, units = [], {}
    for motor in motors:
        calibration = calibrations[motor.name]
        gripper = motor.name.rsplit("_", 1)[-1] == "gripper"
        normalization = "range_0_100" if gripper else "degrees" if use_degrees else "range_m100_100"
        wire = calibration.position_units(normalization)
        encoder = calibration.encoder_calibration()
        # Inversion belongs to wire conversion, not a second encoder inversion.
        contact = (
            GripperContactCalibration(
                encoder.position_from_tick(wire.to_tick(0)),
                encoder.position_from_tick(wire.to_tick(100)),
            )
            if gripper
            else JointContactCalibration(
                math.tau
                / 4096
                * (4095 / 360 if use_degrees else (wire.range_max - wire.range_min) / 200)
            )
        )
        joints.append(ArmJointSpec(motor, encoder, contact))
        units[motor.name] = wire
    positions = {joint.actuator.name: joint.calibration for joint in joints}
    return joints, units, positions


def open_host(
    robot_model: str,
    *,
    calibration_file: str | Path | None = None,
    left_port: str = "/dev/am_arm_follower_left",
    right_port: str = "/dev/am_arm_follower_right",
    cameras: Mapping[str, CameraConfig] | None = None,
    camera_mjpeg: bool = True,
    use_degrees: bool = False,
    right_arm_pid: str = "default",
    right_arm_gravity: bool = False,
    bind_host: str = "0.0.0.0",
    command_port: int = 5555,
    state_port: int = 5556,
    camera_port: int = 5557,
) -> NativeHost:
    """Open, prepare and enable both buses, then schedule protected lift homing.

    Arms must be supported at rest and the lift descent path must be clear.
    Homing advances in run/step; ordinary commands are rejected until it finishes.
    The caller owns the returned Host and must run it or close it immediately.
    Bind only on a trusted robot network; ZMQ here does not authenticate clients.

    Calibration is read from the visible workspace or one explicitly supplied
    file. A mismatch requires interactive confirmation before restoring EEPROM
    from that file. cameras={} explicitly selects camera-free operation.
    """
    if robot_model == "alohamini3":
        raise ValueError("AlohaMini3 currently supports standalone arms. Use alohamini arm.")
    if right_arm_pid not in ("default", "tuned") or type(right_arm_gravity) is not bool:
        raise ValueError("Select default or tuned right-arm PID and a boolean gravity setting")
    if type(camera_mjpeg) is not bool:
        raise ValueError("camera_mjpeg must be a boolean")
    if (right_arm_pid == "tuned" or right_arm_gravity) and robot_model != "alohamini2pro":
        raise ValueError("Right-arm tuning is available for AlohaMini2Pro")
    for _ in range(2):
        host = _open_host(
            robot_model,
            calibration_file=calibration_file,
            left_port=left_port,
            right_port=right_port,
            cameras=cameras,
            camera_mjpeg=camera_mjpeg,
            use_degrees=use_degrees,
            right_arm_pid=right_arm_pid,
            right_arm_gravity=right_arm_gravity,
            bind_host=bind_host,
            command_port=command_port,
            state_port=state_port,
            camera_port=camera_port,
        )
        if host is not None:
            return host
    raise CalibrationMismatchError("Calibration changed again during Host startup")


def _open_host(
    robot_model,
    *,
    calibration_file,
    left_port,
    right_port,
    cameras,
    camera_mjpeg,
    use_degrees,
    right_arm_pid,
    right_arm_gravity,
    bind_host,
    command_port,
    state_port,
    camera_port,
) -> NativeHost | None:
    logger.info("Configuring AlohaMini")
    model = get_robot_model(robot_model)
    if type(use_degrees) is not bool:
        raise ValueError("use_degrees must be a boolean")
    if Path(left_port).resolve() == Path(right_port).resolve():
        raise ValueError("Left and right buses must use different serial devices")
    path = (
        WorkspacePaths().calibration_file("robots", "AlohaMiniRobot")
        if calibration_file is None
        else Path(calibration_file).expanduser()
    )
    try:
        calibrations = load_motor_calibration(path, model.actuators)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Calibration not found: {path}. Supply the installed robot's existing JSON "
            f"with --calibration, or run alohamini calibrate robot --robot_model {robot_model}; "
            "do not substitute another robot's calibration."
        ) from exc
    joints, units, positions = arm_coordinates(
        (m for m in model.actuators if m.name.startswith("arm_")), calibrations, use_degrees
    )
    reference_profile = load_reference_profile(path, robot_model)
    pid = TUNED_RIGHT_PID if right_arm_pid == "tuned" else {}
    feedforward = (
        right_arm_feedforward(model, reference_profile, positions, pid)
        if right_arm_gravity else None
    )
    hold_tolerance = (
        math.radians(reference_profile["boundary_policy"]["feedback_tolerance_deg"])
        if reference_profile is not None else 0.0
    )
    devices = {}
    for source, port in (("left", left_port), ("right", right_port)):
        motors = [motor for motor in model.actuators if motor.bus == source]
        devices[source] = FeetechBusDevice(
            port,
            motors,
            position_calibrations={
                m.name: positions[m.name] for m in motors if m.name in positions
            },
            position_units={m.name: units[m.name] for m in motors if m.name in units},
            position_pid={m.name: pid[m.name] for m in motors if m.name in pid},
            hold_tolerance_rad=hold_tolerance,
            position_profiles={
                m.name: (
                    _GRIPPER_MOTION_PROFILE
                    if m.name.endswith("_gripper")
                    else _ARM_MOTION_PROFILE
                )
                for m in motors
                if m.name in positions
            },
            velocity_limits={
                m.name: 1300 if m.name == "lift_axis" else 3000
                for m in motors
                if m.name not in positions
            },
        )
    if cameras is None:
        cameras = {
            name: CameraConfig(f"/dev/am_camera_{name}") for name in model.default_cameras
        }
    if not all(isinstance(config, CameraConfig) for config in cameras.values()):
        raise TypeError("Expected named CameraConfig values")
    if "forward_d435i" in cameras and cameras["forward_d435i"].realsense_serial is None:
        raise ValueError("forward_d435i requires a RealSense serial number")
    cameras = {
        name: replace(config, mjpeg=camera_mjpeg and config.realsense_serial is None)
        for name, config in cameras.items()
    }
    lift = next(m for m in model.actuators if m.name == "lift_axis")
    host = NativeHost(
        model,
        devices,
        joints,
        LiftAxisSpec(lift, model.lift_lead_m_per_rev, -1),
        cameras={name: OpenCVCamera(config) for name, config in cameras.items()},
        bind_host=bind_host,
        command_port=command_port,
        state_port=state_port,
        camera_port=camera_port,
        motor_calibrations=calibrations,
        reference_calibration=reference_profile,
        right_arm_pid=right_arm_pid,
        right_arm_feedforward=feedforward,
    )
    logger.info("Connecting AlohaMini")
    try:
        host.start()
        for device in devices.values():
            device.disable_torque()
        selected = {
            side: {m.name: calibrations[m.name] for m in device.actuators}
            for side, device in devices.items()
        }
        recalibrated = ensure_calibration(devices, selected, {side: path for side in devices})
        if recalibrated:
            # The Host, controllers and buses all captured the old coordinates.
            # Close this torque-off instance before constructing the replacement.
            host.close()
            return None
        for device in devices.values():
            device.prepare({m.name: calibrations[m.name] for m in device.actuators})
        initial_limits = host.control.arms.initial_output_limits
        for device in devices.values():
            limits = {
                m.name: initial_limits[m.name] for m in device.actuators if m.name in initial_limits
            }
            if limits:
                applied = device.initialize_output_limits(limits)
                logger.info(
                    "Gripper motion output limits: %s",
                    ", ".join(f"{name}={value:.1%}" for name, value in applied.items()),
                )
        # No bus is enabled until every bus has a verified safe target.
        for device in devices.values():
            device.stop()
        for device in devices.values():
            device.enable_torque()
        host.begin_lift_homing()
    except BaseException as exc:
        try:
            # Failed preparation/hold is not a valid source for another arm
            # goal. Zero base/lift and unload both buses, including partial enable.
            host.close(hold_positions=False)
        except BaseException as cleanup:
            raise RuntimeError(f"Host startup failed: {exc}; cleanup failed: {cleanup}") from exc
        if isinstance(exc, CalibrationMismatchError):
            recovery = "Restore the selected calibration before restarting Host."
            if path.suffix == ".json":
                command = shlex.join(
                    [
                        "alohamini",
                        "calibrate",
                        "robot",
                        "--robot_model",
                        robot_model,
                        "--calibration_dir",
                        str(path.parent),
                        "--id",
                        path.stem,
                    ]
                )
                recovery += (
                    f"\nSupport both arms and the lift, then run: {command}"
                    "\nPress ENTER to use the existing file; do not choose 'c'."
                )
            raise CalibrationMismatchError(f"{exc}\nCalibration file: {path}\n{recovery}") from exc
        raise
    return host

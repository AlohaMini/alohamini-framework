"""One-pose standalone follower calibration and verified torque-off installation."""

from __future__ import annotations

import hashlib
import sys
from contextlib import closing
from uuid import uuid4

from alohamini.calibration.procedure import _capture
from alohamini.calibration.reference import (
    calibration_bytes,
    json_bytes,
    side_calibration,
)
from alohamini.calibration.servo import load_motor_calibration
from alohamini.hardware.arm_binding import ArmBinding, inspect_arm
from alohamini.hardware.feetech_device import FeetechBusDevice
from alohamini.model.joint_spec import ModelJointSpecification
from alohamini.model.loader import _read_json

_TURN = 4096


def _delta(tick, origin):
    return (tick - origin + 2048) % _TURN - 2048


def _confirm(prompt):
    if not sys.stdin.isatty() or input(prompt + " [ENTER, other input cancels] ").strip():
        raise InterruptedError("Arm calibration cancelled")


def _home_spec(robot_model):
    try:
        return ModelJointSpecification.from_model(robot_model)
    except FileNotFoundError as exc:
        raise ValueError(f"{robot_model} has no installed Home specification") from exc


def calibrate_arm(name, robot_model=None, variant=None, port=None, ids=None):
    """Use the same folded pose, encoder rounding and travel as a whole-robot follower."""
    if robot_model is None:
        robot_model = ArmBinding.load(name).robot_model
    spec = _home_spec(robot_model)
    policy = spec.descriptor["reference_capture"]
    with inspect_arm(name, port, robot_model, variant, ids) as (binding, reader):
        binding.require_control()
        installed = reader.read_calibration()
        _confirm(
            f"Support {name} at Home. Center J1/J5/J6, fold J2/J3/J4 lightly and close "
            "the gripper. Keep still. ENTER writes the Home calibration."
        )
        home = _capture(reader, list(installed), policy)
    # Reconstruct the pre-offset ticks without first resetting EEPROM.
    raw = {n: (tick + installed[n].homing_offset) % _TURN for n, tick in home.items()}
    values, _, _ = side_calibration(spec, "left", binding.motors, raw, leader=False)
    _install(binding, installed, home, values, policy=policy, signature=spec.arm_signature)


def _install(binding, installed, home, values, *, policy, signature):
    binding.require_control()
    path = binding.directory / "motors.json"
    bus = FeetechBusDevice(
        binding.port, binding.motors, position_calibrations={}, velocity_limits={}
    )
    with closing(bus):
        bus.connect(uuid4().hex)
        with bus.calibration_session():
            if bus.read_calibration() != installed:
                raise ValueError("Installed calibration changed before writing")
            names = list(values)
            before = _capture(bus, names, policy)
            if any(abs(_delta(before[n], home[n])) > 6 for n in names):
                raise ValueError("Home moved before calibration")
            bus.write_calibration(values)
            after = _capture(bus, names, policy)
            for n, entry in values.items():
                expected = (before[n] + installed[n].homing_offset - entry.homing_offset) % _TURN
                if abs(after[n] - expected) > 6:
                    raise ValueError(f"{n}: Home readback mismatch")
            payload = calibration_bytes(values)
            profile = dict(
                binding.document(),
                home_signature=signature,
                calibration_sha256=hashlib.sha256(payload).hexdigest(),
            )
            binding.save(
                {path: payload, path.with_suffix(".binding.json"): json_bytes(profile)},
                {path: binding.motors},
            )
    print(f"Calibration verified and saved to {path}. Torque remains off.")


def load_arm_calibration(binding):
    path = binding.directory / "motors.json"
    profile = _read_json(path.with_suffix(".binding.json"))
    if "home_signature" not in profile:
        raise ValueError("Missing arm calibration source")
    signature = profile.pop("home_signature")
    if signature is not None and _home_spec(binding.robot_model).arm_signature != signature:
        raise ValueError("Home specification changed. Recalibrate the arm.")
    digest = profile.pop("calibration_sha256", None)
    if profile != binding.document():
        raise ValueError("Calibration belongs to a different arm")
    values = load_motor_calibration(path, binding.motors)
    if hashlib.sha256(calibration_bytes(values)).hexdigest() != digest:
        raise ValueError("Arm calibration changed since installation")
    return values

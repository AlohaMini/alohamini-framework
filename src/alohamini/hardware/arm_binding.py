"""Standalone arms are identified by USB controller and ordered joint addresses."""

from __future__ import annotations

import re
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from alohamini.calibration.reference import json_bytes, save_bundle
from alohamini.hardware.feetech_device import _MODEL_NUMBERS, StsInspection
from alohamini.hardware.usb_setup import USBController, _matched_ports, _wait_added, usb_ports
from alohamini.model import ActuatorSpec, get_robot_model
from alohamini.model.loader import _read_json
from alohamini.paths import WorkspacePaths


def arm_actuators(robot_model, variant, ids):
    model = get_robot_model(robot_model)
    # The mobile platform repeats the same joint chain on two separate buses.
    chain = [m for m in model.actuators if m.name.startswith("arm_left_")]
    if ids is None:
        ids = tuple(m.motor_id for m in chain)
    if len(ids) != len(chain) or any(type(i) is not int or not 1 <= i <= 253 for i in ids):
        raise ValueError(f"Specify {len(chain)} individual motor IDs in joint order")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate motor IDs on one arm")
    if model.arm_variants and variant not in model.arm_variants:
        raise ValueError(f"Select --variant for {robot_model} from {', '.join(model.arm_variants)}")
    if not model.arm_variants and variant is not None:
        raise ValueError(f"{robot_model} does not support --variant")
    overrides = model.arm_variants.get(variant, {})
    motors = []
    for motor, address in zip(chain, ids, strict=True):
        name = motor.name.removeprefix("arm_left_")
        motors.append(ActuatorSpec(name, "arm", address, overrides.get(name, motor.motor_model)))
    return tuple(motors)


def _directory():
    return WorkspacePaths().calibration / "devices" / "arms"


def _filename(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
        raise ValueError("Use an arm name such as b2_left")
    return _directory() / f"{name}.json"


@dataclass(frozen=True)
class ArmBinding:
    name: str
    controller: USBController
    robot_model: str
    variant: str | None
    ids: tuple[int, ...]
    model_numbers: tuple[int, ...]

    def __post_init__(self):
        _filename(self.name)
        if len(self.model_numbers) != len(self.motors):
            raise ValueError("Missing motor identity")
        for motor, number in zip(self.motors, self.model_numbers, strict=True):
            expected = _MODEL_NUMBERS.get(motor.motor_model)
            # Unqualified B2D drives keep their raw number for read-only measurement.
            # A number shared with a known drive does not qualify it for motion.
            if (
                type(number) is not int
                or not 0 < number < 65535
                or (expected is not None and number != expected)
            ):
                raise ValueError(
                    f"{motor.name} ID {motor.motor_id}: expected {motor.motor_model}, read {number}"
                )

    @property
    def motors(self):
        return arm_actuators(self.robot_model, self.variant, self.ids)

    @property
    def addresses(self):
        return {m.name: m.motor_id for m in self.motors}

    @property
    def directory(self):
        return WorkspacePaths().calibration / "arms" / self.name

    @property
    def port(self):
        return _matched_ports({self.name: self.controller}, usb_ports())[self.name]

    def require_control(self):
        missing = [m.motor_model for m in self.motors if m.motor_model not in _MODEL_NUMBERS]
        if missing:
            raise ValueError(f"Measurement only, unqualified drive models: {', '.join(missing)}")

    def verify(self, reader):
        for motor, number in zip(self.motors, self.model_numbers, strict=True):
            if reader.probe(motor.name)[0] != number:
                raise ValueError(f"Motor changed at {motor.name} ID {motor.motor_id}")

    def save(self, payloads, motor_files):
        """Keep a first binding and the result that established it in one transaction."""
        path = _filename(self.name)
        if not path.exists():
            payloads = {**payloads, path: json_bytes(self.document())}
        elif ArmBinding.load(self.name) != self:
            raise ValueError("Arm binding changed during calibration")
        save_bundle(payloads, motor_files)

    def document(self):
        return dict(
            schema_version=1,
            name=self.name,
            controller=asdict(self.controller),
            robot_model=self.robot_model,
            variant=self.variant,
            ids=list(self.ids),
            model_numbers=list(self.model_numbers),
        )

    @classmethod
    def load(cls, name):
        path = _filename(name)
        if not path.exists():
            raise FileNotFoundError(
                f"Unknown arm {name}. Specify --robot_model on first calibration."
            )
        data = _read_json(path)
        if data.get("name") != name:
            raise ValueError("Arm binding name mismatch")
        try:
            return cls(
                name,
                USBController(**data["controller"]),
                data["robot_model"],
                data["variant"],
                tuple(data["ids"]),
                tuple(data["model_numbers"]),
            )
        except (KeyError, TypeError) as error:
            raise ValueError(f"Invalid arm binding for {name}") from error


def _choose_controller(name, port):
    ports = usb_ports()
    if port is not None:
        device = ports.get(str(Path(port).resolve()))
        if device is None:
            raise ValueError(f"No USB serial controller at {port}")
    elif len(ports) == 1:
        device = next(iter(ports.values()))
    else:
        if not sys.stdin.isatty():
            raise ValueError("Specify --port or run setup in an interactive terminal")
        if ports:
            if input(f"Support {name}. Unplug only its USB controller and press ENTER: ").strip():
                raise InterruptedError("USB setup cancelled")
            previous = usb_ports()
            removed = ports.keys() - previous.keys()
            if len(removed) != 1 or not previous.keys() <= ports.keys():
                raise ValueError("Expected exactly one USB controller to be disconnected")
            device = ports[removed.pop()]
        else:
            previous = {}
        print(f"Connect the USB controller for {name}.", flush=True)
        _, added = _wait_added(previous)
        if not ports:
            return added
        if USBController(device.serial_number, device.vid, device.pid) != added:
            raise ValueError("A different controller was connected")
        return added
    return USBController(device.serial_number, device.vid, device.pid)


@contextmanager
def inspect_arm(name, port=None, robot_model=None, variant=None, ids=None):
    """Select one board and verify its motors on the same open port used to sample."""
    path = _filename(name)
    if path.exists():
        saved = ArmBinding.load(name)
        if (
            (robot_model is not None and saved.robot_model != robot_model)
            or (variant is not None and saved.variant != variant)
            or (ids is not None and tuple(ids) != saved.ids)
            or (port is not None and str(Path(port).resolve()) != saved.port)
        ):
            raise ValueError(f"Selection differs from the saved binding for {name}")
        with StsInspection(saved.port, saved.addresses) as reader:
            saved.verify(reader)
            yield saved, reader
        return
    if robot_model is None:
        raise ValueError("Specify --robot_model on first calibration")
    motors = arm_actuators(robot_model, variant, ids)
    ids = tuple(m.motor_id for m in motors)
    controller = _choose_controller(name, port)
    selected = _matched_ports({name: controller}, usb_ports())[name]
    for other in path.parent.glob("*.json"):
        if other == path:
            continue
        previous = ArmBinding.load(other.stem)
        overlap = set(ids).intersection(previous.ids)
        if controller == previous.controller and overlap:
            raise ValueError(f"IDs {sorted(overlap)} already bound to {previous.name}")
    print(f"{name}  serial={controller.serial_number}  IDs={ids}")
    with StsInspection(selected, {m.name: m.motor_id for m in motors}) as reader:
        numbers = tuple(reader.probe(m.name)[0] for m in motors)
        yield ArmBinding(name, controller, robot_model, variant, ids, numbers), reader

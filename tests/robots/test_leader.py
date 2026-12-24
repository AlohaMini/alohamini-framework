"""Passive bimanual leader voltage-warning lifecycle and debug diagnostics tests."""

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from alohamini.apps.teleoperation import ready_units
from alohamini.calibration.servo import MotorCalibration
from alohamini.hardware.leader import BimanualLeader
from alohamini.model import get_robot_model
from tests.robots.test_feetech_device import RegisterSerial
from tests.robots.test_teleoperation import snapshot

ROOT = Path(__file__).resolve().parents[2]


def _load_debug_motors():
    spec = importlib.util.spec_from_file_location(
        "debug_motors_leader_test", ROOT / "examples/debug/motors.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(importlib.util.find_spec("scservo_sdk"), "optional STS SDK not installed")
class PassiveLeaderVoltageLifecycleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self._prepare_serials()
        self.factory = patch("serial.Serial", side_effect=lambda **_: next(self._iter)).start()
        self.addCleanup(patch.stopall)

    def _prepare_serials(self):
        self.serials = {}
        model = get_robot_model("alohamini2pro")
        for side in ("left", "right"):
            serial = RegisterSerial()
            template = serial.registers[1].copy()
            serial.registers = {}
            calibration = {}
            for motor in model.actuators:
                if not motor.name.startswith(f"arm_{side}_"):
                    continue
                name = motor.name.removeprefix(f"arm_{side}_")
                i = motor.motor_id
                serial.registers[i] = template.copy()
                entry = MotorCalibration(i, int(side == "right"), -123, 1000, 3000)
                calibration[name] = asdict(entry)
                for address, width, value in (
                    (0, 1, 3),
                    (1, 1, 9),
                    (3, 2, 777),
                    (7, 1, 0),
                    (9, 2, 1000),
                    (11, 2, 3000),
                    (14, 1, 74),
                    (15, 1, 40),
                    (16, 2, 1000),
                    (18, 1, 0x0C),
                    (31, 2, entry.offset_register),
                    (33, 1, 0),
                    (40, 1, 0),
                    (48, 2, 1000),
                    (55, 1, 1),
                    (56, 2, 1500),
                    (62, 1, 50),
                ):
                    serial.set(i, address, width, value)
            (self.directory / f"am_leader_bi_{side}.json").write_text(json.dumps(calibration))
            self.serials[side] = serial
        self._iter = iter(self.serials.values())

    def _leader(self):
        return BimanualLeader(
            "alohamini2pro",
            calibration_dir=self.directory,
            left_port="/dev/test-left",
            right_port="/dev/test-right",
        )

    def test_both_passive_leaders_succeed_with_pure_0x01_and_one_info_per_bus(self):
        for serial in self.serials.values():
            for motor_id in serial.registers:
                for address in (0, 1, 3, 7, 9, 11, 18, 31, 33, 40):
                    serial.errors[(motor_id, 2, address)] = 0x01
                for address in (40, 41, 85):
                    serial.errors[(motor_id, 3, address)] = 0x01
                serial.errors[(motor_id, 0x82, 56)] = 0x01
        units = ready_units(snapshot(), "alohamini2pro", "client")
        with self.assertLogs("alohamini.hardware.feetech_device", level="INFO") as logs:
            with self._leader() as leader:
                first = leader.read(units)
                second = leader.read(units)
        self.assertEqual(len(first), 14)
        self.assertEqual(first, second)
        self.assertFalse(any(s.is_open for s in self.serials.values()))
        notices = [r for r in logs.records if "servo_error=0x01" in r.getMessage()]
        self.assertEqual(len(notices), 2)
        self.assertTrue(all(r.levelname == "INFO" for r in notices))

    def test_combined_fault_aborts_startup_and_closes_both_leaders(self):
        for instruction, address in ((2, 3), (2, 1), (2, 31), (2, 18), (3, 40), (3, 41), (3, 85)):
            with self.subTest(instruction=instruction, address=address):
                self._prepare_serials()
                self.serials["right"].errors[(7, instruction, address)] = 0x21
                expected = (
                    RuntimeError if (instruction, address) == (3, 40) else ConnectionError
                )
                with self.assertRaisesRegex(expected, "servo_error=0x21"):
                    with self._leader():
                        self.fail("Combined fault must abort passive leader startup")
                self.assertFalse(any(s.is_open for s in self.serials.values()))

    def test_prepare_passive_eeprom_write_never_exempts_voltage_warning(self):
        # Changing Operating_Mode forces an EEPROM unlock/write/lock transaction.
        self.serials["right"].set(7, 33, 1, 1)
        self.serials["right"].errors[(7, 3, 55)] = 0x01
        with self.assertRaisesRegex(ConnectionError, "servo_error=0x01"):
            with self._leader():
                self.fail("EEPROM lock write with 0x01 must remain fatal")
        self.assertFalse(any(s.is_open for s in self.serials.values()))

    def test_handover_and_hold_reject_pure_voltage_warning(self):
        units = ready_units(snapshot(), "alohamini2pro", "client")
        with self._leader() as leader:
            self.serials["left"].errors[(1, 0x82, 56)] = 0x01
            with self.assertRaisesRegex(ConnectionError, "servo_error=0x01"):
                leader.read_handover(units)
            with self.assertRaisesRegex(ConnectionError, "servo_error=0x01"):
                leader.hold_joint("arm_left_shoulder_pan.pos", output_limit=0.2)

    def test_debug_motors_deduplicates_unchanged_voltage_only_warnings(self):
        module = _load_debug_motors()

        class ScanSerial(RegisterSerial):
            def write(self, packet):
                if packet[2] not in self.registers:
                    self.requests.append(packet)
                    return len(packet)
                return super().write(packet)

        serial = ScanSerial()
        serial.set(1, 3, 2, 777)
        serial.set(1, 62, 1, 50)
        serial.set(2, 3, 2, 777)
        serial.set(2, 62, 1, 120)
        serial.errors[(1, 2, 56)] = 0x01
        serial.errors[(2, 2, 56)] = 0x21
        ticks = 0

        def jitter_and_stop(_seconds):
            nonlocal ticks
            ticks += 1
            # Simulate 0.1 V rail jitter (5.0V <-> 5.1V) on motor 1 between ticks.
            serial.set(1, 62, 1, 51 if ticks % 2 else 50)
            if ticks >= 3:
                raise KeyboardInterrupt

        with (
            patch("serial.Serial", return_value=serial),
            patch("shutil.get_terminal_size", return_value=os.terminal_size((180, 50))),
            patch.object(module.time, "sleep", side_effect=jitter_and_stop),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(module.main(["get_motors_states", "--port", "/dev/test-only"]), 0)
        text = output.getvalue()
        self.assertEqual(text.count("motor_1: servo_error=0x01"), 1)
        self.assertIn("measured 5.0V", text)
        self.assertEqual(text.count("motor_2: servo_error=0x21"), 3)
        self.assertIn("Overload error", text)


if __name__ == "__main__":
    unittest.main()

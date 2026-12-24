import contextlib
import importlib.util
import io
import json
import math
import os
import tempfile
import threading
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

from tests.robots.test_feetech_device import DelayedRegisterSerial, RegisterSerial, SimulatedClock

from alohamini.apps.teleop_monitor import TeleopMonitor, tracking_rows
from alohamini.apps.teleoperation import (
    KeyboardInput,
    KeyboardTargets,
    LiftHeightEntry,
    _same_control_session,
    ready_units,
    run_loop,
    stop_owned_robot,
    teleoperate,
)
from alohamini.calibration.servo import MotorCalibration
from alohamini.cli import main
from alohamini.errors import ResponseTimeoutError
from alohamini.hardware.leader import BimanualLeader
from alohamini.model import get_robot_model
from alohamini.protocol import HostSnapshot
from alohamini.schema import CommandIdentity


def snapshot(model="alohamini2pro"):
    motors = {}
    payload = {}
    for motor in get_robot_model(model).actuators:
        if motor.name.startswith("arm_"):
            payload[f"{motor.name}.pos"] = 50.0 if motor.name.endswith("gripper") else 0.0
            motors[motor.name] = {
                "normalization": "range_0_100"
                if motor.name.endswith("gripper")
                else "range_m100_100"
            }
    payload.update(
        {
            "x.vel": 0.0,
            "y.vel": 0.0,
            "theta.vel": 0.0,
            "lift_axis.height_mm": 100.0,
            "_images": [],
            "_robot_metadata": {
                "schema_version": 1,
                "robot_model": model,
                "motors": motors,
                "lift_axis": {"soft_min_mm": 0.0, "soft_max_mm": 600.0},
            },
            "_safety": {
                "version": 1,
                "feedback_valid": True,
                "lift_reference_valid": True,
                "phase": "ready",
                "fault": None,
                "host_session_id": "session",
                "control_epoch": 0,
                "control_owner": None,
                "joint_holds": {},
            },
        }
    )
    return HostSnapshot(payload, {}, time.monotonic(), time.monotonic())


class GripperMonitorTests(unittest.TestCase):
    def test_tracking_reports_motion_output_without_changing_position_values(self):
        payload = snapshot().payload
        motor = "arm_right_gripper"
        key = f"{motor}.pos"
        payload[key] = 70.6
        payload["_safety"].update(
            {
                "requested_targets": {key: 28.97},
                "accepted_targets": {key: 28.9},
                "currents_ma": {motor: 78},
                "gripper_control": {motor: {"phase": "moving", "output_limit_fraction": 1.0}},
            }
        )
        row = tracking_rows(payload)[0][3]
        self.assertIn("target=28.97 command=28.90 measured=70.60 gap=-41.70", row)
        self.assertIn("current=+78.0mA grip_phase=moving output_limit=100.0%", row)

    def test_zero_current_and_zero_joint_holds_do_not_hide_latched_gripper(self):
        payload = snapshot().payload
        motor = "arm_right_gripper"
        key = f"{motor}.pos"
        payload["_safety"].update(
            {
                "requested_targets": {key: 0},
                "accepted_targets": {key: 47},
                "currents_ma": {motor: 0},
                "gripper_holds": {motor: 0.47},
                "gripper_control": {motor: {"phase": "holding", "output_limit_fraction": 0.05}},
            }
        )
        with patch("time.perf_counter", return_value=0):
            monitor = TeleopMonitor()
        with (
            patch("time.perf_counter", return_value=1.1),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            monitor.update(payload, sent=True, fresh=True, permitted=True)
        self.assertIn("joint_holds=0 gripper_holds=1", output.getvalue())
        self.assertIn("peak_current=arm_right_gripper:+0mA", output.getvalue())
        self.assertIn("current=+0.0mA grip_phase=holding output_limit=5.0%", output.getvalue())

    def test_monitor_prints_peak_current_across_all_motors_without_arm_targets_or_lift_home(self):
        from alohamini.apps.teleop_monitor import peak_current_text

        payload = snapshot().payload
        payload["_safety"]["currents_ma"] = {
            "arm_left_shoulder_lift": 320.0,
            "lift_axis": -1480.4,
            "base_left_wheel": 120.0,
            "bad_nan": float("nan"),
            "bad_bool": True,
        }
        # No accepted arm targets (e.g. --no_leader) and lift unhomed (fresh=False,
        # currents_fresh=True) still displays peak current across all motors.
        self.assertEqual(peak_current_text(payload), "lift_axis:-1480mA")
        with patch("time.perf_counter", return_value=0.0):
            monitor = TeleopMonitor()
        with (
            patch("time.perf_counter", return_value=1.2),
            contextlib.redirect_stdout(io.StringIO()) as live,
        ):
            monitor.update(
                payload, sent=False, fresh=False, permitted=False, currents_fresh=True
            )
        self.assertIn("peak_current=lift_axis:-1480mA", live.getvalue())
        self.assertNotIn("[TELEOP TRACKING]", live.getvalue())

        # Stale cached payload during ZMQ timeout must report peak_current=n/a.
        with (
            patch("time.perf_counter", return_value=2.4),
            contextlib.redirect_stdout(io.StringIO()) as stale,
        ):
            monitor.update(
                payload, sent=False, fresh=False, permitted=False, currents_fresh=False
            )
        self.assertIn("peak_current=n/a", stale.getvalue())

    def test_live_panel_overwrites_in_place_on_tty_and_stays_plain_on_non_tty(self):
        import logging
        import termios

        from alohamini.apps._terminal_panel import (
            LivePanel,
            strip_ansi,
            style_text,
            suppress_terminal_echo,
        )

        class FakeTTY(io.StringIO):
            def isatty(self):
                return True

        # Non-TTY stream strips SGR codes and emits plain text with zero ANSI escapes.
        plain_buf = io.StringIO()
        plain = LivePanel(stream=plain_buf, interactive=False)
        plain.render([style_text("line1", "1;32", enabled=True), "line2"])
        self.assertEqual(plain_buf.getvalue(), "line1\nline2\n")
        self.assertNotIn("\033[", plain_buf.getvalue())

        # Auto-detection respects isatty(), TERM=dumb, and NO_COLOR.
        fake_tty = FakeTTY()
        with patch.dict(os.environ, {"TERM": "dumb"}, clear=False):
            self.assertFalse(LivePanel(stream=fake_tty).is_interactive())
        with patch.dict(os.environ, {"TERM": "xterm-256color", "NO_COLOR": "1"}, clear=False):
            auto = LivePanel(stream=fake_tty)
            self.assertTrue(auto.is_interactive())
            self.assertFalse(auto.supports_color())
        with patch.dict(os.environ, {"TERM": "xterm-256color", "NO_COLOR": ""}, clear=False):
            self.assertTrue(LivePanel(stream=fake_tty).supports_color())

        # Interactive TTY overwrites in place via CUU+CR, clamps visible width, and suspends.
        tty_buf = io.StringIO()
        tty = LivePanel(stream=tty_buf, interactive=True)
        try:
            with patch("shutil.get_terminal_size", return_value=os.terminal_size((20, 24))):
                styled_long = style_text("a" * 40, "32", enabled=True)
                tty.render([styled_long, "row2", "row3"])
                first = tty_buf.getvalue()
                self.assertNotIn("\033[3A\r", first)
                self.assertIn("\r\033[2K\033[32m" + ("a" * 19) + "\033[0m\n", first)

                tty_buf.truncate(0)
                tty_buf.seek(0)
                tty.render(["new1", "new2"])
                second = tty_buf.getvalue()
                self.assertTrue(second.startswith("\033[3A\r"))
                self.assertTrue(second.endswith("\033[J"))

                tty.suspend()
                tty_buf.truncate(0)
                tty_buf.seek(0)
                tty.render(["fresh"])
                self.assertFalse(tty_buf.getvalue().startswith("\033[2A\r"))

            # Zero-column fallback uses 120 - 1 = 119 columns safely.
            with patch("shutil.get_terminal_size", return_value=os.terminal_size((0, 0))):
                tty_buf.truncate(0)
                tty_buf.seek(0)
                tty.render(["x" * 150])
                last_row = strip_ansi(tty_buf.getvalue().rstrip("\n").split("\n")[-1])
                self.assertEqual(last_row, "\033[1A\r\r\033[2K" + ("x" * 119))

            # Live kernel TTY width (os.get_terminal_size) overrides stale $COLUMNS.
            class FakeFdTTY(FakeTTY):
                def fileno(self):
                    return 99

            fd_buf = FakeFdTTY()
            fd_panel = LivePanel(stream=fd_buf, interactive=True)
            try:
                with (
                    patch.dict(os.environ, {"COLUMNS": "120"}, clear=False),
                    patch("os.get_terminal_size", return_value=os.terminal_size((30, 24))),
                ):
                    fd_panel.render(["z" * 50])
                self.assertEqual(
                    strip_ansi(fd_buf.getvalue().rstrip("\n")),
                    "\r\033[2K" + ("z" * 29),
                )
            finally:
                fd_panel.finish()

            # Console logging auto-suspends active panels AND delivers messages to stderr.
            root = logging.getLogger()
            old_handlers = root.handlers[:]
            old_level = root.level
            err_buf = io.StringIO()
            stream_handler = logging.StreamHandler(err_buf)
            stream_handler.setLevel(logging.INFO)
            try:
                root.setLevel(logging.DEBUG)
                root.handlers = [stream_handler]
                with patch("sys.stderr", err_buf):
                    tty.render(["row1", "row2"])
                    # Filtered DEBUG message must not falsely suspend the panel.
                    logging.getLogger("test.panel").debug("ignored debug")
                    self.assertEqual(tty._rendered_lines, 2)
                    # Visible WARNING message auto-suspends AND reaches the console stream.
                    logging.getLogger("test.panel").warning("visible warning")
                    self.assertEqual(tty._rendered_lines, 0)
                    self.assertIn("visible warning", err_buf.getvalue())

                # Empty root.handlers preserves logging.lastResort delivery while suspending.
                last_resort_buf = io.StringIO()
                root.handlers = []
                with patch("sys.stderr", last_resort_buf):
                    tty.render(["row1", "row2"])
                    logging.getLogger("test.panel").warning("lastResort warning")
                    self.assertEqual(tty._rendered_lines, 0)
                    self.assertIn("lastResort warning", last_resort_buf.getvalue())

                # Non-console FileHandler must NOT suspend the interactive panel.
                with tempfile.TemporaryDirectory() as log_dir:
                    log_path = Path(log_dir) / "file.log"
                    file_handler = logging.FileHandler(log_path, encoding="utf-8")
                    try:
                        root.handlers = [file_handler]
                        tty.render(["row1", "row2"])
                        logging.getLogger("test.panel").warning("file only warning")
                        self.assertEqual(tty._rendered_lines, 2)
                    finally:
                        file_handler.close()
                    self.assertIn("file only warning", log_path.read_text(encoding="utf-8"))
            finally:
                tty.finish()
                root.handlers = old_handlers
                root.setLevel(old_level)
        finally:
            tty.finish()

        # suppress_terminal_echo clears ECHO|ECHONL, preserves ISIG, restores with TCSAFLUSH.
        fake_stdin = Mock(isatty=Mock(return_value=True), fileno=Mock(return_value=7))
        echo_mask = termios.ECHO | getattr(termios, "ECHONL", 0)
        original_attrs = [0, 0, 0, echo_mask | termios.ISIG | termios.ICANON, 0, 0, []]
        with (
            patch("termios.tcgetattr", return_value=list(original_attrs)),
            patch("termios.tcsetattr") as tcsetattr,
        ):
            with self.assertRaises(RuntimeError):
                with suppress_terminal_echo(fake_stdin):
                    enter_lflag = tcsetattr.call_args.args[2][3]
                    self.assertFalse(enter_lflag & echo_mask)
                    self.assertTrue(enter_lflag & termios.ISIG)
                    raise RuntimeError("boom")
            self.assertEqual(tcsetattr.call_count, 2)
            self.assertEqual(tcsetattr.call_args.args[1], termios.TCSAFLUSH)
            self.assertEqual(tcsetattr.call_args.args[2], original_attrs)

        # termios.error on tcgetattr degrades safely without raising.
        with patch("termios.tcgetattr", side_effect=termios.error(25, "not a tty")):
            with suppress_terminal_echo(fake_stdin):
                pass

        # run_loop enters suppress_terminal_echo only when interactive with a keyboard.
        client, keyboard = Mock(client_id="client"), Mock()
        keyboard.read.return_value = None
        client.read.return_value = snapshot()
        with (
            patch("alohamini.apps.teleoperation.suppress_terminal_echo") as echo_mock,
            patch("alohamini.apps.teleoperation.TeleopMonitor") as mon_cls,
            patch("alohamini.apps.teleoperation.stop_owned_robot"),
        ):
            mon_cls.return_value.is_interactive.return_value = True
            run_loop(client, "alohamini2pro", None, keyboard)
            echo_mock.assert_called_once()
            echo_mock.reset_mock()
            mon_cls.return_value.is_interactive.return_value = False
            run_loop(client, "alohamini2pro", None, keyboard)
            echo_mock.assert_not_called()

    def test_teleop_monitor_renders_fixed_panel_in_place_and_suspends_on_lift_entry(self):
        from alohamini.apps._terminal_panel import strip_ansi

        payload = snapshot().payload
        payload["_safety"].update(
            {
                "currents_ma": {"arm_left_shoulder_lift": 410.0},
                "gripper_holds": {"arm_left_gripper": 0.4},
            }
        )
        with (
            patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False),
            patch("time.perf_counter", return_value=0.0),
        ):
            monitor = TeleopMonitor(interactive=True, target_hz=50)
        try:
            with (
                patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False),
                patch("time.perf_counter", return_value=1.1),
                contextlib.redirect_stdout(io.StringIO()) as first_out,
            ):
                monitor.update(payload, sent=True, fresh=True, permitted=True)
            first = first_out.getvalue()
            self.assertNotIn("\033[4A\r", first)
            plain_lines = [
                line.removeprefix("\r\033[2K")
                for line in strip_ansi(first).rstrip("\n").split("\n")
            ]
            # Constant 4-line layout: Header, dedicated Rate, Body, Keys.
            self.assertEqual(len(plain_lines), 4)
            self.assertEqual(plain_lines[0], "AlohaMini Teleop  [ACTIVE]")
            self.assertIn("Rate   loop", plain_lines[1])
            self.assertIn("/50 Hz", plain_lines[1])
            self.assertIn("sent", plain_lines[1])
            self.assertNotIn("lift", plain_lines[1])
            self.assertIn("Body   lift 100.0 mm", plain_lines[2])
            self.assertIn("hold 1 grip", plain_lines[2])
            self.assertIn("peak L.lift +410mA", plain_lines[2])
            self.assertIn("T/G speed", plain_lines[3])

            # Second render overwrites the 4-line block in place via CUU+CR.
            with (
                patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False),
                patch("time.perf_counter", return_value=2.2),
                contextlib.redirect_stdout(io.StringIO()) as second_out,
            ):
                monitor.update(payload, sent=False, fresh=False, permitted=False)
            self.assertTrue(second_out.getvalue().startswith("\033[4A\r"))
            self.assertIn("[WAIT FEEDBACK]", second_out.getvalue())

            # Suppressing while LiftHeightEntry is active detaches cursor tracking.
            with (
                patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False),
                patch("time.perf_counter", return_value=3.3),
                contextlib.redirect_stdout(io.StringIO()) as suppressed,
            ):
                monitor.update(payload, sent=True, fresh=True, permitted=True, suppress_output=True)
            self.assertEqual(suppressed.getvalue(), "")
            with (
                patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False),
                patch("time.perf_counter", return_value=3.4),
                contextlib.redirect_stdout(io.StringIO()) as resumed,
            ):
                monitor.update(
                    payload, sent=True, fresh=True, permitted=True, suppress_output=False
                )
            self.assertFalse(resumed.getvalue().startswith("\033[4A\r"))
            self.assertIn("AlohaMini Teleop", resumed.getvalue())
        finally:
            monitor.finish()

        # LiftHeightEntry increments output_epoch whenever it writes a message.
        entry = LiftHeightEntry()
        entry.target(0.0, 600.0, manual=False)
        initial_epoch = entry.output_epoch
        with contextlib.redirect_stdout(io.StringIO()):
            entry.press("h")
            self.assertGreater(entry.output_epoch, initial_epoch)
            mid_epoch = entry.output_epoch
            entry.press(" ")
            self.assertGreater(entry.output_epoch, mid_epoch)

    def test_monitor_suppresses_output_while_lift_entry_is_active_and_resumes_after(self):
        payload = snapshot().payload
        entry = LiftHeightEntry()
        entry.target(0.0, 600.0, manual=False)
        with patch("time.perf_counter", return_value=0.0):
            monitor = TeleopMonitor()

        # Activate interactive lift entry with "h" and partial digits.
        with contextlib.redirect_stdout(io.StringIO()):
            entry.press("h")
            entry.press("3")
            entry.press("0")
        self.assertTrue(entry.active)
        with (
            patch("time.perf_counter", return_value=1.2),
            contextlib.redirect_stdout(io.StringIO()) as suppressed,
        ):
            monitor.update(
                payload, sent=True, fresh=True, permitted=True, suppress_output=entry.active
            )
        self.assertEqual(suppressed.getvalue(), "")

        # Completing entry via Enter resumes TeleopMonitor output on the next cycle.
        with contextlib.redirect_stdout(io.StringIO()):
            entry.press("enter")
        self.assertFalse(entry.active)
        with (
            patch("time.perf_counter", return_value=1.3),
            contextlib.redirect_stdout(io.StringIO()) as resumed,
        ):
            monitor.update(
                payload, sent=True, fresh=True, permitted=True, suppress_output=entry.active
            )
        self.assertIn("[TELEOP]", resumed.getvalue())

        # Canceling entry via Space also resumes TeleopMonitor output.
        with contextlib.redirect_stdout(io.StringIO()):
            entry.press("h")
            entry.press("4")
        self.assertTrue(entry.active)
        with (
            patch("time.perf_counter", return_value=2.5),
            contextlib.redirect_stdout(io.StringIO()) as suppressed_again,
        ):
            monitor.update(
                payload, sent=True, fresh=True, permitted=True, suppress_output=entry.active
            )
        self.assertEqual(suppressed_again.getvalue(), "")
        with contextlib.redirect_stdout(io.StringIO()):
            entry.press("space")
        self.assertFalse(entry.active)
        with (
            patch("time.perf_counter", return_value=2.6),
            contextlib.redirect_stdout(io.StringIO()) as resumed_again,
        ):
            monitor.update(
                payload, sent=True, fresh=True, permitted=True, suppress_output=entry.active
            )
        self.assertIn("[TELEOP]", resumed_again.getvalue())


@unittest.skipUnless(importlib.util.find_spec("scservo_sdk"), "optional STS SDK not installed")
class LeaderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.prepare_model("alohamini2pro")
        self.factory = patch("serial.Serial", side_effect=self.serials.values()).start()
        self.addCleanup(patch.stopall)

    def prepare_model(self, model_name):
        self.serials = {}
        model = get_robot_model(model_name)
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
                    (3, 2, 777),
                    (9, 2, 1000),
                    (11, 2, 3000),
                    (31, 2, entry.offset_register),
                    (33, 1, 0),
                    (56, 2, 1500),
                ):
                    serial.set(i, address, width, value)
            leader_id = "so101_leader_bi" if model_name == "alohamini1" else "am_leader_bi"
            # JSON insertion order is deliberately different from motor/model order.
            (self.directory / f"{leader_id}_{side}.json").write_text(
                json.dumps(dict(reversed(calibration.items())))
            )
            self.serials[side] = serial

    def leader(self, model="alohamini2pro"):
        return BimanualLeader(
            model,
            calibration_dir=self.directory,
            left_port="/dev/test-left",
            right_port="/dev/test-right",
        )

    def test_reuses_calibration_and_reads_only_position_in_model_order(self):
        with self.leader() as leader:
            for serial in self.serials.values():
                serial.requests.clear()
            units = ready_units(snapshot(), "alohamini2pro", "client")
            action = leader.read(units)
            self.assertEqual(list(action), list(units))
            self.assertEqual(action["arm_left_shoulder_pan.pos"], -50.0)
            self.assertEqual(action["arm_right_shoulder_pan.pos"], 50.0)
            self.assertEqual(action["arm_left_gripper.pos"], 25.0)
            self.assertEqual(action["arm_right_gripper.pos"], 75.0)
            for serial in self.serials.values():
                self.assertEqual(len(serial.requests), 1)
                self.assertEqual(serial.requests[0][4:7], bytes([0x82, 56, 2]))

    def test_host_degree_units_are_used_without_double_offset(self):
        with self.leader() as leader:
            units = ready_units(snapshot(), "alohamini2pro", "client")
            units = {k: v if k.endswith("gripper.pos") else "degrees" for k, v in units.items()}
            action = leader.read(units)
            self.assertAlmostEqual(action["arm_left_shoulder_pan.pos"], -500 * 360 / 4095)
            self.assertEqual(
                action["arm_left_shoulder_pan.pos"], action["arm_right_shoulder_pan.pos"]
            )

    def test_all_three_models_choose_expected_leader_ids_and_channels(self):
        for model, count in (("alohamini1", 12), ("alohamini2", 14), ("alohamini2pro", 14)):
            self.prepare_model(model)
            self.factory.side_effect = iter(self.serials.values())
            with self.subTest(model=model), self.leader(model) as leader:
                self.assertEqual(
                    len(leader.read(ready_units(snapshot(model), model, "client"))), count
                )

    def test_connection_and_cleanup_never_write_motion_or_calibration_targets(self):
        with self.leader():
            pass
        for serial in self.serials.values():
            writes = [p for p in serial.requests if p[4] in (3, 0x83)]
            self.assertTrue(writes)
            self.assertTrue(all(p[4] == 3 and p[5] in (40, 41, 85) for p in writes))
            self.assertTrue(all(p[6] == 0 for p in writes if p[5] == 40))
            self.assertFalse(serial.is_open)

    def test_passive_connection_does_not_read_follower_motion_profile(self):
        for serial in self.serials.values():
            for motor_id in serial.registers:
                for address in (21, 22, 23, 46):
                    serial.errors[(motor_id, 2, address)] = 0x01
        with self.leader():
            for serial in self.serials.values():
                reads = {p[5] for p in serial.requests if p[4] == 2}
                self.assertTrue(reads.isdisjoint({21, 22, 23, 46}))

    def test_passive_preparation_restores_source_sampling_configuration(self):
        for serial in self.serials.values():
            for motor_id in serial.registers:
                serial.set(motor_id, 7, 1, 250)
                serial.set(motor_id, 18, 1, 0x1C)
                serial.set(motor_id, 33, 1, 1)
        with self.leader():
            for serial in self.serials.values():
                for motor_id in serial.registers:
                    for address, expected in ((7, 0), (18, 0x0C), (33, 0), (85, 254), (41, 254)):
                        self.assertEqual(serial.get(motor_id, address, 1), expected)
                    self.assertEqual(serial.get(motor_id, 40, 1), 0)

    def test_passive_acceleration_uses_acknowledged_writes_without_readback(self):
        for address in (85, 41):
            self.serials["right"].errors[(7, 2, address)] = 0x01
        with self.leader() as leader:
            self.assertEqual(
                len(leader.read(ready_units(snapshot(), "alohamini2pro", "client"))), 14
            )
            for serial in self.serials.values():
                profile_packets = [p for p in serial.requests if p[5] in (85, 41)]
                self.assertEqual(len(profile_packets), 2 * len(serial.registers))
                self.assertTrue(all(p[4] == 3 and p[6] == 254 for p in profile_packets))
                for motor_id in serial.registers:
                    self.assertEqual(serial.get(motor_id, 40, 1), 0)

    def test_passive_acceleration_write_alarms_still_abort_and_close_both_ports(self):
        for address in (85, 41):
            with self.subTest(address=address, error=0x01):
                self.prepare_model("alohamini2pro")
                self.factory.side_effect = iter(self.serials.values())
                self.serials["right"].errors[(7, 3, address)] = 0x01
                with self.assertLogs("alohamini.hardware.feetech_device", level="INFO") as logs:
                    with self.leader() as leader:
                        self.assertEqual(
                            len(leader.read(ready_units(snapshot(), "alohamini2pro", "client"))),
                            14,
                        )
                self.assertEqual(
                    sum("servo_error=0x01" in r.getMessage() for r in logs.records), 1
                )
            with self.subTest(address=address, error=0x21):
                self.prepare_model("alohamini2pro")
                self.factory.side_effect = iter(self.serials.values())
                self.serials["right"].errors[(7, 3, address)] = 0x21
                with self.assertRaisesRegex(
                    ConnectionError, f"gripper.*Write {address}=254.*servo_error=0x21"
                ):
                    with self.leader():
                        self.fail("Combined faulted write must not establish a leader connection")
                self.assertFalse(any(s.is_open for s in self.serials.values()))
                for serial in self.serials.values():
                    for motor_id in serial.registers:
                        self.assertEqual(serial.get(motor_id, 40, 1), 0)

    def test_passive_firmware_mismatch_fails_before_configuration(self):
        self.serials["right"].set(6, 0, 1, 99)
        with self.assertRaisesRegex(ConnectionError, "firmware"):
            with self.leader():
                pass
        self.assertFalse(any(s.is_open for s in self.serials.values()))
        self.assertFalse(any(p[4] == 3 for p in self.serials["right"].requests))

    def test_startup_voltage_alarm_on_firmware_and_phase_remains_explicit(self):
        for address in (1, 18):
            with self.subTest(address=address, error=0x01):
                self.prepare_model("alohamini2pro")
                self.factory.side_effect = iter(self.serials.values())
                self.serials["right"].errors[(7, 2, address)] = 0x01
                with self.assertLogs("alohamini.hardware.feetech_device", level="INFO") as logs:
                    with self.leader() as leader:
                        self.assertEqual(
                            len(leader.read(ready_units(snapshot(), "alohamini2pro", "client"))),
                            14,
                        )
                self.assertEqual(
                    sum("servo_error=0x01" in r.getMessage() for r in logs.records), 1
                )
                self.assertFalse(any(s.is_open for s in self.serials.values()))
            with self.subTest(address=address, error=0x21):
                self.prepare_model("alohamini2pro")
                self.factory.side_effect = iter(self.serials.values())
                self.serials["right"].errors[(7, 2, address)] = 0x21
                with self.assertRaisesRegex(
                    ConnectionError, f"gripper.*Read {address}.*Input voltage error.*Overload"
                ):
                    with self.leader():
                        self.fail("A combined startup register alarm must not be hidden")
                self.assertFalse(any(s.is_open for s in self.serials.values()))

    def test_voltage_only_torque_off_readback_allows_passive_leader_connection(self):
        self.serials["right"].errors[(6, 2, 40)] = 0x01
        with self.leader() as leader:
            self.assertEqual(
                len(leader.read(ready_units(snapshot(), "alohamini2pro", "client"))), 14
            )
            self.assertEqual(self.serials["right"].get(6, 40, 1), 0)
        self.assertFalse(any(s.is_open for s in self.serials.values()))

    def test_missing_right_calibration_opens_neither_port(self):
        (self.directory / "am_leader_bi_right.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.leader()
        self.factory.assert_not_called()

    def test_wrong_right_model_closes_both_without_writing_unknown_motor(self):
        self.serials["right"].set(1, 3, 2, 2825)
        with self.assertRaisesRegex(ConnectionError, "model mismatch"):
            with self.leader():
                pass
        self.assertFalse(any(s.is_open for s in self.serials.values()))
        self.assertFalse(any(p[4] == 3 for p in self.serials["right"].requests))

    def test_cli_reports_leader_side_and_timeout_cause_without_starting_preview(self):
        from scservo_sdk.scservo_def import COMM_RX_TIMEOUT

        from alohamini.hardware.feetech import _PacketPort

        receive = _PacketPort.read_packet
        for side, label in (("left", "Left leader"), ("right", "Right leader")):
            with self.subTest(side=side):
                self.prepare_model("alohamini2pro")
                self.factory.side_effect = iter(self.serials.values())
                self.serials[side].drop.add((1, 2, 3))
                failed = self.serials[side]

                def receive_or_timeout(port, failed_serial=failed):
                    if port.serial is failed_serial and failed_serial.requests[-1][4:6] == bytes(
                        [2, 3]
                    ):
                        return [], COMM_RX_TIMEOUT
                    return receive(port)

                with (
                    patch.object(
                        _PacketPort,
                        "read_packet",
                        autospec=True,
                        side_effect=receive_or_timeout,
                    ),
                    patch("alohamini.apps.teleoperation.HostClient"),
                    patch("alohamini.apps.visualization.init_rerun") as preview,
                    contextlib.redirect_stderr(io.StringIO()) as errors,
                ):
                    code = main(
                        [
                            "teleoperate",
                            "--robot_model",
                            "alohamini2pro",
                            "--host",
                            "127.0.0.1",
                            "--no_keyboard",
                            "--calibration_dir",
                            str(self.directory),
                            "--left_port",
                            "/dev/test-left",
                            "--right_port",
                            "/dev/test-right",
                        ]
                    )
                self.assertEqual(code, 1)
                message = errors.getvalue()
                for expected in (
                    f"{label} connection failed",
                    f"/dev/test-{side}",
                    "shoulder_pan (ID 1)",
                    "Read 3 (model number register)",
                    "No valid reply from servo before timeout",
                    "Check motor power supply, bus cable, servo ID, and baud rate",
                    "transport=-6",
                    "attempts=4",
                ):
                    self.assertIn(expected, message)
                self.assertNotIn("Traceback", message)
                self.assertNotIn("No power", message)  # Timeout cannot prove loss of power.
                preview.assert_not_called()
                self.assertFalse(any(serial.is_open for serial in self.serials.values()))
                self.assertEqual(len(failed.requests), 4)
                self.assertTrue(all(packet[4] == 2 for packet in failed.requests))

    def test_calibration_mismatch_is_not_silently_written_back(self):
        self.serials["right"].set(3, 31, 2, 0)
        with self.assertRaisesRegex(ValueError, "calibration mismatch"):
            with self.leader():
                pass
        self.assertEqual(self.serials["right"].get(3, 31, 2), 0)
        self.assertFalse(any(s.is_open for s in self.serials.values()))

    def test_leader_enter_restores_selected_files_without_enabling_torque(self):
        originals = {p: p.read_bytes() for p in self.directory.glob("*.json")}
        for serial in self.serials.values():
            serial.set(1, 31, 2, 999)
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", return_value="") as prompt,
        ):
            with self.leader() as leader:
                self.assertEqual(prompt.call_count, 2)
                self.assertEqual(
                    len(leader.read(ready_units(snapshot(), "alohamini2pro", "client"))), 14
                )
                for serial in self.serials.values():
                    self.assertEqual(serial.get(1, 31, 2), 0x800 | 123)
                    self.assertTrue(all(serial.get(i, 40, 1) == 0 for i in serial.registers))
                    self.assertFalse(any(p[4] == 3 and p[5] in (42, 46) for p in serial.requests))
        self.assertEqual({p: p.read_bytes() for p in originals}, originals)

    def test_leader_rezero_request_cancels_without_implicit_recalibration(self):
        for serial in self.serials.values():
            serial.set(1, 31, 2, 999)
        before = {p: p.read_bytes() for p in self.directory.glob("*.json")}
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", return_value="c"),
        ):
            with self.assertRaises(InterruptedError):
                with self.leader():
                    pass
        self.assertEqual({p: p.read_bytes() for p in before}, before)
        for serial in self.serials.values():
            self.assertFalse(serial.is_open)
            self.assertTrue(all(serial.get(i, 40, 1) == 0 for i in serial.registers))
            self.assertFalse(any(p[4] == 3 and p[5] in (42, 46) for p in serial.requests))


    def test_leader_cancel_second_file_does_not_restore_first_bus(self):
        for serial in self.serials.values():
            serial.set(1, 31, 2, 999)
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", side_effect=["", "q"]),
            self.assertRaises(InterruptedError),
        ):
            with self.leader():
                pass
        for serial in self.serials.values():
            self.assertEqual(serial.get(1, 31, 2), 999)
            self.assertFalse(serial.is_open)
            self.assertFalse(any(p[4] == 3 and p[5] in (9, 11, 31) for p in serial.requests))

    def test_missing_corrupt_or_faulted_position_never_becomes_raw_action(self):
        with self.leader() as leader:
            serial = self.serials["right"]
            units = ready_units(snapshot(), "alohamini2pro", "client")
            serial.drop.add((3, 0x82, 56))
            with self.assertRaises(ConnectionError):
                leader.read(units)
            serial.drop.clear()
            expected = leader.read(units)
            serial.errors[(3, 0x82, 56)] = 1
            self.assertEqual(leader.read(units), expected)
            serial.errors[(3, 0x82, 56)] = 2
            with self.assertRaises(ConnectionError):
                leader.read(units)
            serial.errors.clear()
            serial.set(3, 56, 2, 0x8001)
            with self.assertRaises(ConnectionError):
                leader.read(units)

    @patch("alohamini.hardware.feetech._PLATFORM", "linux")
    def test_passive_query_allows_delayed_write_and_restores_serial_timeout(self):
        with self.leader() as leader:
            serial = self.serials["left"]
            write = serial.write
            clock = SimulatedClock()

            def delayed_write(packet):
                self.assertEqual(packet[4:7], bytes([0x82, 56, 2]))
                self.assertGreater(serial.write_timeout, 0.012)
                clock.now += 0.012
                return write(packet)

            with (
                patch("sys.platform", "linux"),
                patch.object(serial, "write", side_effect=delayed_write),
                patch("time.monotonic", side_effect=clock),
            ):
                self.assertEqual(len(leader.devices["left"].read_positions()), 7)
            self.assertEqual(serial.write_timeout, 0.005)

    def test_passive_query_accepts_delayed_replies(self):
        with self.leader() as leader:
            serial = self.serials["left"]
            delayed = DelayedRegisterSerial()
            delayed.registers = serial.registers
            with (
                patch.object(serial, "write", side_effect=delayed.write),
                patch.object(serial, "read", side_effect=delayed.read),
                patch.object(serial, "reset_input_buffer", side_effect=delayed.reset_input_buffer),
                patch("time.monotonic", side_effect=delayed.clock),
            ):
                self.assertEqual(len(leader.devices["left"].read_positions()), 7)
            self.assertGreater(delayed.clock(), 0.012)
            self.assertLess(delayed.clock(), 0.050)
            self.assertEqual(len(delayed.requests), 1)

    def test_passive_query_retries_write_timeout_without_motion_packets(self):
        from serial import SerialTimeoutException

        with self.leader() as leader:
            serial = self.serials["left"]
            write = serial.write
            attempts = []

            def transient_timeout(packet):
                attempts.append(packet)
                if len(attempts) == 1:
                    raise SerialTimeoutException("Write timeout")
                return write(packet)

            with patch.object(serial, "write", side_effect=transient_timeout):
                self.assertEqual(len(leader.devices["left"].read_positions()), 7)
            self.assertEqual(len(attempts), 2)
            self.assertTrue(all(p[4:7] == bytes([0x82, 56, 2]) for p in attempts))
            self.assertEqual(serial.write_timeout, 0.005)

    def test_passive_query_retries_entire_group_without_merging_partial_samples(self):
        with self.leader() as leader:
            serial = self.serials["left"]
            write = serial.write
            attempts = []

            def partial_then_fresh(packet):
                attempts.append(packet)
                serial.drop.clear()
                if len(attempts) == 1:
                    serial.drop.add((3, 0x82, 56))
                else:
                    for motor_id in serial.registers:
                        serial.set(motor_id, 56, 2, 1600)
                return write(packet)

            with patch.object(serial, "write", side_effect=partial_then_fresh):
                positions = leader.devices["left"].read_positions()
            self.assertEqual(set(positions.values()), {1600})
            self.assertEqual(len(attempts), 2)
            self.assertEqual(attempts[0], attempts[1])

    @patch("alohamini.hardware.feetech._PLATFORM", "linux")
    def test_passive_query_bounds_timeout_retries_and_reports_bus_context(self):
        from serial import SerialTimeoutException

        with self.leader() as leader:
            serial = self.serials["left"]
            clock = SimulatedClock()

            def timeout(_packet):
                clock.now += serial.write_timeout
                raise SerialTimeoutException("Write timeout")

            with (
                patch("sys.platform", "linux"),
                patch.object(serial, "write", side_effect=timeout) as write,
                patch("time.monotonic", side_effect=clock),
                self.assertRaisesRegex(
                    ConnectionError,
                    r"/dev/test-left \[left\] SyncRead Present_Position.*IDs.*after 4 attempt",
                ),
            ):
                leader.devices["left"].read_positions()
            self.assertEqual(write.call_count, 4)
            self.assertAlmostEqual(clock(), 0.2)
            self.assertEqual(serial.write_timeout, 0.005)

    def test_passive_servo_fault_is_not_retried(self):
        with self.leader() as leader:
            serial = self.serials["left"]
            serial.requests.clear()
            serial.errors[(3, 0x82, 56)] = 0x02
            with self.assertRaises(ConnectionError):
                leader.devices["left"].read_positions()
            self.assertEqual(len(serial.requests), 1)

    def test_cleanup_failure_preserves_original_error_and_closes_both_ports(self):
        leader = self.leader()
        with self.assertRaisesRegex(RuntimeError, "original read failure; Leader cleanup failed"):
            with leader:
                leader._resources.callback(Mock(side_effect=ConnectionError("cleanup failure")))
                raise ConnectionError("original read failure")
        self.assertFalse(any(s.is_open for s in self.serials.values()))

    def test_cleanup_failure_does_not_replace_keyboard_interrupt(self):
        leader = self.leader()
        with self.assertLogs(level="ERROR"), self.assertRaises(KeyboardInterrupt):
            with leader:
                leader._resources.callback(Mock(side_effect=ConnectionError("cleanup failure")))
                raise KeyboardInterrupt
        self.assertFalse(any(s.is_open for s in self.serials.values()))


class KeyboardTests(unittest.TestCase):
    def test_confirm_edit_cancel_override_and_reset_absolute_lift(self):
        entry = LiftHeightEntry()
        mapper = KeyboardTargets(entry)
        keyboard = KeyboardInput(entry)
        keyboard._listener = Mock(is_alive=Mock(return_value=True))
        payload = snapshot().payload

        def height():
            return mapper.targets(keyboard.read(), payload, now=1)["lift_axis.height_mm"]

        def tap(key):
            keyboard.update(key, True)
            keyboard.update(key, False)

        self.assertEqual(height(), 100)
        for key in ("h", "6", "0", "1", "enter"):
            tap(key)
        self.assertEqual(height(), 100)
        for key in ("3", "1", "backspace", "0", "0", ".", "5"):
            tap(key)
        self.assertEqual(height(), 100)
        tap("enter")
        self.assertEqual(height(), 300.5)
        payload["lift_axis.height_mm"] = 120
        keyboard.update("w", True)
        self.assertEqual(mapper.targets(keyboard.read(), payload, now=2)["x.vel"], 0.20)
        self.assertEqual(height(), 300.5)
        tap("space")
        self.assertEqual(height(), 120)
        for key in ("h", "0", "enter"):
            tap(key)
        self.assertEqual(height(), 0)
        keyboard.update("u", True)
        self.assertEqual(height(), 123)
        keyboard.update("u", False)
        self.assertEqual(height(), 120)
        for key in ("h", "6", "0", "0", "enter"):
            tap(key)
        self.assertEqual(height(), 600)
        mapper.reset()
        self.assertEqual(height(), 120)

    def test_axis_signs_and_speed_levels(self):
        mapper = KeyboardTargets()
        payload = snapshot().payload
        self.assertEqual(
            mapper.targets(set("wza"), payload, now=0),
            {"x.vel": 0.20, "y.vel": 0.20, "theta.vel": 60, "lift_axis.height_mm": 100},
        )
        action = mapper.targets(set("sxdt"), payload, now=0.02)
        self.assertEqual(
            (action["x.vel"], action["y.vel"], action["theta.vel"]), (-0.25, -0.25, -75)
        )
        for key, xy, yaw in (("t", 0.25, 75), ("g", 0.20, 60), ("g", 0.15, 45), ("g", 0.15, 45)):
            self.assertEqual(
                mapper.base_targets({"w", "z", "a", key}),
                {"x.vel": xy, "y.vel": xy, "theta.vel": yaw},
            )
        self.assertEqual(mapper.targets(set("wszxaduj"), payload, now=0.06)["x.vel"], 0)

    def test_lift_release_reversal_lead_and_limits(self):
        mapper = KeyboardTargets()
        payload = snapshot().payload
        self.assertEqual(mapper.targets({"u"}, payload, now=0)["lift_axis.height_mm"], 103)
        for t in range(1, 50):
            action = mapper.targets({"u"}, payload, now=t * 0.1)
        self.assertEqual(action["lift_axis.height_mm"], 150)
        self.assertEqual(mapper.targets({"j"}, payload, now=5)["lift_axis.height_mm"], 97)
        payload["lift_axis.height_mm"] = 102
        self.assertEqual(mapper.targets(set(), payload, now=5.1)["lift_axis.height_mm"], 102)
        payload["lift_axis.height_mm"] = 599
        self.assertEqual(mapper.targets({"u"}, payload, now=5.2)["lift_axis.height_mm"], 600)
        payload.pop("lift_axis.height_mm")
        with self.assertRaises(KeyError):
            mapper.targets({"j"}, payload, now=5.3)

    def test_press_release_quit_and_dead_listener(self):
        keyboard = KeyboardInput()
        keyboard._listener = Mock(is_alive=Mock(return_value=True))
        keyboard.update("w", True)
        keyboard.update("w", True)
        self.assertEqual(keyboard.read(), {"w"})
        keyboard.update("w", False)
        self.assertEqual(keyboard.read(), set())
        keyboard._listener.is_alive.return_value = False
        with self.assertRaises(RuntimeError):
            keyboard.read()
        keyboard.update("q", True)
        self.assertIsNone(keyboard.read())

    def test_wayland_fails_before_import_or_hardware(self):
        with (
            patch.dict(os.environ, {"XDG_SESSION_TYPE": "wayland"}),
            patch("sys.platform", "linux"),
        ):
            with self.assertRaisesRegex(RuntimeError, "X11"):
                with KeyboardInput():
                    pass


class TeleoperationTests(unittest.TestCase):
    def test_skipped_send_resamples_input_and_preserves_last_identity_for_cleanup(self):
        client, leader = Mock(client_id="client"), Mock()
        stop, on_frame = threading.Event(), Mock()
        client.read.side_effect = lambda: snapshot()
        leader.read.side_effect = [{"arm_left_gripper.pos": v} for v in (10, 20, 30, 40)]
        first = CommandIdentity("client", 1, "session", 0)
        last = CommandIdentity("client", 3, "session", 0)
        results = iter([first, None, last, None])

        def send(*args, **kwargs):
            result = next(results)
            if client.send_command.call_count == 4:
                stop.set()
            return result

        client.send_command.side_effect = send
        with patch("alohamini.apps.teleoperation.stop_owned_robot") as cleanup:
            run_loop(client, "alohamini2pro", leader, None, stop_event=stop, on_frame=on_frame)
        self.assertEqual(
            [call.args[0]["arm_left_gripper.pos"] for call in client.send_command.call_args_list],
            [10, 20, 30, 40],
        )
        self.assertEqual(on_frame.call_count, 2)
        cleanup.assert_called_once_with(client, "alohamini2pro", last)

    def watchdog_states(self):
        before, stopped = snapshot(), snapshot()
        before.payload["_safety"].update(
            phase="active", control_owner="client", watchdog_events=2, joint_hold_events=0
        )
        stopped.payload["_safety"].update(
            control_epoch=1, watchdog_events=3, watchdog_active=True, joint_hold_events=0
        )
        return before, stopped

    def test_same_host_watchdog_changes_are_recoverable_without_counting_epochs(self):
        before, stopped = self.watchdog_states()
        self.assertTrue(_same_control_session(before, stopped, "client"))
        for field, value in (
            ("control_epoch", 2),
            ("watchdog_events", 4),
            ("watchdog_active", False),
            ("joint_hold_events", 1),
            ("joint_holds", {"joint": {}}),
        ):
            with self.subTest(field=field):
                _, candidate = self.watchdog_states()
                candidate.payload["_safety"][field] = value
                self.assertTrue(_same_control_session(before, candidate, "client"))
        for field, value in (("host_session_id", "restarted"), ("control_owner", "other")):
            _, candidate = self.watchdog_states()
            candidate.payload["_safety"][field] = value
            self.assertFalse(_same_control_session(before, candidate, "client"))
        before.payload["_safety"]["control_owner"] = None
        self.assertTrue(_same_control_session(before, stopped, "client"))
        before.payload["_safety"]["control_owner"] = "other"
        self.assertFalse(_same_control_session(before, stopped, "client"))

    def test_loop_resamples_leader_after_watchdog_without_confirmation(self):
        before, stopped = self.watchdog_states()
        client, keyboard, leader = Mock(client_id="client"), Mock(), Mock()
        entry = LiftHeightEntry()
        event = threading.Event()
        client.read.side_effect = [before, ResponseTimeoutError("late"), stopped]
        keyboard.read.return_value = set()
        leader.read.side_effect = [{"arm_left_gripper.pos": v} for v in (10, 15, 20)]

        def send(_action, *, based_on):
            if client.send_command.call_count == 1:
                for key in ("h", "3", "0", "0", "enter"):
                    entry.press(key)
            if based_on is stopped:
                event.set()
            return CommandIdentity(
                "client",
                client.send_command.call_count,
                "session",
                based_on.payload["_safety"]["control_epoch"],
            )

        client.send_command.side_effect = send
        with patch("alohamini.apps.teleoperation.stop_owned_robot"):
            run_loop(client, "alohamini2pro", leader, keyboard, stop_event=event, lift_entry=entry)
        self.assertEqual(client.send_command.call_count, 3)
        self.assertEqual(
            [call.args[0]["lift_axis.height_mm"] for call in client.send_command.call_args_list],
            [100, 300, 100],
        )
        self.assertEqual(leader.read.call_count, 3)
        client.refresh.assert_not_called()
        self.assertEqual(client.send_command.call_args.args[0]["arm_left_gripper.pos"], 20)
        self.assertEqual(client.send_command.call_args.args[0]["x.vel"], 0)

    def test_watchdog_recovery_does_not_require_keyboard(self):
        before, stopped = self.watchdog_states()
        client, leader = Mock(client_id="client"), Mock()
        event = threading.Event()
        client.read.side_effect = [before, ResponseTimeoutError("late"), stopped]
        leader.read.return_value = {"arm_left_gripper.pos": 10}

        def send(_action, *, based_on):
            if based_on is stopped:
                event.set()
            return CommandIdentity(
                "client",
                client.send_command.call_count,
                "session",
                based_on.payload["_safety"]["control_epoch"],
            )

        client.send_command.side_effect = send
        with patch("alohamini.apps.teleoperation.stop_owned_robot"):
            run_loop(client, "alohamini2pro", leader, None, stop_event=event)
        self.assertEqual(client.send_command.call_count, 3)
        self.assertEqual(leader.read.call_count, 3)

    def test_cli_accepts_prior_model_and_id_spelling(self):
        with patch("alohamini.apps.teleoperation.teleoperate") as run:
            self.assertEqual(
                main(
                    [
                        "teleoperate",
                        "--robot.remote_ip",
                        "127.0.0.1",
                        "--robot.robot_model",
                        "alohamini2pro",
                        "--teleop.id",
                        "custom",
                        "--no_keyboard",
                    ]
                ),
                0,
            )
        self.assertEqual(run.call_args.args, ("127.0.0.1", "alohamini2pro"))
        self.assertEqual(run.call_args.kwargs["leader_id"], "custom")

    def test_gate_waits_for_lift_and_owner_but_allows_contact_retreat(self):
        snap = snapshot()
        safety = snap.payload["_safety"]
        safety["joint_holds"] = {"arm_left_shoulder_pan": True}
        self.assertIsNotNone(ready_units(snap, "alohamini2pro", "client"))
        for field, value in (
            ("control_owner", "other"),
            ("lift_reference_valid", False),
            ("feedback_valid", False),
        ):
            old = safety[field]
            safety[field] = value
            self.assertIsNone(ready_units(snap, "alohamini2pro", "client"))
            safety[field] = old
        snap.payload.pop("arm_right_wrist_yaw.pos")
        with self.assertRaises(KeyError):
            ready_units(snap, "alohamini2pro", "client")

    def test_loop_reads_state_then_leader_then_sends_no_images(self):
        stop = threading.Event()
        client, leader = Mock(client_id="client"), Mock()
        client.read.return_value = snapshot()
        leader.read.return_value = {"arm_left_shoulder_pan.pos": 12.0}
        events = []
        client.read.side_effect = lambda: events.append("state") or snapshot()
        client.prefetch.side_effect = lambda **kwargs: events.append("prefetch")
        leader.read.side_effect = lambda _units: (
            events.append("leader") or {"arm_left_shoulder_pan.pos": 12.0}
        )

        def send(*_args, **_kwargs):
            events.append("send")
            stop.set()
            return CommandIdentity("client", 1, "session", 0)

        client.send_command.side_effect = send
        with patch("alohamini.apps.teleoperation.stop_owned_robot") as cleanup:
            run_loop(client, "alohamini2pro", leader, None, stop_event=stop)
        self.assertEqual(events, ["state", "prefetch", "leader", "send"])
        self.assertEqual(client.send_command.call_args.args[0]["x.vel"], 0)
        cleanup.assert_called_once()

    def test_prefetch_overlaps_leader_read_with_next_host_cycle(self):
        from types import SimpleNamespace

        clock = SimulatedClock()
        sent = []
        pending = None
        client, leader = Mock(client_id="client"), Mock()

        def prefetch(**kwargs):
            nonlocal pending
            self.assertFalse(kwargs.get("include_images", False))
            if pending is None:
                # A 50 Hz Host polls at cycle start and replies after 6 ms of I/O.
                reply_at = (math.floor((clock.now + 1e-9) / 0.02) + 1) * 0.02 + 0.006
                pending = (clock.now, reply_at)

        def read():
            nonlocal pending
            prefetch()
            started, reply_at = pending
            clock.now = max(clock.now, reply_at)
            pending = None
            result = snapshot()
            result.request_started_s = started
            return result

        def read_leader(_units):
            clock.now += 0.016
            return {"arm_left_shoulder_pan.pos": 12.0}

        def send(*args, **kwargs):
            sent.append(clock.now)
            return CommandIdentity("client", len(sent), "session", 0)

        stop = SimpleNamespace(
            is_set=lambda: len(sent) >= 5,
            wait=lambda duration: setattr(clock, "now", clock.now + duration),
        )
        client.read.side_effect = read
        client.prefetch.side_effect = prefetch
        client.send_command.side_effect = send
        leader.read.side_effect = read_leader
        with (
            patch("time.monotonic", side_effect=clock),
            patch("time.perf_counter", side_effect=clock),
            patch("alohamini.apps.teleoperation.stop_owned_robot"),
        ):
            run_loop(client, "alohamini2pro", leader, None, stop_event=stop)
        for previous, current in zip(sent, sent[1:], strict=False):
            self.assertAlmostEqual(current - previous, 0.02)

    def test_preview_never_requests_images_on_control_connection(self):
        from types import SimpleNamespace

        clock = SimulatedClock()
        pending = None
        modes, sent = [], []
        client, leader = Mock(client_id="client"), Mock()

        def prefetch(*, include_images=False):
            nonlocal pending
            self.assertIsNone(pending)
            pending = include_images

        def read(*, include_images=False):
            nonlocal pending
            if pending is not None:
                self.assertEqual(include_images, pending)
            modes.append(include_images)
            pending = None
            return snapshot()

        def read_leader(_units):
            clock.now += 0.04 if len(modes) == 1 else 0.001
            return {}

        def send(*args, **kwargs):
            sent.append(clock.now)
            return CommandIdentity("client", len(sent), "session", 0)

        client.read.side_effect = read
        client.prefetch.side_effect = prefetch
        client.send_command.side_effect = send
        leader.read.side_effect = read_leader
        stop = SimpleNamespace(
            is_set=lambda: len(sent) >= 4,
            wait=lambda duration: setattr(clock, "now", clock.now + duration),
        )
        with (
            patch("time.monotonic", side_effect=clock),
            patch("time.perf_counter", side_effect=clock),
            patch("alohamini.apps.teleoperation.stop_owned_robot"),
        ):
            run_loop(client, "alohamini2pro", leader, None, on_frame=Mock(), stop_event=stop)
        self.assertEqual(modes, [False] * 4)

    def test_failed_state_or_leader_read_sends_no_command(self):
        from alohamini.errors import ProtocolError

        for failure in ("state", "leader"):
            client, leader = Mock(client_id="client"), Mock()
            client.read.return_value = snapshot()
            if failure == "state":
                client.read.side_effect = ProtocolError("invalid response")
            else:
                leader.read.side_effect = ConnectionError("no positions")
            error = ProtocolError if failure == "state" else ConnectionError
            with patch("alohamini.apps.teleoperation.stop_owned_robot"), self.assertRaises(error):
                run_loop(client, "alohamini2pro", leader, None)
            client.send_command.assert_not_called()

    def test_leader_read_longer_than_watchdog_drops_action_and_resamples(self):
        clock = SimulatedClock()
        stop = threading.Event()
        client, leader = Mock(client_id="client"), Mock()
        inputs = []
        client.read.side_effect = lambda **kwargs: snapshot()

        def read(_units):
            inputs.append(clock())
            if len(inputs) == 1:
                clock.now += 1.1
            return {"arm_left_gripper.pos": len(inputs) * 10}

        def send(*_args, **_kwargs):
            stop.set()
            return CommandIdentity("client", 1, "session", 0)

        leader.read.side_effect = read
        client.send_command.side_effect = send
        with (
            patch("time.monotonic", side_effect=clock),
            patch("alohamini.apps.teleoperation.stop_owned_robot"),
        ):
            run_loop(client, "alohamini2pro", leader, None, stop_event=stop)
        self.assertEqual(leader.read.call_count, 2)
        client.send_command.assert_called_once()
        self.assertEqual(client.send_command.call_args.args[0]["arm_left_gripper.pos"], 20)

    def test_brief_timeout_reads_new_targets_using_bounded_cached_feedback(self):
        stop = threading.Event()
        client, leader, preview = Mock(client_id="client"), Mock(), Mock()
        first, recovered = snapshot(), snapshot()
        client.read.side_effect = [first, ResponseTimeoutError("late"), recovered]
        leader.read.side_effect = [{"arm_left_gripper.pos": v} for v in (10, 15, 20)]

        def send(*_args, **kwargs):
            if kwargs["based_on"] is recovered:
                stop.set()
            return CommandIdentity("client", 1, "session", 0)

        client.send_command.side_effect = send
        with patch("alohamini.apps.teleoperation.stop_owned_robot"):
            run_loop(client, "alohamini2pro", leader, None, on_frame=preview, stop_event=stop)
        self.assertEqual(client.read.call_count, 3)
        self.assertEqual(client.read.call_args_list[-1].kwargs, {})
        self.assertEqual(leader.read.call_count, 3)
        self.assertEqual(client.send_command.call_count, 3)
        self.assertIs(client.send_command.call_args.kwargs["based_on"], recovered)
        self.assertEqual(client.send_command.call_args.args[0]["arm_left_gripper.pos"], 20)
        self.assertEqual(preview.call_count, 3)

    def test_quit_during_repeated_timeouts_sends_nothing(self):
        client, leader, keyboard = Mock(client_id="client"), Mock(), Mock()
        client.read.side_effect = ResponseTimeoutError("offline")
        keyboard.read.side_effect = [set(), set(), None]
        with patch("alohamini.apps.teleoperation.stop_owned_robot"):
            run_loop(client, "alohamini2pro", leader, keyboard)
        self.assertEqual(client.read.call_count, 3)
        leader.read.assert_not_called()
        client.send_command.assert_not_called()

    def test_transient_unready_feedback_waits_and_resamples_instead_of_exiting(self):
        client, leader = Mock(client_id="client"), Mock()
        first, unavailable, recovered = snapshot(), snapshot(), snapshot()
        unavailable.payload["_safety"]["feedback_valid"] = False
        client.read.side_effect = [first, unavailable, recovered]
        leader.read.side_effect = [{"arm_left_gripper.pos": 10}, {"arm_left_gripper.pos": 20}]
        stop = threading.Event()

        def send(_action, *, based_on):
            if based_on is recovered:
                stop.set()
            return CommandIdentity("client", client.send_command.call_count, "session", 0)

        client.send_command.side_effect = send
        with patch("alohamini.apps.teleoperation.stop_owned_robot"):
            run_loop(client, "alohamini2pro", leader, None, stop_event=stop)
        self.assertEqual(client.send_command.call_count, 2)
        self.assertEqual(leader.read.call_count, 2)

    def test_single_timeout_does_not_print_host_stopped_warning(self):
        client, leader = Mock(client_id="client"), Mock()
        client.read.side_effect = [ResponseTimeoutError("temporary"), snapshot()]
        leader.read.return_value = {}
        stop = threading.Event()

        def send(*args, **kwargs):
            stop.set()
            return CommandIdentity("client", 1, "session", 0)

        client.send_command.side_effect = send
        with (
            patch("alohamini.apps.teleoperation.stop_owned_robot"),
            patch("alohamini.apps.teleoperation.logger.warning") as warning,
        ):
            run_loop(client, "alohamini2pro", leader, None, stop_event=stop)
        warning.assert_not_called()
        client.send_command.assert_called_once()

    def test_foreign_owner_never_relabels_old_actions(self):
        client, leader = Mock(client_id="client"), Mock()
        leader.read.return_value = {}
        changed = snapshot()
        changed.payload["_safety"]["control_epoch"] = 1
        changed.payload["_safety"]["control_owner"] = "other"
        client.read.side_effect = [snapshot(), ResponseTimeoutError("late"), changed]
        client.send_command.return_value = CommandIdentity("client", 1, "session", 0)
        with (
            patch("alohamini.apps.teleoperation.stop_owned_robot"),
            self.assertRaisesRegex(RuntimeError, "control state changed"),
        ):
            run_loop(client, "alohamini2pro", leader, None)
        self.assertEqual(client.send_command.call_count, 2)
        self.assertEqual(leader.read.call_count, 2)

    def test_quit_while_waiting_for_host_sends_nothing(self):
        client, keyboard = Mock(client_id="client"), Mock()
        client.read.return_value = snapshot()
        client.read.return_value.payload["_safety"]["lift_reference_valid"] = False
        keyboard.read.return_value = None
        run_loop(client, "alohamini2pro", None, keyboard)
        client.send_command.assert_not_called()

    def test_stop_uses_measured_targets_and_confirms_same_owner(self):
        client = Mock(client_id="client")
        first, confirmed = snapshot(), snapshot()
        first.payload["_safety"]["control_owner"] = "client"
        confirmed.payload["_safety"]["command"] = {"client_id": "client", "sequence": 8}
        client.read.side_effect = [first, confirmed]
        client.send_command.return_value = CommandIdentity("client", 8, "session", 0)
        stop_owned_robot(client, "alohamini2pro", CommandIdentity("client", 7, "session", 0))
        targets = client.send_command.call_args.args[0]
        self.assertEqual(len(targets), 18)
        self.assertEqual(targets["arm_left_gripper.pos"], 50)
        self.assertEqual(targets["x.vel"], 0)
        self.assertEqual(targets["lift_axis.height_mm"], 100)

    def test_stop_hands_off_idle_lease_when_supported(self):
        # Owned active lease on a supporting Host uses a single atomic IDLE_LEASE.
        client = Mock(client_id="client")
        active, confirmed_idle = snapshot(), snapshot()
        active.payload["_safety"].update(
            {
                "supports_idle_lease": True,
                "control_owner": "client",
                "phase": "active",
            }
        )
        confirmed_idle.payload["_safety"].update(
            {
                "supports_idle_lease": True,
                "control_owner": "client",
                "phase": "ready",
                "target_source": "idle",
                "command": {"client_id": "client", "sequence": 8},
            }
        )
        client.read.side_effect = [active, confirmed_idle]
        client.send_command.return_value = CommandIdentity("client", 8, "session", 0)
        stop_owned_robot(client, "alohamini2pro", CommandIdentity("client", 7, "session", 0))
        client.send_command.assert_called_once_with({"control.idle": 1}, based_on=active)

        # Prefetched snapshot before first command ACK sends measured hold first, then IDLE_LEASE.
        client2 = Mock(client_id="client")
        prefetched, confirmed_stop, confirmed_idle2 = snapshot(), snapshot(), snapshot()
        prefetched.payload["_safety"].update({"supports_idle_lease": True, "control_owner": None})
        confirmed_stop.payload["_safety"].update(
            {
                "supports_idle_lease": True,
                "control_owner": "client",
                "phase": "active",
                "command": {"client_id": "client", "sequence": 2},
            }
        )
        confirmed_idle2.payload["_safety"].update(
            {
                "supports_idle_lease": True,
                "control_owner": "client",
                "phase": "ready",
                "target_source": "idle",
                "command": {"client_id": "client", "sequence": 3},
            }
        )
        client2.read.side_effect = [prefetched, confirmed_stop, confirmed_idle2]
        client2.send_command.side_effect = [
            CommandIdentity("client", 2, "session", 0),
            CommandIdentity("client", 3, "session", 0),
        ]
        stop_owned_robot(client2, "alohamini2pro", CommandIdentity("client", 1, "session", 0))
        self.assertEqual(client2.send_command.call_count, 2)
        self.assertEqual(len(client2.send_command.call_args_list[0].args[0]), 18)
        self.assertEqual(client2.send_command.call_args_list[1].args[0], {"control.idle": 1})
        self.assertIs(client2.send_command.call_args_list[1].kwargs["based_on"], confirmed_stop)

    def test_stop_warns_cleanly_when_idle_handoff_is_not_sent(self):
        client = Mock(client_id="client")
        first, confirmed_stop = snapshot(), snapshot()
        first.payload["_safety"].update({"supports_idle_lease": True, "control_owner": None})
        confirmed_stop.payload["_safety"].update(
            {
                "supports_idle_lease": True,
                "control_owner": "client",
                "phase": "active",
                "command": {"client_id": "client", "sequence": 8},
            }
        )
        client.read.side_effect = [first, confirmed_stop]
        client.send_command.side_effect = [CommandIdentity("client", 8, "session", 0), None]
        with self.assertLogs("alohamini.apps.teleoperation", level="WARNING") as logs:
            stop_owned_robot(client, "alohamini2pro", CommandIdentity("client", 7, "session", 0))
        self.assertEqual(client.send_command.call_count, 2)
        self.assertIn("Idle handoff was not sent after stop", logs.output[0])

    def test_stop_skips_idle_handoff_when_lease_changed_after_stop(self):
        client = Mock(client_id="client")
        first, confirmed_stop = snapshot(), snapshot()
        first.payload["_safety"].update({"supports_idle_lease": True, "control_owner": None})
        confirmed_stop.payload["_safety"].update(
            {
                "supports_idle_lease": True,
                "control_owner": "client",
                "control_epoch": 1,
                "phase": "active",
                "command": {"client_id": "client", "sequence": 8},
            }
        )
        client.read.side_effect = [first, confirmed_stop]
        client.send_command.return_value = CommandIdentity("client", 8, "session", 0)
        stop_owned_robot(client, "alohamini2pro", CommandIdentity("client", 7, "session", 0))
        client.send_command.assert_called_once()

    def test_stop_projects_one_tick_lift_bounce_and_falls_back_to_lift_stop_on_overrun(self):
        from alohamini.runtime.handover import measured_hold_targets

        # One-tick negative bounce at home projects cleanly to 0.0 mm.
        client = Mock(client_id="client")
        first, confirmed = snapshot(), snapshot()
        first.payload["lift_axis.height_mm"] = -131.0 / 4096.0
        first.payload["_safety"]["control_owner"] = "client"
        confirmed.payload["_safety"]["command"] = {"client_id": "client", "sequence": 8}
        client.read.side_effect = [first, confirmed]
        client.send_command.return_value = CommandIdentity("client", 8, "session", 0)
        stop_owned_robot(client, "alohamini2pro", CommandIdentity("client", 7, "session", 0))
        targets = client.send_command.call_args.args[0]
        self.assertEqual(targets["lift_axis.height_mm"], 0.0)
        self.assertEqual(targets["x.vel"], 0.0)

        # Genuine overrun beyond 1 mm is rejected by measured_hold_targets, while
        # stop_owned_robot still halts the arms/base and issues lift_axis.stop=1.0.
        overrun = snapshot()
        overrun.payload["lift_axis.height_mm"] = -5.0
        overrun.payload["_safety"]["control_owner"] = "client"
        with self.assertRaises(ValueError):
            measured_hold_targets(overrun, ["arm_left_gripper.pos", "lift_axis.height_mm"])
        client2 = Mock(client_id="client")
        client2.read.side_effect = [overrun, confirmed]
        client2.send_command.return_value = CommandIdentity("client", 8, "session", 0)
        stop_owned_robot(client2, "alohamini2pro", CommandIdentity("client", 7, "session", 0))
        fallback = client2.send_command.call_args.args[0]
        self.assertNotIn("lift_axis.height_mm", fallback)
        self.assertEqual(fallback["lift_axis.stop"], 1.0)
        self.assertEqual(fallback["arm_left_gripper.pos"], 50.0)
        self.assertEqual(fallback["x.vel"], 0.0)

    def test_stop_supersedes_inflight_first_command_on_same_lease(self):
        client = Mock(client_id="client")
        idle, confirmed = snapshot(), snapshot()
        idle.payload["_safety"]["control_owner"] = None
        confirmed.payload["_safety"]["command"] = {"client_id": "client", "sequence": 2}
        client.read.side_effect = [idle, confirmed]
        client.send_command.return_value = CommandIdentity("client", 2, "session", 0)
        stop_owned_robot(client, "alohamini2pro", CommandIdentity("client", 1, "session", 0))
        client.send_command.assert_called_once()
        self.assertEqual(client.send_command.call_args.args[0]["x.vel"], 0)

    def test_stop_without_prior_command_does_not_claim_idle_host(self):
        client = Mock(client_id="client")
        stop_owned_robot(client, "alohamini2pro", None)
        client.read.assert_not_called()
        client.send_command.assert_not_called()

    def test_unsent_stop_does_not_wait_for_a_nonexistent_ack(self):
        client = Mock(client_id="client")
        client.read.return_value = snapshot()
        client.send_command.return_value = None
        with self.assertLogs("alohamini.apps.teleoperation", level="WARNING") as logs:
            stop_owned_robot(client, "alohamini2pro", CommandIdentity("client", 1, "session", 0))
        client.read.assert_called_once()
        self.assertIn("Stop target was not sent", logs.output[0])

    def test_stop_does_not_claim_other_or_restarted_host(self):
        for owner, session, epoch in (
            (None, "restarted", 0),
            (None, "session", 1),
            ("other", "session", 0),
            ("client", "restarted", 0),
            ("client", "session", 1),
        ):
            client = Mock(client_id="client")
            snap = snapshot()
            snap.payload["_safety"].update(
                control_owner=owner, host_session_id=session, control_epoch=epoch
            )
            client.read.return_value = snap
            stop_owned_robot(client, "alohamini2pro", CommandIdentity("client", 1, "session", 0))
            client.send_command.assert_not_called()

    def test_invalid_app_settings_fail_before_opening_devices(self):
        with patch("alohamini.apps.teleoperation.BimanualLeader") as leader:
            for options in ({"fps": 0}, {"fps": 60}, {"no_leader": True, "no_keyboard": True}):
                with self.assertRaises(ValueError):
                    teleoperate("127.0.0.1", "alohamini2pro", **options)
            leader.assert_not_called()

    def test_control_cadence_and_preview_submission_order(self):
        from types import SimpleNamespace

        clock = SimpleNamespace(now=0.0, loops=0)
        events, requests = [], []

        def wait(duration):
            clock.now += duration
            clock.loops += 1

        stop = SimpleNamespace(is_set=lambda: clock.loops >= 10, wait=wait)
        client, leader = Mock(client_id="client"), Mock()

        def read(**kwargs):
            requests.append((clock.now, kwargs.get("include_images", False)))
            events.append("read")
            return snapshot()

        client.read.side_effect = read
        leader.read.side_effect = lambda _units: events.append("input") or {}
        client.send_command.side_effect = lambda *_args, **_kwargs: (
            events.append("send") or CommandIdentity("client", 1, "session", 0)
        )

        def preview(*_args):
            events.append("preview")

        with (
            patch("time.perf_counter", side_effect=lambda: clock.now),
            patch("alohamini.apps.teleoperation.stop_owned_robot"),
        ):
            run_loop(
                client,
                "alohamini2pro",
                leader,
                None,
                fps=50,
                camera_fps=30,
                on_frame=preview,
                stop_event=stop,
            )
        self.assertEqual(events, ["read", "input", "send", "preview"] * 10)
        self.assertEqual([mode for _, mode in requests], [False] * 10)

    def test_dry_run_never_creates_host_or_fabricates_lift_feedback(self):
        client, keys = Mock(), Mock()
        keys.read.side_effect = [{"u", "w"}, None]
        preview = Mock()
        with (
            patch("alohamini.apps.teleoperation.HostClient", client),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            run_loop(None, "alohamini2pro", None, keys, on_frame=preview)
        client.assert_not_called()
        self.assertIn("[TELEOP ACTION]", output.getvalue())
        self.assertIsNone(preview.call_args.args[0])
        action = preview.call_args.args[1]
        self.assertEqual(action["x.vel"], 0.20)
        self.assertNotIn("lift_axis.height_mm", action)

    def test_no_robot_no_preview_app_skips_host_and_viewer(self):
        with (
            patch("alohamini.apps.teleoperation.HostClient") as client,
            patch("alohamini.apps.teleoperation.KeyboardInput") as keyboard,
            patch("alohamini.apps.teleoperation.run_loop") as loop,
            patch("alohamini.apps.visualization.init_rerun") as viewer,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            teleoperate(
                "127.0.0.1", "alohamini2pro", no_robot=True, no_leader=True, no_preview=True
            )
        client.assert_not_called()
        viewer.assert_not_called()
        self.assertIsNone(loop.call_args.args[0])
        self.assertIsNone(loop.call_args.kwargs["on_frame"])
        keyboard.return_value.__exit__.assert_called_once()

    def test_control_handshake_failure_precedes_leader_connection_and_preview(self):
        with (
            patch("alohamini.apps.teleoperation.HostClient") as client,
            patch("alohamini.apps.teleoperation.BimanualLeader") as leader,
            patch("alohamini.apps.visualization.init_rerun") as preview,
        ):
            client.return_value.__enter__.return_value.connect_control.side_effect = (
                ResponseTimeoutError("offline")
            )
            with self.assertRaises(ResponseTimeoutError):
                teleoperate("127.0.0.1", "alohamini2pro", no_keyboard=True)
        leader.return_value.__enter__.assert_not_called()
        preview.assert_not_called()

    def test_viewer_is_not_started_when_leader_connection_fails(self):
        with (
            patch("alohamini.apps.teleoperation.HostClient") as client,
            patch("alohamini.apps.teleoperation.BimanualLeader") as leader,
            patch("alohamini.apps.visualization.init_rerun") as preview,
            patch(
                "alohamini.apps.visualization.shutdown_rerun", autospec=True, return_value=False
            ) as shutdown,
        ):
            leader.return_value.__enter__.side_effect = OSError("right port failed")
            with self.assertRaisesRegex(OSError, "right port"):
                teleoperate("127.0.0.1", "alohamini2pro", no_keyboard=True)
        preview.assert_not_called()
        shutdown.assert_not_called()
        client.return_value.__exit__.assert_called_once()

    def test_preview_startup_failure_closes_leader_and_client(self):
        with (
            patch("alohamini.apps.teleoperation.HostClient") as client,
            patch("alohamini.apps.teleoperation.BimanualLeader") as leader,
            patch("alohamini.apps.visualization.init_rerun", side_effect=OSError("viewer failed")),
            patch(
                "alohamini.apps.visualization.shutdown_rerun", autospec=True, return_value=False
            ) as shutdown,
        ):
            with self.assertRaisesRegex(OSError, "viewer failed"):
                teleoperate("127.0.0.1", "alohamini2pro", no_keyboard=True)
        shutdown.assert_called_once()
        leader.return_value.__exit__.assert_called_once()
        client.return_value.__exit__.assert_called_once()

    def test_runtime_leader_failure_stops_robot_and_closes_preview_before_ports(self):
        events = []
        failure = ConnectionError("USB/serial write timed out")
        identity = CommandIdentity("client", 1, "session", 0)
        with (
            patch("alohamini.apps.teleoperation.HostClient") as client_type,
            patch("alohamini.apps.teleoperation.BimanualLeader") as leader_type,
            patch("alohamini.apps.visualization.init_rerun"),
            patch("alohamini.apps.visualization.TeleopPreview") as preview_type,
            patch(
                "alohamini.apps.visualization.shutdown_rerun",
                autospec=True,
                side_effect=lambda *_: events.append("viewer"),
            ) as shutdown,
            patch(
                "alohamini.apps.teleoperation.stop_owned_robot",
                side_effect=lambda *_: events.append("stop"),
            ) as stop,
        ):
            client = client_type.return_value.__enter__.return_value
            client.client_id = "client"
            client.read.side_effect = [snapshot(), snapshot()]
            client.send_command.return_value = identity
            leader = leader_type.return_value
            leader.__enter__.return_value = leader
            leader.read.side_effect = [{}, failure]
            for resource, label in (
                (preview_type, "preview"), (leader_type, "leader"), (client_type, "client")
            ):
                resource.return_value.__exit__.side_effect = (
                    lambda *_args, label=label: events.append(label)
                )
            with self.assertRaises(ConnectionError) as caught:
                teleoperate("127.0.0.1", "alohamini2pro", no_keyboard=True)
        self.assertIs(caught.exception, failure)
        self.assertEqual(events, ["stop", "preview", "viewer", "leader", "client"])
        stop.assert_called_once_with(client, "alohamini2pro", identity)
        self.assertIs(shutdown.call_args.args[1], failure)
        preview_type.return_value.__enter__.return_value.submit.assert_called_once()

    def test_legacy_optional_profile_is_validated_before_io(self):
        with patch("alohamini.apps.teleoperation.BimanualLeader") as leader:
            with self.assertRaisesRegex(ValueError, "profile"):
                teleoperate("127.0.0.1", "alohamini2pro", arm_profile="so-arm-5dof")
            with self.assertRaisesRegex(ValueError, "camera-fps"):
                teleoperate("127.0.0.1", "alohamini2pro", camera_fps=51)
        leader.assert_not_called()

    def test_preview_failure_still_runs_owned_stop(self):
        client, leader = Mock(client_id="client"), Mock()
        client.read.return_value = snapshot()
        leader.read.return_value = {}
        identity = CommandIdentity("client", 1, "session", 0)
        client.send_command.return_value = identity
        with patch("alohamini.apps.teleoperation.stop_owned_robot") as stop:
            with self.assertRaisesRegex(RuntimeError, "preview"):
                run_loop(
                    client,
                    "alohamini2pro",
                    leader,
                    None,
                    on_frame=Mock(side_effect=RuntimeError("preview failed")),
                )
        stop.assert_called_once_with(client, "alohamini2pro", identity)

    def test_cli_reports_missing_calibration_without_traceback(self):
        with (
            patch(
                "alohamini.apps.teleoperation.teleoperate",
                side_effect=FileNotFoundError("calibration"),
            ),
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            self.assertEqual(
                main(["teleoperate", "--host", "127.0.0.1", "--robot_model", "alohamini2pro"]), 1
            )
        self.assertIn("calibration", errors.getvalue())

    def test_run_loop_suppresses_monitor_while_lift_entry_is_active(self):
        from types import SimpleNamespace

        clock = SimulatedClock()
        entry = LiftHeightEntry()
        client, keyboard = Mock(client_id="client"), Mock()
        client.read.side_effect = lambda: snapshot()
        keyboard.read.return_value = set()
        step = 0
        output = io.StringIO()

        def send(_action, *, based_on):
            nonlocal step
            step += 1
            if step == 1:
                entry.press("h")
                entry.press("2")
            elif step == 3:
                entry.press("enter")
            return CommandIdentity("client", step, "session", 0)

        def wait(_duration):
            clock.now += 1.2

        stop = SimpleNamespace(is_set=lambda: step >= 4, wait=wait)
        client.send_command.side_effect = send
        with (
            patch("time.perf_counter", side_effect=clock),
            patch("alohamini.apps.teleoperation.stop_owned_robot"),
            contextlib.redirect_stdout(output),
        ):
            run_loop(client, "alohamini2pro", None, keyboard, stop_event=stop, lift_entry=entry)
        text = output.getvalue()
        # No [TELEOP] output should appear between the active prompt and completion.
        prompt_index = text.index("Lift height (mm): 2")
        done_index = text.index("Lift target: 2 mm")
        self.assertNotIn("[TELEOP]", text[prompt_index:done_index])
        self.assertIn("[TELEOP]", text[done_index:])

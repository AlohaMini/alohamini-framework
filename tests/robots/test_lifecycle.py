import importlib.util
import threading
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from alohamini.hardware.feedback import FeedbackBatch, MotorFeedback
from alohamini.model import ActuatorSpec
from alohamini.runtime.current_protection import CurrentProtection
from alohamini.runtime.lifecycle import CommandSubmission, HostPhase, HostSupervisor, IdleLease
from alohamini.schema import CommandIdentity


class CurrentProtectionTests(unittest.TestCase):
    def test_all_models_keep_deployed_near_stall_thresholds(self):
        for model, limit in (("sts3215", 2.16), ("sts3250", 3.36), ("sts3095", 7.84)):
            with self.subTest(model=model):
                guard = CurrentProtection({"motor": model})
                self.assertIsNone(guard.update({"motor": limit}, now=0))
                self.assertIsNone(guard.update({"motor": limit}, now=0.079))
                trip = guard.update({"motor": limit}, now=0.080)
                self.assertEqual(trip.cause, "near_stall_current")
                self.assertAlmostEqual(trip.limit_a, limit)

    def test_all_models_keep_deployed_sustained_thresholds(self):
        for model, limit in (("sts3215", 1.8), ("sts3250", 2.8), ("sts3095", 4.4)):
            with self.subTest(model=model):
                guard = CurrentProtection({"motor": model})
                self.assertIsNone(guard.update({"motor": limit}, now=0))
                self.assertIsNone(guard.update({"motor": limit}, now=0.649))
                trip = guard.update({"motor": limit}, now=0.650)
                self.assertEqual(trip.cause, "sustained_overload")
                self.assertAlmostEqual(trip.limit_a, limit)

    def test_short_spike_resets_timer(self):
        guard = CurrentProtection({"motor": "sts3250"})
        for now, current in ((0, 4), (0.06, 0), (0.07, 4), (0.1, 4)):
            self.assertIsNone(guard.update({"motor": current}, now=now))
        self.assertIsNotNone(guard.update({"motor": 4}, now=0.16))

    def test_frequency_independent_trip_time(self):
        for hz in (30, 50, 60, 100):
            guard = CurrentProtection({"motor": "sts3250"})
            for index in range(hz):
                trip = guard.update({"motor": 3}, now=index / hz)
                if trip:
                    self.assertGreaterEqual(index / hz, 0.650)
                    self.assertLess(index / hz, 0.650 + 1 / hz)
                    break
            else:
                self.fail("Sustained current did not trip")

    def test_motor_timers_are_independent_and_signed_current_uses_magnitude(self):
        guard = CurrentProtection({"a": "sts3250", "b": "sts3095"})
        self.assertIsNone(guard.update({"a": -4, "b": 0}, now=0))
        self.assertIsNone(guard.update({"a": 0, "b": -8}, now=0.05))
        trip = guard.update({"a": 0, "b": -8}, now=0.14)
        self.assertEqual(trip.motor, "b")

    def test_missing_nonfinite_and_replayed_samples_rejected(self):
        guard = CurrentProtection({"motor": "sts3250"})
        guard.update({"motor": 0}, now=0)
        for currents in ({}, {"other": 0}, {"motor": float("nan")}, {"motor": True}):
            with self.subTest(currents=currents), self.assertRaises(ValueError):
                guard.update(currents, now=0.02)
        with self.assertRaises(ValueError):
            guard.update({"motor": 0}, now=0)

    def test_unknown_model_is_not_assigned_a_guessed_limit(self):
        with self.assertRaises(ValueError):
            CurrentProtection({"motor": "unknown"})


class MemoryDevice:
    def __init__(self, fixture, source):
        self.fixture, self.source = fixture, source
        self.motor = f"{source}_motor"
        self.session = None
        self.sequence = 0
        self.current = 0.1
        self.errors = {}
        self.transform = lambda batch: batch

    def operation(self, name):
        self.fixture.events.append((self.source, name))
        if name in self.errors:
            raise self.errors[name]

    def connect(self, session):
        self.session = session
        self.operation("connect")

    def read_feedback(self):
        self.operation("read")
        start = self.fixture.now
        self.fixture.now += 0.001
        batch = FeedbackBatch(
            self.source,
            self.session,
            self.sequence,
            start,
            self.fixture.now,
            {self.motor: MotorFeedback({"position_raw": 100}, current_a=self.current)},
            {},
        )
        self.sequence += 1
        return self.transform(batch)

    def stop(self):
        self.operation("stop")

    def stop_velocity(self):
        self.operation("stop_velocity")

    def stop_motion(self, feedback):
        assert feedback.source_id == self.source
        self.stop()

    def disable_torque(self):
        self.operation("disable_torque")

    def close(self):
        self.operation("close")


class HostLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.events = []
        self.clock = patch(
            "alohamini.runtime.lifecycle.time.monotonic", side_effect=lambda: self.now
        )
        self.clock.start()
        self.addCleanup(self.clock.stop)
        self.devices = {source: MemoryDevice(self, source) for source in ("left", "right")}
        self.actuators = [
            ActuatorSpec(f"{source}_motor", source, 1, "sts3250") for source in self.devices
        ]
        self.host = HostSupervisor(self.devices, self.actuators)

    def command(self, sequence=0, *, client="pc", epoch=None, write=None):
        status = self.host.status
        identity = CommandIdentity(
            client,
            sequence,
            status.host_session_id,
            status.control_epoch if epoch is None else epoch,
        )
        return CommandSubmission(identity, write or (lambda: self.events.append((client, "write"))))

    def start(self):
        self.host.start()
        self.events.clear()

    def test_prepared_write_runs_after_owner_acceptance(self):
        self.start()
        events = []

        def prepare():
            events.append(("prepare", self.host.status.control_owner))
            return lambda: events.append(("stage", self.host.status.control_owner))

        command = self.command()
        result = self.host.cycle(CommandSubmission(command.identity, command.write, prepare))
        self.assertTrue(result.command_applied)
        self.assertEqual(events, [("prepare", None), ("stage", "pc")])
        self.assertNotIn(("pc", "write"), self.events)

    def test_noncallable_prepared_write_faults_without_claiming_owner(self):
        self.start()
        command = self.command()
        result = self.host.cycle(CommandSubmission(command.identity, command.write, lambda: 123))
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assertIsNone(result.status.control_owner)
        self.assertNotIn(("pc", "write"), self.events)

    def assert_cleanup(self, *, stop="stop"):
        cleanup = [
            (s, op)
            for s, op in self.events
            if op in ("stop", "stop_velocity", "disable_torque", "close")
        ]
        self.assertEqual(
            cleanup, [(s, op) for op in (stop, "disable_torque", "close") for s in self.devices]
        )

    def test_start_opens_only_and_first_cycle_reads_before_write(self):
        status = self.host.start()
        self.assertEqual(status.phase, HostPhase.STARTING)
        self.assertEqual(self.events, [("left", "connect"), ("right", "connect")])
        self.events.clear()
        result = self.host.cycle(self.command())
        self.assertEqual(self.events, [("left", "read"), ("right", "read"), ("pc", "write")])
        self.assertTrue(result.command_applied)
        self.assertEqual(result.status.phase, HostPhase.ACTIVE)

    def test_command_poll_follows_both_feedback_reads_in_same_cycle(self):
        self.start()

        def poll():
            self.assertEqual(self.events, [("left", "read"), ("right", "read")])
            return self.command()

        result = self.host.cycle(poll_command=poll)
        self.assertTrue(result.command_applied)
        self.assertEqual(self.events[-1], ("pc", "write"))

    def test_faulted_feedback_never_polls_or_executes_command(self):
        self.start()
        self.devices["right"].errors["read"] = OSError("timeout")
        polls = []
        result = self.host.cycle(poll_command=lambda: polls.append(True))
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assertFalse(polls)
        self.assertFalse(result.command_applied)
        self.assert_cleanup(stop="stop_velocity")

    def test_feedback_failure_never_holds_position_and_attempts_all_cleanup_after_errors(self):
        self.start()
        self.host.cycle(self.command())
        self.events.clear()
        self.devices["left"].errors.update(
            read=OSError("critical feedback timeout"),
            stop_velocity=OSError("velocity stop failed"),
            disable_torque=OSError("torque off failed"),
        )
        self.devices["right"].errors["close"] = OSError("close failed")
        poll = Mock()
        result = self.host.cycle(poll_command=poll)
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assertIn("critical feedback timeout", result.status.fault)
        self.assertFalse(result.command_applied)
        poll.assert_not_called()
        self.assert_cleanup(stop="stop_velocity")
        self.assertEqual(
            [(failure.source_id, failure.operation) for failure in result.status.cleanup_failures],
            [("left", "stop_velocity"), ("left", "disable_torque"), ("right", "close")],
        )

    def test_command_lease_starts_after_controller_device_writes(self):
        self.start()
        self.host.cycle(self.command())
        self.now += self.host.COMMAND_WATCHDOG_TIMEOUT_S + 1
        control = Mock()
        self.host._control = control

        def slow_write():
            self.now += self.host.COMMAND_WATCHDOG_TIMEOUT_S + 1

        control.supervise.side_effect = slow_write
        result = self.host.cycle(self.command(sequence=1))
        self.assertTrue(result.command_applied)
        self.assertEqual(result.status.watchdog_events, 0)
        self.assertEqual(self.host._last_command_s, self.now)
        control.supervise.assert_called_once()

    def test_controller_write_failure_does_not_renew_command_lease(self):
        self.start()
        self.host.cycle(self.command())
        previous = self.host._last_command_s
        self.now += 0.02
        self.host._control = Mock()
        self.host._control.supervise.side_effect = OSError("device write failed")
        result = self.host.cycle(self.command(sequence=1))
        self.assertFalse(result.command_applied)
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assertEqual(self.host._last_command_s, previous)

    def test_idle_host_does_not_trigger_command_watchdog(self):
        self.start()
        self.now = 100
        result = self.host.cycle()
        self.assertEqual(result.status.phase, HostPhase.READY)
        self.assertEqual(result.status.watchdog_events, 0)

    def test_only_current_owner_can_stop_and_renew_an_idle_lease(self):
        self.start()
        idle = IdleLease(self.command(1).identity)
        self.assertFalse(self.host.cycle(idle).command_applied)
        self.host.cycle(self.command())
        self.assertFalse(
            self.host.cycle(IdleLease(self.command(1, client="other").identity)).command_applied
        )
        self.assertEqual(self.host.status.phase, HostPhase.ACTIVE)
        self.assertTrue(self.host.cycle(idle).command_applied)
        self.assertFalse(self.host.cycle(idle).command_applied)
        self.assertEqual(self.host.status.control_owner, "pc")
        self.events.clear()
        self.assertTrue(self.host.cycle(IdleLease(self.command(2).identity)).command_applied)
        self.now += 5
        status = self.host.cycle().status
        self.assertEqual(status.watchdog_events, 0)
        self.assertIsNone(status.control_owner)
        self.assertEqual(status.control_epoch, 1)
        self.assertNotIn(("left", "stop"), self.events)
        self.assertFalse(self.host.cycle(idle).command_applied)

    def test_failed_idle_stop_latches_a_fault(self):
        self.start()
        self.host.cycle(self.command())
        self.devices["left"].errors["stop"] = OSError("stop failed")
        result = self.host.cycle(IdleLease(self.command(1).identity))
        self.assertFalse(result.command_applied)
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assertIn("Idle stop failed", result.status.fault)

    def test_context_manager_cleans_up_on_application_interrupt(self):
        with self.assertRaises(KeyboardInterrupt), self.host:
            self.events.clear()
            self.host.cycle(self.command())
            raise KeyboardInterrupt()
        self.assert_cleanup()
        self.assertEqual(self.host.status.phase, HostPhase.CLOSED)

    def test_interrupt_during_feedback_cleans_up_and_propagates(self):
        self.start()
        self.devices["left"].errors["read"] = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.host.cycle(self.command())
        self.assert_cleanup(stop="stop_velocity")
        self.assertEqual(self.host.status.phase, HostPhase.FAULT)

    @unittest.skipUnless(importlib.util.find_spec("scservo_sdk"), "optional SDK not installed")
    def test_real_feedback_reader_to_supervisor_fault_path(self):
        from tests.robots.test_feedback import MemorySerial, packet

        from alohamini.hardware.feetech import FeetechFeedbackReader

        self.start()
        for source, device in self.devices.items():
            response = packet(1, error=1 if source == "right" else 0)
            reader = FeetechFeedbackReader(
                MemorySerial([response]),
                [motor for motor in self.actuators if motor.bus == source],
                clock_id=self.host.status.host_session_id,
            )
            device.read_feedback = reader.read
        result = self.host.cycle(self.command())
        self.assertEqual(len(result.feedback), 2)
        self.assertEqual(result.feedback[1].samples["right_motor"].packet_error, 1)
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assertFalse(result.command_applied)
        self.assert_cleanup(stop="stop_velocity")

    def test_no_new_command_does_not_repeat_target_writes(self):
        self.start()
        self.host.cycle(self.command())
        self.events.clear()
        self.now += 0.02
        self.host.cycle()
        self.assertEqual(self.events, [("left", "read"), ("right", "read")])

    def test_valid_queued_command_renews_watchdog_before_expiry(self):
        self.start()
        self.host.cycle(self.command())
        queued = self.command(1)
        self.events.clear()
        self.now += self.host.COMMAND_WATCHDOG_TIMEOUT_S + 0.01
        result = self.host.cycle(queued)
        self.assertTrue(result.command_applied)
        self.assertEqual(result.status.control_epoch, 0)
        self.assertEqual(result.status.watchdog_events, 0)
        self.assertEqual(result.status.control_owner, "pc")
        self.events.clear()
        self.now += self.host.COMMAND_WATCHDOG_TIMEOUT_S + 0.01
        result = self.host.cycle()
        self.assertEqual(
            self.events, [("left", "read"), ("right", "read"), ("left", "stop"), ("right", "stop")]
        )
        self.assertEqual(result.status.control_epoch, 1)
        self.assertIsNone(result.status.control_owner)
        self.assertEqual(result.status.watchdog_events, 1)
        self.assertEqual(result.status.phase, HostPhase.READY)
        self.assertFalse(self.host.cycle(queued).command_applied)
        self.assertTrue(self.host.cycle(self.command(2)).command_applied)

    def test_watchdog_tolerates_gap_longer_than_old_one_second_limit(self):
        self.start()
        self.host.cycle(self.command())
        self.events.clear()
        self.now += 1.5
        result = self.host.cycle()
        self.assertEqual(result.status.watchdog_events, 0)
        self.assertEqual(result.status.control_owner, "pc")
        self.assertEqual(self.events, [("left", "read"), ("right", "read")])
        self.assertTrue(self.host.cycle(self.command(1)).command_applied)

    def test_watchdog_is_rechecked_after_bus_reads(self):
        self.start()
        self.host.cycle(self.command())
        self.events.clear()
        self.now += self.host.COMMAND_WATCHDOG_TIMEOUT_S - 0.001
        result = self.host.cycle()
        self.assertFalse(result.command_applied)
        self.assertEqual(
            self.events,
            [
                ("left", "read"),
                ("right", "read"),
                ("left", "stop"),
                ("right", "stop"),
            ],
        )

    def test_rejected_client_cannot_renew_lease(self):
        self.start()
        self.host.cycle(self.command())
        self.now += 0.7
        self.assertFalse(self.host.cycle(self.command(client="ros")).command_applied)
        self.now += self.host.COMMAND_WATCHDOG_TIMEOUT_S - 0.7 + 0.01
        self.assertEqual(self.host.cycle().status.watchdog_events, 1)

    def test_replayed_command_cannot_renew_lease(self):
        self.start()
        command = self.command()
        self.host.cycle(command)
        self.now += 0.7
        self.assertFalse(self.host.cycle(command).command_applied)
        self.now += self.host.COMMAND_WATCHDOG_TIMEOUT_S - 0.7 + 0.01
        self.assertEqual(self.host.cycle().status.watchdog_events, 1)

    def test_stop_failure_does_not_release_owner_and_cleans_other_bus(self):
        self.start()
        self.host.cycle(self.command())
        self.devices["left"].errors["stop"] = OSError("disconnected")
        self.events.clear()
        self.now += self.host.COMMAND_WATCHDOG_TIMEOUT_S + 0.01
        result = self.host.cycle()
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assertEqual(result.status.control_owner, "pc")
        self.assertEqual(result.status.control_epoch, 0)
        self.assertEqual(result.status.cleanup_failures[0].source_id, "left")
        self.assert_cleanup()

    def test_partial_connection_failure_cleans_every_attempted_device(self):
        self.devices["right"].errors["connect"] = OSError("open failed")
        with self.assertRaises(OSError):
            self.host.start()
        self.assertEqual(self.host.status.phase, HostPhase.FAULT)
        self.assert_cleanup()

    def test_cleanup_failures_do_not_skip_other_operations(self):
        self.start()
        self.devices["left"].errors.update(
            {operation: OSError(operation) for operation in ("stop", "disable_torque", "close")}
        )
        status = self.host.close()
        self.assertEqual(status.phase, HostPhase.FAULT)
        self.assertEqual(len(status.cleanup_failures), 3)
        self.assert_cleanup()

    def test_interrupt_during_cleanup_still_closes_other_devices(self):
        self.start()
        self.devices["left"].errors["stop"] = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.host.close()
        self.assert_cleanup()
        self.assertEqual(self.host.status.phase, HostPhase.FAULT)

    def test_feedback_exception_faults_before_command(self):
        self.start()
        self.devices["right"].errors["read"] = OSError("timeout")
        result = self.host.cycle(self.command())
        self.assertEqual(len(result.feedback), 1)
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assertIn(
            "Feedback read failed for source='right': OSError: timeout", result.status.fault
        )
        self.assertNotIn("motor=", result.status.fault)
        self.assertFalse(result.command_applied)
        self.assert_cleanup(stop="stop_velocity")

    def test_missing_feedback_without_driver_failure_names_the_source_and_motor(self):
        self.start()
        self.devices["right"].transform = lambda b: replace(b, samples={})
        poll = Mock()
        result = self.host.cycle(poll_command=poll)
        self.assertIn("source='right'", result.status.fault)
        self.assertIn("missing=['right_motor']", result.status.fault)
        self.assertNotIn("failed=", result.status.fault)
        self.assertNotIn("servo fault", result.status.fault)
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assertFalse(result.command_applied)
        poll.assert_not_called()
        self.assert_cleanup(stop="stop_velocity")

    def test_missing_unexpected_and_failed_feedback_preserves_the_original_reason(self):
        self.start()
        reason = (
            "Critical feedback unavailable: /dev/test_right right_motor (ID 6): "
            "Read 56: Feedback transaction deadline exceeded (attempts=1)"
        )
        self.devices["right"].transform = lambda b: replace(
            b,
            samples={"unexpected_motor": b.samples["right_motor"]},
            failures={"right_motor": reason},
        )
        poll = Mock()
        result = self.host.cycle(poll_command=poll)
        self.assertIn("source='right'", result.status.fault)
        self.assertIn("missing=['right_motor']", result.status.fault)
        self.assertIn("unexpected=['unexpected_motor']", result.status.fault)
        self.assertIn(f"failed=right_motor: {reason}", result.status.fault)
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assertFalse(result.command_applied)
        poll.assert_not_called()
        self.assert_cleanup(stop="stop_velocity")

    def test_feedback_failures_keep_all_motor_names_and_shared_deadline_reasons(self):
        self.host = HostSupervisor(
            self.devices,
            [*self.actuators, ActuatorSpec("left_elbow", "left", 2, "sts3250")],
        )
        self.start()
        failures = {
            "left_motor": "Critical feedback unavailable: shared transaction deadline exceeded",
            "left_elbow": "Critical feedback unavailable: shared transaction deadline exceeded",
        }
        self.devices["left"].transform = lambda b: replace(b, samples={}, failures=failures)
        result = self.host.cycle(self.command())
        self.assertIn("source='left'", result.status.fault)
        self.assertIn("missing=['left_elbow', 'left_motor']", result.status.fault)
        self.assertIn(
            "failed=left_elbow, left_motor: "
            "Critical feedback unavailable: shared transaction deadline exceeded",
            result.status.fault,
        )
        self.assertEqual(
            result.status.fault.count(
                "Critical feedback unavailable: shared transaction deadline exceeded"
            ),
            1,
        )
        self.assertNotIn("servo fault", result.status.fault)
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assertFalse(result.command_applied)
        self.assert_cleanup(stop="stop_velocity")

    def test_servo_and_missing_current_faults_include_motor_and_field_details(self):
        for packet_error, current in ((1, 0.1), (0, None), (1, None)):
            with self.subTest(packet_error=packet_error, current=current):
                self.host = HostSupervisor(self.devices, self.actuators)
                self.start()
                sample = MotorFeedback(
                    {},
                    packet_error=packet_error,
                    current_a=current,
                    field_errors={"current_raw": "Read current deadline exceeded"}
                    if current is None else {},
                )
                self.devices["right"].transform = lambda b, sample=sample: replace(
                    b, samples={"right_motor": sample}
                )
                poll = Mock()
                result = self.host.cycle(poll_command=poll)
                self.assertIn("source='right', motor='right_motor'", result.status.fault)
                self.assertIn(f"packet_error=0x{packet_error:02x}", result.status.fault)
                self.assertIn(f"current_a={current!r}", result.status.fault)
                self.assertEqual("servo fault" in result.status.fault, bool(packet_error))
                self.assertEqual("current unavailable" in result.status.fault, current is None)
                if current is None:
                    self.assertIn("current_raw", result.status.fault)
                    self.assertIn("Read current deadline exceeded", result.status.fault)
                self.assertEqual(result.status.phase, HostPhase.FAULT)
                self.assertFalse(result.command_applied)
                poll.assert_not_called()
                self.assert_cleanup(stop="stop_velocity")

    def test_partial_feedback_preserved_but_not_authorized_for_motion(self):
        self.start()
        self.devices["left"].transform = lambda b: replace(b, failures={"left_motor": "fault"})
        result = self.host.cycle(self.command())
        self.assertIn("left_motor", result.feedback[0].samples)
        self.assertIn("source='left'", result.status.fault)
        self.assertIn("failed=left_motor: fault", result.status.fault)
        self.assertNotIn("missing=", result.status.fault)

    def test_multi_bit_servo_fault_decodes_all_flags_and_voltage_in_host_fault(self):
        self.host = HostSupervisor(self.devices, self.actuators)
        self.start()
        sample = MotorFeedback(
            {"voltage_raw": 118},
            packet_error=0x25,
            current_a=0.1,
        )
        self.devices["right"].transform = lambda b: replace(b, samples={"right_motor": sample})
        result = self.host.cycle()
        self.assertIn("packet_error=0x25", result.status.fault)
        self.assertIn("Input voltage error", result.status.fault)
        self.assertIn("Overheat error", result.status.fault)
        self.assertIn("Overload error", result.status.fault)
        self.assertIn("11.8V", result.status.fault)

        # Distinct reasons in one batch are grouped separately without dropping any motor.
        self.host = HostSupervisor(
            self.devices,
            [*self.actuators, ActuatorSpec("left_elbow", "left", 2, "sts3250")],
        )
        self.start()
        mixed = {"left_motor": "timeout", "left_elbow": "corrupt"}
        self.devices["left"].transform = lambda b: replace(b, samples={}, failures=mixed)
        mixed_result = self.host.cycle()
        self.assertIn("left_elbow: corrupt; left_motor: timeout", mixed_result.status.fault)
        self.assertFalse(result.command_applied)
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assert_cleanup(stop="stop_velocity")

    def test_bad_bus_session_time_sequence_or_current_faults(self):
        transforms = [
            lambda b: replace(b, source_id="right"),
            lambda b: replace(b, clock_id="old-session"),
            lambda b: replace(b, request_started_s=0),
            lambda b: replace(b, received_s=b.received_s + 1),
            lambda b: replace(b, sequence=0),
            lambda b: replace(b, samples={}),
            lambda b: replace(b, samples={"left_motor": MotorFeedback({})}),
            lambda b: replace(
                b, samples={"left_motor": MotorFeedback({}, packet_error=1, current_a=0)}
            ),
        ]
        for transform in transforms:
            with self.subTest(transform=transform):
                self.host = HostSupervisor(self.devices, self.actuators)
                self.start()
                self.devices["left"].transform = lambda b: b
                self.host.cycle()
                self.devices["left"].transform = transform
                result = self.host.cycle(self.command())
                self.assertEqual(result.status.phase, HostPhase.FAULT)
                self.assertFalse(result.command_applied)
                self.assert_cleanup(stop="stop_velocity")

    def test_controller_observation_failure_after_valid_reads_keeps_normal_stop_path(self):
        control = Mock()
        control.observe.side_effect = RuntimeError("controller observation failed")
        self.host = HostSupervisor(self.devices, self.actuators, control=control)
        self.start()
        poll = Mock()
        result = self.host.cycle(poll_command=poll)
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assertIn("controller observation failed", result.status.fault)
        poll.assert_not_called()
        control.clear_targets.assert_called_once()
        self.assert_cleanup()

    def test_overload_trips_without_waiting_for_new_command(self):
        self.start()
        self.devices["right"].current = 4
        self.host.cycle(self.command())
        self.events.clear()
        self.now += 0.080
        result = self.host.cycle()
        self.assertEqual(result.status.current_trip.motor, "right_motor")
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assert_cleanup(stop="stop_velocity")

    def test_overload_stop_failure_still_attempts_both_buses_torque_off(self):
        self.start()
        self.devices["right"].current = 4
        self.host.cycle()
        self.events.clear()
        self.devices["left"].errors["stop_velocity"] = OSError("velocity write failed")
        self.devices["left"].errors["disable_torque"] = OSError("torque write failed")
        self.now += 0.080
        result = self.host.cycle()
        self.assertEqual(result.status.current_trip.motor, "right_motor")
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assert_cleanup(stop="stop_velocity")

    def test_command_write_failure_is_treated_as_possible_partial_write(self):
        self.start()

        def failing_write():
            self.events.append(("pc", "partial_write"))
            raise OSError("second bus failed")

        result = self.host.cycle(self.command(write=failing_write))
        self.assertFalse(result.command_applied)
        self.assertEqual(result.status.phase, HostPhase.FAULT)
        self.assert_cleanup()

    def test_fault_is_latched_close_is_idempotent_and_new_session_is_required(self):
        self.start()
        self.devices["left"].errors["read"] = OSError("lost")
        self.host.cycle()
        self.events.clear()
        self.assertEqual(self.host.close().phase, HostPhase.FAULT)
        with self.assertRaises(RuntimeError):
            self.host.cycle(self.command())
        with self.assertRaises(RuntimeError):
            self.host.start()
        self.assertFalse(self.events)
        restarted = HostSupervisor(self.devices, self.actuators)
        self.assertNotEqual(restarted.status.host_session_id, self.host.status.host_session_id)

    def test_normal_close_and_close_before_start(self):
        self.start()
        self.host.cycle(self.command())
        self.events.clear()
        self.assertEqual(self.host.close().phase, HostPhase.CLOSED)
        self.assertIsNone(self.host.status.control_owner)
        self.assert_cleanup()
        self.events.clear()
        self.host.close()
        self.assertFalse(self.events)
        unopened = HostSupervisor(self.devices, self.actuators)
        self.assertEqual(unopened.close().phase, HostPhase.CLOSED)
        self.assertFalse(self.events)

    def test_close_without_position_hold_zeroes_velocity_and_unloads_both_buses(self):
        self.start()
        self.events.clear()
        for device in self.devices.values():
            device.errors["stop"] = AssertionError("Must not write another arm target")
        status = self.host.close(hold_positions=False)
        self.assertEqual(status.phase, HostPhase.CLOSED)
        self.assertFalse(status.cleanup_failures)
        self.assertEqual(self.events, [
            ("left", "stop_velocity"), ("right", "stop_velocity"),
            ("left", "disable_torque"), ("right", "disable_torque"),
            ("left", "close"), ("right", "close"),
        ])

    def test_cross_thread_and_reentrant_calls_rejected(self):
        self.start()
        errors = []

        def other_thread():
            try:
                self.host.cycle()
            except RuntimeError as exc:
                errors.append(exc)

        thread = threading.Thread(target=other_thread)
        thread.start()
        thread.join(timeout=1)
        self.assertEqual(len(errors), 1)
        result = self.host.cycle(self.command(write=lambda: self.host.cycle()))
        self.assertEqual(result.status.phase, HostPhase.FAULT)

    def test_invalid_submission_faults_an_active_session(self):
        self.start()
        self.host.cycle(self.command())
        result = self.host.cycle({})
        self.assertEqual(result.status.phase, HostPhase.FAULT)

    def test_layout_validation_precedes_device_access(self):
        for devices, actuators in (
            ({}, []),
            (self.devices, []),
            (self.devices, [self.actuators[0]]),
            (self.devices, [*self.actuators, self.actuators[0]]),
        ):
            with self.assertRaises(ValueError):
                HostSupervisor(devices, actuators)
        self.assertFalse(self.events)

    def test_transient_feedback_read_misses_are_bounded_and_never_apply_commands(self):
        control = Mock()
        self.host = HostSupervisor(
            self.devices,
            self.actuators,
            control=control,
            max_transient_feedback_misses=2,
            max_transient_feedback_gap_s=0.10,
        )
        self.start()
        # First clean cycle establishes READY and baseline good feedback timestamp.
        first = self.host.cycle(self.command(0))
        self.assertTrue(first.command_applied and first.feedback_valid)
        self.assertEqual(first.status.phase, HostPhase.ACTIVE)
        last_cmd_s = self.host._last_command_s
        control.reset_mock()

        # Two consecutive transient read timeouts stay alive without polling/applying commands.
        self.devices["right"].errors["read"] = TimeoutError("usb blip")
        for _ in range(2):
            self.now += 0.02
            poll = Mock()
            missed = self.host.cycle(poll_command=poll)
            self.assertEqual(missed.status.phase, HostPhase.ACTIVE)
            self.assertFalse(missed.feedback_valid)
            self.assertFalse(missed.command_applied)
            poll.assert_not_called()
            control.observe.assert_not_called()
            control.supervise.assert_not_called()
            self.assertEqual(self.host._last_command_s, last_cmd_s)

        # Next clean cycle recovers and resets the consecutive miss counter.
        self.devices["right"].errors.pop("read")
        self.now += 0.02
        recovered = self.host.cycle(self.command(1))
        self.assertTrue(recovered.feedback_valid and recovered.command_applied)
        self.assertEqual(recovered.status.phase, HostPhase.ACTIVE)

        # Three consecutive transient-classified timeouts enter FAULT on the 3rd miss.
        self.events.clear()
        self.devices["right"].transform = lambda b: replace(
            b,
            samples={},
            failures={"right_motor": "Critical feedback unavailable: timeout"},
            transient_failures=frozenset({"right_motor"}),
        )
        for index in range(3):
            self.now += 0.02
            result = self.host.cycle()
            if index < 2:
                self.assertEqual(result.status.phase, HostPhase.ACTIVE)
                self.assertFalse(result.feedback_valid)
            else:
                self.assertEqual(result.status.phase, HostPhase.FAULT)
                self.assertFalse(result.feedback_valid)
                self.assertIn("Critical feedback unavailable: timeout", result.status.fault)
        self.assert_cleanup(stop="stop_velocity")

    def test_transient_tolerance_never_masks_servo_alarms_disconnects_gap_or_starting(self):
        # STARTING cycle miss faults immediately.
        self.host = HostSupervisor(
            self.devices, self.actuators, max_transient_feedback_misses=2
        )
        self.start()
        self.devices["right"].errors["read"] = TimeoutError("startup timeout")
        self.assertEqual(self.host.cycle().status.phase, HostPhase.FAULT)
        self.devices["right"].errors.pop("read")

        # Servo hardware alarm on one bus is never masked by a transient miss on the other bus.
        self.host = HostSupervisor(
            self.devices, self.actuators, max_transient_feedback_misses=2
        )
        self.start()
        self.host.cycle()
        self.devices["left"].errors["read"] = TimeoutError("left blip")
        self.devices["right"].transform = lambda b: replace(
            b, samples={"right_motor": MotorFeedback({}, packet_error=0x20, current_a=0.1)}
        )
        self.now += 0.02
        alarmed = self.host.cycle()
        self.assertEqual(alarmed.status.phase, HostPhase.FAULT)
        self.assertIn("Overload error", alarmed.status.fault)
        self.devices["left"].errors.pop("read")
        self.devices["right"].transform = lambda b: b

        # Unmarked batch.failures (default-deny) fault immediately on tick 1.
        self.host = HostSupervisor(
            self.devices, self.actuators, max_transient_feedback_misses=2
        )
        self.start()
        self.host.cycle()
        self.devices["right"].transform = lambda b: replace(
            b, samples={}, failures={"right_motor": "servo_error=0x20 (Overload error)"}
        )
        self.now += 0.02
        self.assertEqual(self.host.cycle().status.phase, HostPhase.FAULT)
        self.devices["right"].transform = lambda b: b

        # Structural missing current_a (without transient timeout) faults immediately.
        self.host = HostSupervisor(
            self.devices, self.actuators, max_transient_feedback_misses=2
        )
        self.start()
        self.host.cycle()
        self.devices["right"].transform = lambda b: replace(
            b, samples={"right_motor": MotorFeedback({"position_raw": 100}, current_a=None)}
        )
        self.now += 0.02
        self.assertEqual(self.host.cycle().status.phase, HostPhase.FAULT)
        self.devices["right"].transform = lambda b: b

        # Unexpected motor in samples or failures faults immediately even if marked transient.
        for bad_transform in (
            lambda b: replace(
                b,
                samples={"unexpected_motor": b.samples["right_motor"]},
                failures={"right_motor": "timeout"},
                transient_failures=frozenset({"right_motor"}),
            ),
            lambda b: replace(
                b,
                samples={},
                failures={"right_motor": "timeout", "unexpected_motor": "timeout"},
                transient_failures=frozenset({"right_motor", "unexpected_motor"}),
            ),
        ):
            self.devices["right"].transform = lambda b: b
            self.host = HostSupervisor(
                self.devices, self.actuators, max_transient_feedback_misses=2
            )
            self.start()
            self.host.cycle()
            self.devices["right"].transform = bad_transform
            self.now += 0.02
            self.assertEqual(self.host.cycle().status.phase, HostPhase.FAULT)
        self.devices["right"].transform = lambda b: b

        # Non-timeout OSError (e.g. disconnected USB) faults immediately.
        self.host = HostSupervisor(
            self.devices, self.actuators, max_transient_feedback_misses=2
        )
        self.start()
        self.host.cycle()
        self.devices["right"].errors["read"] = OSError("device disconnected")
        self.now += 0.02
        self.assertEqual(self.host.cycle().status.phase, HostPhase.FAULT)
        self.devices["right"].errors.pop("read")

        # Exceeding max_transient_feedback_gap_s faults with velocity_only cleanup.
        self.host = HostSupervisor(
            self.devices,
            self.actuators,
            max_transient_feedback_misses=2,
            max_transient_feedback_gap_s=0.05,
        )
        self.start()
        self.host.cycle()
        self.events.clear()
        self.devices["right"].errors["read"] = TimeoutError("slow blip")
        self.now += 0.06
        self.assertEqual(self.host.cycle().status.phase, HostPhase.FAULT)
        self.assert_cleanup(stop="stop_velocity")
        self.devices["right"].errors.pop("read")

        # Watchdog expiry during a transient miss faults immediately (cannot hold blindly).
        self.host = HostSupervisor(
            self.devices, self.actuators, max_transient_feedback_misses=2
        )
        self.start()
        self.host.cycle(self.command(0))
        self.now += self.host.COMMAND_WATCHDOG_TIMEOUT_S - 0.01
        self.host.cycle()
        self.events.clear()
        self.devices["right"].errors["read"] = TimeoutError("blip at watchdog expiry")
        self.now += 0.02
        self.assertEqual(self.host.cycle().status.phase, HostPhase.FAULT)
        self.assert_cleanup(stop="stop_velocity")
        self.devices["right"].errors.pop("read")

        # Command write errors (SyncWrite) always fault immediately under transient tolerance.
        self.host = HostSupervisor(
            self.devices, self.actuators, max_transient_feedback_misses=2
        )
        self.start()
        self.host.cycle()
        self.now += 0.02
        bad_write = self.command(
            0, write=lambda: (_ for _ in ()).throw(OSError("SyncWrite timeout"))
        )
        self.assertEqual(self.host.cycle(bad_write).status.phase, HostPhase.FAULT)

        # CurrentProtection preserves overcurrent accumulation across tolerated 1-2 tick misses.
        self.host = HostSupervisor(
            self.devices,
            self.actuators,
            max_transient_feedback_misses=2,
            max_transient_feedback_gap_s=0.10,
        )
        self.start()
        self.devices["right"].current = 4.0
        self.host.cycle()
        self.devices["right"].errors["read"] = TimeoutError("brief blip")
        self.now += 0.03
        self.assertEqual(self.host.cycle().status.phase, HostPhase.READY)
        self.now += 0.03
        self.assertEqual(self.host.cycle().status.phase, HostPhase.READY)
        self.devices["right"].errors.pop("read")
        self.now += 0.03
        tripped = self.host.cycle()
        self.assertEqual(tripped.status.phase, HostPhase.FAULT)
        self.assertEqual(tripped.status.current_trip.motor, "right_motor")
        self.devices["right"].current = 0.1


if __name__ == "__main__":
    unittest.main()

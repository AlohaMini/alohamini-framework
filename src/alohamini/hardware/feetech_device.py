# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Register layout and command encoding adapted from LeRobot FeetechMotorsBus.
"""Host-owned STS bus with explicit connection, preparation and torque enable."""

import logging
import math
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import MappingProxyType

from alohamini._validation import finite_number, identifier
from alohamini.calibration import EncoderCalibration
from alohamini.calibration.encoder import HostPositionUnits
from alohamini.calibration.servo import MotorCalibration
from alohamini.hardware.feedback import FeedbackBatch, MotorFeedback
from alohamini.hardware.feetech import (
    _FIELDS,
    _IO_BUDGET_S,
    _SERIAL_WRITE_TIMEOUT_HINT,
    _START,
    FeetechFeedbackReader,
    _PacketPort,
    decode_current_a,
    format_servo_error,
)
from alohamini.hardware.motors_bus import MotorsBus
from alohamini.model import ActuatorSpec

_MODEL_NUMBERS = {"sts3215": 777, "sts3250": 2825, "sts3095": 2569}
# Cyclic recovery is bounded per bus, regardless of the number of missing IDs.
# Give delayed full replies 10 ms before switching to short register reads.
_FEEDBACK_RECEIVE_GRACE_S = 0.010
_CRITICAL_FALLBACK_S = 0.020
# Leave time to check another ID if the first register does not respond.
_CRITICAL_REGISTER_S = 0.015
_FEEDBACK_FIELDS = {name: (offset + _START, width, sign) for name, offset, width, sign in _FIELDS}
# LeRobot's Feetech PortHandler patch allows 50 ms plus packet wire time.
# Acknowledged register transactions retain the source driver's 50 ms allowance.
# Group writes use this bounded USB allowance too; cyclic feedback and its
# explicitly bounded fallback retain their shorter deadlines.
_REGISTER_IO_BUDGET_S = 0.050
_REGISTER_ATTEMPTS = 4  # Source driver: initial attempt plus three transport retries.
# Feetech STS control table register addresses.
_FIRMWARE_MAJOR = 0
_FIRMWARE_MINOR = 1
_MODEL_NUMBER = 3
_RETURN_DELAY_TIME = 7
_MIN_POSITION_LIMIT = 9
_MAX_POSITION_LIMIT = 11
_MAX_VOLTAGE_LIMIT = 14
_MIN_VOLTAGE_LIMIT = 15
_MAX_TORQUE_LIMIT = 16
_PHASE = 18
_P_COEFFICIENT = 21
_D_COEFFICIENT = 22
_I_COEFFICIENT = 23
_INTEGRAL_LIMIT = 25
_HOMING_OFFSET = 31
_OPERATING_MODE = 33
_TORQUE_ENABLE = 40
_ACCELERATION = 41
_GOAL_POSITION = 42
_GOAL_TIME = 44
_GOAL_VELOCITY = 46
_OUTPUT_LIMIT = 48
_LOCK = 55
_PRESENT_VOLTAGE = 62
_MAXIMUM_ACCELERATION = 85
_PASSIVE_VOLTAGE_WARNING_READ_REGISTERS = frozenset(
    {
        _FIRMWARE_MAJOR,
        _FIRMWARE_MINOR,
        _MODEL_NUMBER,
        _RETURN_DELAY_TIME,
        _MIN_POSITION_LIMIT,
        _MAX_POSITION_LIMIT,
        _PHASE,
        _HOMING_OFFSET,
        _OPERATING_MODE,
    }
)
_PASSIVE_VOLTAGE_WARNING_WRITE_REGISTERS = frozenset(
    {
        _ACCELERATION,
        _MAXIMUM_ACCELERATION,
    }
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PositionMotionProfile:
    """Raw STS position-mode speed and acceleration register values."""

    goal_velocity: int = 2000
    acceleration: int = 100

    def __post_init__(self) -> None:
        if type(self.goal_velocity) is not int or not 1 <= self.goal_velocity <= 32767:
            raise ValueError("Position goal velocity must be an integer in [1, 32767]")
        if type(self.acceleration) is not int or not 0 <= self.acceleration <= 254:
            raise ValueError("Position acceleration must be an integer in [0, 254]")


@dataclass(frozen=True)
class PositionPID:
    """Raw STS position loop gains and optional firmware-specific integral cap."""

    p: int = 16
    i: int = 0
    d: int = 32
    integral_limit: int | None = None

    def __post_init__(self) -> None:
        if any(type(gain) is not int or not 0 <= gain <= 254 for gain in (self.p, self.i, self.d)):
            raise ValueError("Position PID gains must be integers in [0, 254]")
        if self.integral_limit is not None and (
            type(self.integral_limit) is not int or not 0 <= self.integral_limit <= 254
        ):
            raise ValueError("Integral cap must be an integer in [0, 254]")
        if self.i and not self.integral_limit:
            raise ValueError("Position integral gain requires a nonzero integral cap")

    @property
    def registers(self) -> tuple[tuple[int, int, int], ...]:
        if self.integral_limit is None:
            return (
                (_P_COEFFICIENT, 1, self.p),
                (_I_COEFFICIENT, 1, self.i),
                (_D_COEFFICIENT, 1, self.d),
            )
        return (
            (_INTEGRAL_LIMIT, 1, self.integral_limit),
            (_P_COEFFICIENT, 1, self.p),
            (_D_COEFFICIENT, 1, self.d),
            (_I_COEFFICIENT, 1, self.i),
        )


_DEFAULT_POSITION_PID = PositionPID()


class CalibrationMismatchError(ValueError):
    """Installed motor calibration differs from the explicitly selected file."""


class _TransientRegisterTimeoutError(ConnectionError):
    """Read-only register transaction missed its reply deadline without servo/OS faults."""


class DeviceOperationError(ConnectionError):
    """Some device operations failed; errors retain every attempted motor's result."""

    def __init__(self, errors: Mapping[str, str], *, context: str | None = None) -> None:
        self.errors = dict(errors)
        grouped: dict[str, list[str]] = {}
        for name, error in errors.items():
            grouped.setdefault(error, []).append(name)
        detail = "; ".join(f"{', '.join(names)}: {error}" for error, names in grouped.items())
        super().__init__(f"{context}: {detail}" if context else detail)


def _finish_cleanup(errors: Mapping[str, str], interrupts: Sequence[BaseException]) -> None:
    if interrupts:
        raise interrupts[0]
    if errors:
        raise DeviceOperationError(errors)


class FeetechBusDevice(MotorsBus):
    """Concrete HostDevice with an exclusive 1 Mbaud, 8N1 serial connection.

    Position joints require explicit device calibration and limits. Velocity
    limits are signed encoder ticks/s magnitudes, supplied by the robot layer
    (existing base: 3000; lift: 1300), not inferred from model names.

    connect checks identities and inspects existing modes/Profile without writes.
    Unconfigured buses can be read but cannot receive motion targets. prepare
    requires torque off, verifies installed calibration and initializes settings.
    Empty position/velocity maps select unconfigured calibration access; after
    calibration, reconnect with the saved parameters before preparing for motion.
    enable_torque replaces stale goals before enabling; it never homes the lift.
    write_targets is internal actuator I/O: the Host must apply current,
    collision, gripper and lift protection before invoking it.
    """

    def __init__(
        self,
        port: str,
        actuators: Sequence[ActuatorSpec],
        *,
        position_calibrations: Mapping[str, EncoderCalibration],
        velocity_limits: Mapping[str, int],
        position_units: Mapping[str, HostPositionUnits] | None = None,
        position_profiles: Mapping[str, PositionMotionProfile] | None = None,
        position_pid: Mapping[str, PositionPID] | None = None,
        hold_tolerance_rad: float = 0.0,
    ) -> None:
        if not isinstance(port, str) or not port or "\x00" in port:
            raise ValueError("Provide a serial device path")
        self._actuators = tuple(actuators)
        names, ids, buses = set(), set(), set()
        for motor in self._actuators:
            if not isinstance(motor, ActuatorSpec):
                raise TypeError("Expected ActuatorSpec values")
            identifier(motor.name, "motor name")
            identifier(motor.bus, "bus name")
            if motor.motor_model not in _MODEL_NUMBERS:
                raise ValueError("Unsupported STS motor model")
            if type(motor.motor_id) is not int or not 1 <= motor.motor_id <= 253:
                raise ValueError("Invalid motor ID")
            if motor.name in names or motor.motor_id in ids:
                raise ValueError("Duplicate motor name or ID")
            names.add(motor.name)
            ids.add(motor.motor_id)
            buses.add(motor.bus)
        # SDK packets allow 250 bytes: 8-byte header plus 3 bytes per 16-bit target.
        if not names or len(buses) != 1 or len(names) > 80:
            raise ValueError("Provide 1 to 80 motors on one bus")
        if set(position_calibrations) & set(velocity_limits):
            raise ValueError("A motor cannot be both position and velocity controlled")
        if (position_calibrations or velocity_limits) and (
            set(position_calibrations) | set(velocity_limits) != names
        ):
            raise ValueError("Every motor needs an explicit control mode")
        for calibration in position_calibrations.values():
            if not isinstance(calibration, EncoderCalibration):
                raise TypeError("Expected EncoderCalibration")
            if calibration.ticks_per_revolution != 4096 or calibration.position_min_rad is None:
                raise ValueError(
                    "STS position commands require 4096 ticks and explicit joint limits"
                )
        for limit in velocity_limits.values():
            if type(limit) is not int or not 1 <= limit <= 32767:
                raise ValueError("Velocity limits must fit the signed STS register")
        self._path = port
        finite_number(hold_tolerance_rad, "hold tolerance")
        if hold_tolerance_rad < 0:
            raise ValueError("Hold tolerance must be nonnegative")
        self._hold_tolerance_rad = hold_tolerance_rad
        super().__init__(position_calibrations=position_calibrations, position_units=position_units)
        if position_profiles is None:
            self._position_profiles = {name: PositionMotionProfile() for name in self._positions}
        else:
            if not isinstance(position_profiles, Mapping):
                raise TypeError("Position profiles must be a mapping")
            if position_profiles.keys() != self._positions.keys():
                raise ValueError(
                    "Position profiles must cover exactly the calibrated position motors"
                )
            if any(
                not isinstance(profile, PositionMotionProfile)
                for profile in position_profiles.values()
            ):
                raise TypeError("Expected PositionMotionProfile values")
            self._position_profiles = dict(position_profiles)
        self._position_pid = dict(position_pid or {})
        if not self._position_pid.keys() <= self._positions.keys():
            raise ValueError("PID overrides must match calibrated position motors")
        if not all(isinstance(pid, PositionPID) for pid in self._position_pid.values()):
            raise TypeError("Expected PositionPID values")
        for motor in self._actuators:
            pid = self._position_pid.get(motor.name)
            if (
                pid is not None
                and pid.integral_limit is not None
                and motor.motor_model != "sts3095"
            ):
                raise ValueError("Position integral cap is supported on STS3095 firmware 3.10")
        self._velocities = dict(velocity_limits)
        self._position_io_budget_s = (
            _IO_BUDGET_S if self._positions or self._velocities else _REGISTER_IO_BUDGET_S
        )
        self._ids = {motor.name: motor.motor_id for motor in self._actuators}
        self._serial = None
        self._reader = None
        self._handler = None
        self._verified: set[str] = set()
        self._modes: set[str] = set()
        self._ready = False
        self._prepared = False
        self._calibrating = False
        self._calibration_touched: set[str] | None = None
        self._passive = False
        self._passive_bus = False
        self._passive_voltage_warning_logged = False
        self._passive_holds: dict[str, tuple[int, int]] = {}
        self._released_velocities: set[str] = set()
        self._output_limit_baselines: dict[str, int] = {}
        self._output_limits: dict[str, float] = {}
        self._feedback_retry: dict[str, tuple[float, float]] = {}
        self._used = False
        self._thread = threading.get_ident()

    @property
    def actuators(self) -> tuple[ActuatorSpec, ...]:
        return self._actuators

    @property
    def is_open(self) -> bool:
        """Whether the serial port opened, even if motor verification later failed."""
        return self._serial is not None and self._serial.is_open

    @property
    def velocity_limits(self) -> Mapping[str, int]:
        return MappingProxyType(self._velocities)

    @property
    def position_profiles(self) -> Mapping[str, PositionMotionProfile]:
        return MappingProxyType(self._position_profiles)

    @property
    def output_limits(self) -> Mapping[str, float]:
        """Last confirmed RAM output limits, expressed as fractions of full output."""
        return MappingProxyType(self._output_limits)

    def _check_thread(self) -> None:
        if threading.get_ident() != self._thread:
            raise RuntimeError("Serial operations require the owning Host thread")

    def _packet_port(self, deadline: float | None = None, *, register: bool = False) -> _PacketPort:
        self._check_thread()
        if self._serial is None or not self._serial.is_open:
            raise ConnectionError("Serial device is not open")
        budget = _REGISTER_IO_BUDGET_S if register else _IO_BUDGET_S
        if deadline is not None:
            budget = min(budget, _CRITICAL_REGISTER_S)
        limit = time.monotonic() + budget
        return _PacketPort(
            self._serial,
            limit if deadline is None else min(limit, deadline),
            write_timeout_s=budget if register else None,
        )

    def _allow_passive_voltage_warning(self, address: int, width: int, value: int | None) -> bool:
        """Pure 0x01 input-voltage warnings are non-fatal on torque-OFF passive leaders."""
        if not self._passive_bus or self._passive_holds or self._calibrating:
            return False
        if value is None:
            return address in _PASSIVE_VOLTAGE_WARNING_READ_REGISTERS
        if address == _TORQUE_ENABLE:
            return width == 1 and value == 0
        return address in _PASSIVE_VOLTAGE_WARNING_WRITE_REGISTERS

    def _note_passive_voltage_warning(self, name: str) -> None:
        if self._passive_voltage_warning_logged:
            return
        self._passive_voltage_warning_logged = True
        logger.info(
            "%s [%s]: Passive leader servo %s (ID %d) reported input voltage warning "
            "(servo_error=0x01); continuing with torque OFF.",
            self._path,
            self._actuators[0].bus,
            name,
            self._ids[name],
        )

    def _read_register(
        self, name: str, address: int, width: int, *, deadline: float | None = None
    ) -> int:
        data = self._register_transaction(name, address, width, deadline=deadline)
        return int.from_bytes(data, "little")

    def _write_register(self, name: str, address: int, width: int, value: int) -> None:
        self._register_transaction(name, address, width, value=value)

    def _register_transaction(
        self,
        name: str,
        address: int,
        width: int,
        *,
        value: int | None = None,
        deadline: float | None = None,
    ) -> bytes:
        from scservo_sdk.scservo_def import COMM_RX_CORRUPT, COMM_RX_TIMEOUT, COMM_TX_FAIL
        from serial import SerialTimeoutException

        # Repeat only RAM target/Profile/output-limit writes, or torque OFF. Never blindly
        # repeat EEPROM, EEPROM lock, torque enable, or calibration commands.
        repeatable = (
            value is None
            or address
            in (
                _ACCELERATION,
                _GOAL_POSITION,
                _GOAL_TIME,
                _GOAL_VELOCITY,
                _OUTPUT_LIMIT,
                _MAXIMUM_ACCELERATION,
            )
            or (address == _TORQUE_ENABLE and value == 0)
        )
        attempts = _REGISTER_ATTEMPTS if deadline is None and repeatable else 1
        operation = f"Read {address}" if value is None else f"Write {address}={value}"
        if value is None and address == _MODEL_NUMBER:
            operation += " (model number register)"
        context = f"{self._path} {name} (ID {self._ids[name]}): {operation}"
        for attempt in range(attempts):
            port = self._packet_port(deadline, register=True)
            result, error = 0, 0
            transient_read_timeout = False
            try:
                if value is None:
                    result = self._handler.readTx(port, self._ids[name], address, width)
                else:
                    result = self._handler.writeTxOnly(
                        port, self._ids[name], address, width, list(value.to_bytes(width, "little"))
                    )
                expected = width if value is None else 0
                while result == 0:
                    packet, result = port.read_packet()
                    if result != 0:
                        break
                    if packet[2] != self._ids[name]:
                        port.note_protocol_anomaly("unexpected motor reply ID")
                        continue
                    error = packet[4]
                    # A voltage-only alarm does not invalidate proof that torque
                    # is OFF. Accept only a complete one-byte zero readback;
                    # torque ON, active/follower registers, EEPROM writes and
                    # combined faults stay strict.
                    if (
                        error == 0x01
                        and value is None
                        and address == _TORQUE_ENABLE
                        and width == 1
                        and len(packet) == 7
                        and packet[3] == 3
                        and packet[5] == 0
                    ):
                        if self._passive_bus:
                            self._note_passive_voltage_warning(name)
                        return b"\x00"
                    if (
                        error == 0x01
                        and len(packet) == expected + 6
                        and packet[3] == expected + 2
                        and self._allow_passive_voltage_warning(address, width, value)
                    ):
                        self._note_passive_voltage_warning(name)
                        return bytes(packet[5:-1])
                    if error:
                        break
                    # An old write ACK must not be decoded as a one-byte read
                    # (the SDK readTxRx otherwise slices its checksum as data).
                    if len(packet) == expected + 6 and packet[3] == expected + 2:
                        return bytes(packet[5:-1])
                    port.note_protocol_anomaly("unexpected reply frame length")
                if result == 0 and error:
                    reason = f"servo_error=0x{error:02x} ({format_servo_error(error)})"
                else:
                    transient_read_timeout = (
                        value is None
                        and error == 0
                        and result == COMM_RX_TIMEOUT
                        and not port.protocol_anomalies
                    )
                    reason = f"transport={result}, servo_error=0x{error:02x}"
                    description = {
                        COMM_RX_TIMEOUT: (
                            "No valid reply from servo before timeout"
                            if value is None
                            else "No acknowledgement from servo; command acceptance is unknown"
                        )
                        + ". Check motor power supply, bus cable, servo ID, and baud rate",
                        COMM_RX_CORRUPT: "Invalid servo reply (corrupt data or checksum error)",
                        COMM_TX_FAIL: ("Failed to send servo request; check USB/serial connection"),
                    }.get(result)
                    if description is not None:
                        reason = f"{description}; {reason}"
                    if port.protocol_anomalies:
                        reason += f"; corrupt serial frames ({', '.join(port.protocol_anomalies)})"
                retry = not error and result in (COMM_RX_TIMEOUT, COMM_RX_CORRUPT, COMM_TX_FAIL)
            except OSError as exc:
                if deadline is not None and not port.write_started:
                    error_cls = (
                        _TransientRegisterTimeoutError
                        if value is None
                        and isinstance(exc, TimeoutError)
                        and not port.protocol_anomalies
                        else ConnectionError
                    )
                    raise error_cls(f"{context}: request not sent: {exc}") from exc
                # Disconnected/closed ports and other OS errors are not transient
                # packet loss; do not spend retries on them.
                if not isinstance(exc, (TimeoutError, SerialTimeoutException)):
                    raise ConnectionError(f"{context}: {exc}") from exc
                reason, retry = str(exc), True
                if isinstance(exc, SerialTimeoutException):
                    reason += f"; {_SERIAL_WRITE_TIMEOUT_HINT}"
                elif isinstance(exc, TimeoutError):
                    if port.write_started and not port.write_completed:
                        # Request transmission itself timed out (not a receive timeout).
                        transient_read_timeout = False
                        reason = f"Serial write timed out while transmitting request; {reason}"
                    else:
                        transient_read_timeout = (
                            value is None and port.write_completed and not port.protocol_anomalies
                        )
                        description = (
                            "No valid reply from servo before timeout"
                            if value is None
                            else "Servo write timed out; command acceptance is unknown"
                        )
                        reason = (
                            f"{description}. Check motor power supply, bus cable, servo ID, "
                            f"and baud rate; {reason}"
                        )
                    if port.protocol_anomalies:
                        reason += f"; corrupt serial frames ({', '.join(port.protocol_anomalies)})"
            finally:
                port.is_using = False
            if not retry or attempt + 1 == attempts:
                error_cls = (
                    _TransientRegisterTimeoutError if transient_read_timeout else ConnectionError
                )
                raise error_cls(f"{context}: {reason} (attempts={attempt + 1})")
        raise AssertionError("Register transaction exhausted without a result")

    def connect(self, host_session_id: str) -> None:
        self._connect(host_session_id, passive=False)

    def connect_passive(self, host_session_id: str) -> None:
        """Verify a leader bus without reading follower motion Profile/PID fields."""
        if self._velocities or not self._positions:
            raise ValueError("Passive leaders must contain only calibrated position joints")
        self._connect(host_session_id, passive=True)

    def _connect(self, host_session_id: str, *, passive: bool) -> None:
        self._check_thread()
        identifier(host_session_id, "host_session_id")
        if self._used:
            raise RuntimeError("Create a new bus device for each Host session")
        self._used = True
        self._passive_bus = passive
        from scservo_sdk.protocol_packet_handler import protocol_packet_handler
        from serial import Serial

        self._handler = protocol_packet_handler()
        # Retain the object before open, so partial connection cleanup can close it.
        self._serial = Serial(
            port=None,
            baudrate=1_000_000,
            timeout=0,
            write_timeout=0.005,
            bytesize=8,
            parity="N",
            stopbits=1,
            exclusive=True,
        )
        self._serial.port = self._path
        try:
            self._serial.open()
            self._reader = FeetechFeedbackReader(
                self._serial, self._actuators, clock_id=host_session_id
            )
            profile_valid = True
            for motor in self._actuators:
                name = motor.name
                if self._read_register(name, _MODEL_NUMBER, 2) != _MODEL_NUMBERS[motor.motor_model]:
                    raise ConnectionError(f"Motor model mismatch: {name}")
                self._verified.add(name)
                if passive or (not self._positions and not self._velocities):
                    continue  # Passive/unconfigured access has no motion readiness.
                mode = 0 if name in self._positions else 1
                if self._read_register(name, _OPERATING_MODE, 1) == mode:
                    self._modes.add(name)
                else:
                    continue
                if mode == 0:
                    profile = self._position_profiles[name]
                    pid = self._position_pid.get(name, _DEFAULT_POSITION_PID)
                    for address, width, expected in (
                        (_GOAL_VELOCITY, 2, profile.goal_velocity),
                        (_ACCELERATION, 1, profile.acceleration),
                        *pid.registers,
                    ):
                        if self._read_register(name, address, width) != expected:
                            profile_valid = False
            # Source Feetech handshake applies to followers and calibration too.
            versions = {
                name: (
                    self._read_register(name, _FIRMWARE_MAJOR, 1),
                    self._read_register(name, _FIRMWARE_MINOR, 1),
                )
                for name in self._ids
            }
            if len(set(versions.values())) != 1:
                raise ConnectionError(f"{self._path}: Motor firmware versions differ: {versions}")
            for name, pid in self._position_pid.items():
                if pid.integral_limit is not None and versions[name] != (3, 10):
                    raise ConnectionError(f"{name}: tuned PID requires STS3095 firmware 3.10")
            self._ready = not passive and profile_valid and self._modes == self._ids.keys()
        except BaseException:
            # HostSupervisor owns stop/disable/close sequencing, including partial open.
            self._ready = False
            raise

    def read_feedback(self) -> FeedbackBatch:
        """Retain healthy blocks; retry failed optional telemetry with backoff.

        A failed full block must not make optional telemetry (temperature/load)
        a condition for control. Missing blocks use fresh critical-register
        reads, never cached values. Servo error flags remain fatal and cannot
        be cleared by a successful fallback. Retry a missing full block once
        before treating it as persistently unavailable.
        """
        self._check_thread()
        if self._reader is None or self._verified != self._ids.keys():
            raise ConnectionError("Bus identities have not passed connection validation")
        now = time.monotonic()
        retry = self._feedback_retry
        attempted = [name for name in self._ids if name not in retry]
        due = [name for name in self._ids if name in retry and now >= retry[name][0]]
        if due:
            attempted.append(min(due, key=lambda name: retry[name][0]))
        batch = self._reader.read(attempted, receive_grace_s=_FEEDBACK_RECEIVE_GRACE_S)
        if not batch.failures and not retry:
            return batch
        samples, failures = dict(batch.samples), dict(batch.failures)
        transient_failures = set(batch.transient_failures)
        for name in attempted:
            if name in samples:  # Includes faulted packets: never mask their errors.
                retry.pop(name, None)
            else:
                delay = 0.0 if name not in retry else min(max(retry[name][1], 0.5) * 2, 30.0)
                retry[name] = (batch.received_s + delay, delay)
        missing = [name for name in self._ids if name not in samples]
        # Do not delay fault handling to recover other motors after an alarm.
        if any(sample.packet_error for sample in samples.values()):
            return batch
        # A process resumed after a long scheduling pause must not start a new
        # recovery window. Early failures get at most the short-read budget.
        receive_limit = (
            batch.request_started_s + self._reader.read_budget_s + _FEEDBACK_RECEIVE_GRACE_S
        )
        deadline = min(batch.received_s, receive_limit) + _CRITICAL_FALLBACK_S
        for name in missing:
            primary_transient = name not in attempted or name in batch.transient_failures
            required = ["current_raw"]
            if name in self._positions or name == "lift_axis":
                required.append("position_raw")
            if name in self._velocities:
                required.append("velocity_raw")
            if name == "lift_axis":
                required.append("moving")
            values = {}
            try:
                for field in required:
                    address, width, sign = _FEEDBACK_FIELDS[field]
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"{self._path} {name} (ID {self._ids[name]}): Read {address}: "
                            "request not sent: shared fallback deadline exhausted"
                        )
                    value = self._read_register(name, address, width, deadline=deadline)
                    if sign is not None:
                        value = (value & ((1 << sign) - 1)) * (-1 if value & (1 << sign) else 1)
                    values[field] = value
                samples[name] = MotorFeedback(
                    values,
                    current_a=decode_current_a(values["current_raw"]),
                    field_errors={
                        field: "Full feedback block unavailable"
                        for field in _FEEDBACK_FIELDS
                        if field not in values
                    },
                )
                failures.pop(name, None)
                transient_failures.discard(name)
            except (OSError, ValueError) as exc:
                primary = batch.failures.get(name, "full block skipped during backoff")
                failures[name] = f"Critical feedback unavailable: {exc}; primary: {primary}"
                if primary_transient and isinstance(
                    exc, (TimeoutError, _TransientRegisterTimeoutError)
                ):
                    transient_failures.add(name)
                else:
                    transient_failures.discard(name)
        return replace(
            batch,
            received_s=time.monotonic(),
            samples=samples,
            failures=failures,
            transient_failures=frozenset(transient_failures),
        )

    def _write_verified(self, name: str, address: int, width: int, value: int) -> None:
        self._write_register(name, address, width, value)
        actual = self._read_register(name, address, width)
        if actual != value:
            raise ConnectionError(
                f"Register write not accepted: {name}, address {address} "
                f"({self._path}, ID {self._ids[name]}, raw actual={actual}, expected={value})"
            )

    def verify_calibration(self, calibrations: Mapping[str, MotorCalibration]) -> None:
        """Check torque-off and installed coordinates without configuring motion."""
        self._check_thread()
        self._prepared = self._ready = False
        self._passive = False
        if not self._positions and not self._velocities:
            raise RuntimeError("Reconnect with installed calibration before enabling motion")
        if self._verified != self._ids.keys() or calibrations.keys() != self._ids.keys():
            raise ValueError("Preparation requires every verified motor's calibration")
        for name, calibration in calibrations.items():
            if not isinstance(calibration, MotorCalibration) or calibration.id != self._ids[name]:
                raise ValueError(f"Calibration identity mismatch: {name}")
            if (
                name in self._positions
                and calibration.encoder_calibration() != self._positions[name]
            ):
                raise ValueError(f"Encoder coordinate mismatch: {name}")
            torque = self._read_register(name, _TORQUE_ENABLE, 1)
            if torque != 0:
                raise ConnectionError(
                    f"Expected torque OFF before preparation: {self._path} {name} "
                    f"(ID {self._ids[name]}), register 40 raw={torque}; startup aborted"
                )
            for address, expected in (
                (_HOMING_OFFSET, calibration.offset_register),
                (_MIN_POSITION_LIMIT, calibration.range_min),
                (_MAX_POSITION_LIMIT, calibration.range_max),
            ):
                actual = self._read_register(name, address, 2)
                if actual != expected:
                    raise CalibrationMismatchError(
                        f"Installed calibration mismatch: {name}, register {address} "
                        f"(raw actual={actual}, expected={expected})"
                    )

    def prepare_passive(self, calibrations: Mapping[str, MotorCalibration]) -> None:
        """Restore passive leader sampling configuration, preserving installed calibration.

        Both leaders must have torque disabled first. Changed return delay,
        single-turn Phase and mode fields are written and relocked; offsets,
        ranges, PID, protection settings and motion targets are never rewritten.
        """
        if self._velocities:
            raise ValueError("Passive leaders must contain only position joints")
        self.verify_calibration(calibrations)
        self._modes.clear()
        for motor in self._actuators:
            name = motor.name
            settings = [(_RETURN_DELAY_TIME, 1, 0), (_OPERATING_MODE, 1, 0)]
            if motor.motor_model == "sts3215":
                settings.append((_PHASE, 1, self._read_register(name, _PHASE, 1) & ~0x10))
            changed = [s for s in settings if self._read_register(name, s[0], s[1]) != s[2]]
            if changed:
                self._calibration_write(name, changed)
            # Require only the write ACK for these passive-arm acceleration
            # fields, without an additional register readback.
            self._write_register(name, _MAXIMUM_ACCELERATION, 1, 254)
            self._write_register(name, _ACCELERATION, 1, 254)
            self._modes.add(name)
        self._passive = True

    def read_positions(self, names: Sequence[str] | None = None) -> dict[str, int]:
        """Return fresh positions; passive sampling tolerates only the voltage flag.

        The source GroupSyncRead discarded servo error bytes. For torque-off
        calibration and verified passive leaders, a voltage-only flag does not
        invalidate encoder data. Other faults and transport failures still fail;
        full feedback and acknowledged register operations remain strict.
        """
        self._check_thread()
        if self._reader is None or self._verified != self._ids.keys():
            raise ConnectionError("Connect and verify the bus before reading positions")
        selected = list(self._ids) if names is None else list(names)
        if len(set(selected)) != len(selected) or not set(selected) <= self._ids.keys():
            raise ValueError("Position selection must contain distinct configured motors")
        passive = self._calibrating or (self._passive and not self._passive_holds)
        # Torque-off leader/calibration reads use the 50 ms register budget and
        # up to three retries. Host feedback and position holds retain their
        # separate, shorter cyclic budgets.
        timeout = _REGISTER_IO_BUDGET_S if passive else self._position_io_budget_s
        attempts = _REGISTER_ATTEMPTS if passive else 1
        context = (
            f"{self._path} [{self._actuators[0].bus}] SyncRead Present_Position (56), "
            f"IDs {[self._ids[name] for name in selected]}"
        )
        for attempt in range(attempts):
            try:
                batch = self._reader.read_positions(selected, timeout_s=timeout)
            except (OSError, ValueError) as exc:
                raise ConnectionError(f"{context}: {type(exc).__name__}: {exc}") from exc
            failures = {
                name: reason
                for name, reason in batch.failures.items()
                if not (
                    passive and name in batch.samples and batch.samples[name].packet_error == 0x01
                )
            }
            servo_fault = any(
                sample.packet_error and not (passive and sample.packet_error == 0x01)
                for sample in batch.samples.values()
            )
            if not failures:
                break
            if servo_fault or attempt + 1 == attempts:
                raise DeviceOperationError(
                    failures, context=f"{context}, after {attempt + 1} attempt(s)"
                )
            # Query the entire group again. Never merge positions from different
            # attempts or turn partial replies into a complete leader action.
        positions = {}
        for name in selected:
            sample = batch.samples.get(name)
            value = None if sample is None else sample.registers.get("position_raw")
            if (
                sample is None
                or (sample.packet_error and not (passive and sample.packet_error == 0x01))
                or type(value) is not int
                or not 0 <= value < 4096
            ):
                raise ConnectionError(f"Missing or invalid position: {name}")
            if self._passive_bus and sample.packet_error == 0x01:
                self._note_passive_voltage_warning(name)
            positions[name] = value
        return positions

    def read_handover_positions(self) -> dict[str, int]:
        """Strict, complete feedback for a leader that may be holding position.

        Unlike torque-off sampling, no voltage or other servo alarm is tolerated.
        Never clamp an out-of-range encoder reading into an apparent alignment.
        """
        self._check_thread()
        if not self._passive or self._reader is None:
            raise RuntimeError("Prepare a passive leader before handover")
        batch = self._reader.read()
        failures = dict(batch.failures)
        positions = {}
        for name in self._ids:
            sample = batch.samples.get(name)
            if sample is None:
                failures.setdefault(name, "Missing leader feedback")
                continue
            values = sample.registers
            status_raw = values.get("status_raw", -1)
            if sample.packet_error or status_raw != 0:
                reasons = []
                if sample.packet_error:
                    detail = format_servo_error(
                        sample.packet_error, voltage_raw=values.get("voltage_raw")
                    )
                    reasons.append(f"servo_error=0x{sample.packet_error:02x} ({detail})")
                if status_raw != 0:
                    reasons.append(f"status_raw={status_raw}")
                failures[name] = f"Leader servo alarm: {'; '.join(reasons)}"
                continue
            raw = values.get("position_raw")
            if type(raw) is not int or not 0 <= raw < 4096:
                failures[name] = "Invalid leader position"
                continue
            try:
                self._positions[name].validate_position(
                    self._positions[name].position_from_tick(raw)
                )
            except ValueError as exc:
                failures[name] = str(exc)
                continue
            if name in self._passive_holds:
                target, _ = self._passive_holds[name]
                if abs(raw - target) > 12:
                    failures[name] = "Leader position hold slipped; support the arm"
            positions[name] = raw
        if failures:
            raise DeviceOperationError(failures, context="Leader handover feedback")
        return positions

    def hold_passive_position(self, name: str, *, output_limit: float) -> None:
        """Latch one leader at its measured position; change RAM only.

        A small output ceiling assists manual support. It is not a calibrated
        torque value. Firmware voltage/current/temperature protections stay intact.
        """
        finite_number(output_limit, "Leader hold output limit")
        if not 0 < output_limit <= 1 or name not in self._positions:
            raise ValueError("Leader hold requires a known joint and output limit in (0, 1]")
        raw = self.read_handover_positions()[name]
        if name in self._passive_holds:
            return
        if self._read_register(name, _TORQUE_ENABLE, 1) != 0:
            raise RuntimeError("Leader must be unloaded before latching a hold")
        minimum = self._read_register(name, _MIN_VOLTAGE_LIMIT, 1)
        maximum = self._read_register(name, _MAX_VOLTAGE_LIMIT, 1)
        voltage = self._read_register(name, _PRESENT_VOLTAGE, 1)
        if not 0 < minimum < maximum or not minimum <= voltage <= maximum:
            raise RuntimeError(
                f"Leader voltage {voltage / 10:.1f}V is outside its configured protection "
                f"limits [{minimum / 10:.1f}V, {maximum / 10:.1f}V]"
            )
        ceiling = self._read_register(name, _OUTPUT_LIMIT, 2)
        persistent = self._read_register(name, _MAX_TORQUE_LIMIT, 2)
        if not 0 < ceiling <= 1000 or not 0 < persistent <= 1000:
            raise RuntimeError("Invalid leader output ceiling")
        # Register the attempt before I/O, so even a lost torque-enable ACK is
        # followed by explicit torque-off during cleanup.
        self._passive_holds[name] = (raw, ceiling)
        try:
            cap = min(ceiling, persistent, max(1, int(output_limit * 1000)))
            self._write_verified(name, _OUTPUT_LIMIT, 2, cap)
            self._write_verified(name, _GOAL_POSITION, 2, raw)
            self._write_verified(name, _TORQUE_ENABLE, 1, 1)
        except BaseException:
            self.release_passive_holds()
            raise

    def release_passive_holds(self) -> None:
        """Unload every attempted hold before restoring its original RAM cap."""
        if not self._passive_holds:
            return
        self._check_thread()
        failures, interrupts = {}, []
        for name in self._passive_holds:
            try:
                self._write_verified(name, _TORQUE_ENABLE, 1, 0)
            except BaseException as exc:
                failures[name] = str(exc)
                if not isinstance(exc, Exception):
                    interrupts.append(exc)
        if not failures:
            for name, (_, ceiling) in list(self._passive_holds.items()):
                try:
                    self._write_verified(name, _OUTPUT_LIMIT, 2, ceiling)
                    del self._passive_holds[name]
                except BaseException as exc:
                    failures[name] = str(exc)
                    if not isinstance(exc, Exception):
                        interrupts.append(exc)
        _finish_cleanup(failures, interrupts)

    def has_single_turn_leader_modes(self) -> bool:
        """Check the position mode and STS3215 Phase bit set by Home calibration."""
        self._check_thread()
        if self._reader is None or self._verified != self._ids.keys():
            raise ConnectionError("Verify every motor before inspecting leader modes")
        return all(
            motor.motor_model == "sts3215"
            and self._read_register(motor.name, _OPERATING_MODE, 1) == 0
            and not self._read_register(motor.name, _PHASE, 1) & 0x10
            for motor in self.actuators
        )

    def read_calibration(self) -> dict[str, MotorCalibration]:
        """Read verified motors' EEPROM offsets/ranges without writing registers.

        Software drive_mode is not stored in these registers; callers retain it
        from their installed JSON rather than infer inversion from the servo.
        """
        self._check_thread()
        if self._reader is None or self._verified != self._ids.keys():
            raise ConnectionError("Connect and verify every motor before reading calibration")
        result = {}
        for name, motor_id in self._ids.items():
            raw_offset = self._read_register(name, _HOMING_OFFSET, 2)
            if raw_offset & ~0xFFF:
                raise ValueError(f"Invalid STS homing offset: {name}")
            offset = raw_offset & 0x7FF
            result[name] = MotorCalibration(
                motor_id,
                0,
                -offset if raw_offset & 0x800 else offset,
                self._read_register(name, _MIN_POSITION_LIMIT, 2),
                self._read_register(name, _MAX_POSITION_LIMIT, 2),
            )
        return result

    def _calibration_write(self, name: str, settings: Sequence[tuple[int, int, int]]) -> None:
        """Changed EEPROM fields only, each acknowledged and read back, then locked."""
        primary = None
        unlocked = False
        relock = True
        try:
            changed = [s for s in settings if self._read_register(name, s[0], s[1]) != s[2]]
            if not changed and self._read_register(name, _LOCK, 1) == 1:
                relock = False
            if changed:
                # A missing ACK can still mean that the write took effect.
                if self._calibration_touched is not None:
                    self._calibration_touched.add(name)
                unlocked = True
                self._write_verified(name, _LOCK, 1, 0)
                for address, width, value in changed:
                    self._write_verified(name, address, width, value)
        except BaseException as exc:
            primary = exc
            raise
        finally:
            if relock:
                try:
                    self._write_verified(name, _LOCK, 1, 1)
                except Exception as exc:
                    if primary is None:
                        raise
                    if not isinstance(primary, Exception):
                        primary.add_note(f"Relock failed: {exc}")
                    elif not unlocked:
                        # EEPROM was never unlocked by this call; keep the primary
                        # read failure intact instead of duplicating the same bus/voltage
                        # error under a misleading "relock" fault.
                        logger.debug(
                            "Cleanup relock failed after pre-write read error on %s: %s",
                            name,
                            exc,
                        )
                    else:
                        raise DeviceOperationError(
                            {"register update": str(primary), "relock": str(exc)}
                        ) from primary

    @contextmanager
    def calibration_session(self):
        """Explicit, torque-off calibration transaction; no Host motion configuration.

        Restore the original calibration/mode for every attempted modification.
        Torque remains disabled, including after success; callers must reconnect.
        """
        self._check_thread()
        if self._positions or self._velocities or self._calibrating:
            raise RuntimeError("Use a separate unconfigured bus for calibration")
        with self._calibration_transaction():
            yield self

    @contextmanager
    def calibration_restore_session(self):
        """Restore startup calibration with rollback; require preparation afterwards."""
        self._check_thread()
        self._ready = self._prepared = self._passive = False
        with self._calibration_transaction():
            yield self

    @contextmanager
    def _calibration_transaction(self):
        self._check_thread()
        if self._calibrating:
            raise RuntimeError("Calibration transaction already active")
        if self._verified != self._ids.keys():
            raise ConnectionError("Verify every motor before calibration")
        fields = (
            (_RETURN_DELAY_TIME, 1),
            (_MIN_POSITION_LIMIT, 2),
            (_MAX_POSITION_LIMIT, 2),
            (_PHASE, 1),
            (_HOMING_OFFSET, 2),
            (_OPERATING_MODE, 1),
        )
        original = {}
        for name in self._ids:
            if self._read_register(name, _TORQUE_ENABLE, 1) != 0:
                raise ConnectionError("Disable both buses before calibration")
            original[name] = [(a, w, self._read_register(name, a, w)) for a, w in fields]
        touched = set()
        self._calibrating = True
        self._calibration_touched = touched
        try:
            yield self
        except BaseException as exc:
            errors = {}
            for name, settings in original.items():
                if name not in touched:
                    continue
                try:
                    self._calibration_write(name, settings)
                except BaseException as restore_error:
                    errors[name] = f"{type(restore_error).__name__}: {restore_error}"
            if errors:
                raise DeviceOperationError(
                    {"calibration": str(exc), **{f"restore {k}": v for k, v in errors.items()}}
                ) from exc
            raise
        finally:
            self._calibrating = False
            self._calibration_touched = None

    def configure_calibration(
        self, position_names: Sequence[str], *, preserve_other_motors: bool = False
    ) -> None:
        """Source position mode and STS3215 single-turn feedback; velocity axes stay off."""
        if not self._calibrating:
            raise RuntimeError("Open a torque-off calibration session first")
        names = set(position_names)
        if not names <= self._ids.keys():
            raise ValueError("Unknown calibration motor")
        for motor in self._actuators:
            if preserve_other_motors and motor.name not in names:
                continue
            settings = [
                (_RETURN_DELAY_TIME, 1, 0),
                (_OPERATING_MODE, 1, 0 if motor.name in names else 1),
            ]
            if motor.motor_model == "sts3215":
                settings.append((_PHASE, 1, self._read_register(motor.name, _PHASE, 1) & ~0x10))
            self._calibration_write(motor.name, settings)

    def write_calibration(self, calibrations: Mapping[str, MotorCalibration]) -> None:
        """Write source Homing_Offset / Min_Position_Limit / Max_Position_Limit fields."""
        if not self._calibrating:
            raise RuntimeError("Open a torque-off calibration session first")
        if not calibrations or not calibrations.keys() <= self._ids.keys():
            raise ValueError("Expected known calibration motors")
        for name, entry in calibrations.items():
            if not isinstance(entry, MotorCalibration) or entry.id != self._ids[name]:
                raise ValueError(f"Calibration identity mismatch: {name}")
        for name, entry in calibrations.items():
            self._calibration_write(
                name,
                [
                    (_HOMING_OFFSET, 2, entry.offset_register),
                    (_MIN_POSITION_LIMIT, 2, entry.range_min),
                    (_MAX_POSITION_LIMIT, 2, entry.range_max),
                ],
            )

    def set_half_turn_homings(self, names: Sequence[str]) -> dict[str, int]:
        """Source reset -> raw position -> position minus 2047 -> EEPROM offset."""
        if not names or len(set(names)) != len(names) or not set(names) <= self._ids.keys():
            raise ValueError("Expected unique configured calibration motors")
        reset = {name: MotorCalibration(self._ids[name], 0, 0, 0, 4095) for name in names}
        self.write_calibration(reset)
        positions = self.read_positions(names)
        offsets = {name: positions[name] - int(4095 / 2) for name in names}
        # Validate the entire batch before writing: +2048 cannot fit sign bit 11.
        entries = {
            name: MotorCalibration(self._ids[name], 0, offset, 0, 4095)
            for name, offset in offsets.items()
        }
        self.write_calibration(entries)
        return offsets

    def prepare(self, calibrations: Mapping[str, MotorCalibration]) -> None:
        """Verify calibration without rewriting it; configure only while torque is off.

        The robot startup must disable BOTH buses before preparing either one.
        EEPROM writes are limited to changed mode/PID/return-delay settings;
        current, overload and unloading protections are left untouched.
        """
        if self._passive_bus:
            raise RuntimeError(
                "Active motion preparation requires connect(), not connect_passive()"
            )
        self.verify_calibration(calibrations)
        self._modes.clear()
        for motor in self._actuators:
            name = motor.name
            position = name in self._positions
            settings = [(_RETURN_DELAY_TIME, 0), (_OPERATING_MODE, 0 if position else 1)]
            if motor.motor_model == "sts3215":
                settings.append((_PHASE, self._read_register(name, _PHASE, 1) & ~0x10))
            registers = [(address, 1, value) for address, value in settings]
            if position:
                pid = self._position_pid.get(name, _DEFAULT_POSITION_PID)
                if (
                    pid.integral_limit is not None
                    and self._read_register(name, _INTEGRAL_LIMIT, 1) != pid.integral_limit
                    and self._read_register(name, _I_COEFFICIENT, 1) != 0
                ):
                    self._calibration_write(name, [(_I_COEFFICIENT, 1, 0)])
                registers.extend(pid.registers)
            self._calibration_write(name, registers)
            self._modes.add(name)
            self._write_verified(name, _MAXIMUM_ACCELERATION, 1, 254)
            self._write_verified(
                name,
                _ACCELERATION,
                1,
                self._position_profiles[name].acceleration if position else 254,
            )
            self._write_verified(
                name,
                _GOAL_VELOCITY,
                2,
                self._position_profiles[name].goal_velocity if position else 0,
            )
            self._write_verified(name, _GOAL_TIME, 2, 0)
        # Configuration is not complete until every motor is confirmed unloaded
        # after all mode/Profile writes. Keep readiness false on any failure.
        for name in self._ids:
            self._write_verified(name, _TORQUE_ENABLE, 1, 0)
        # Single-turn feedback can hide a retained firmware turn after manual
        # movement/calibration. Do not let failed preparation or its cleanup
        # write a hold goal using that misleading position.
        self._modes.difference_update(self._positions)
        self._ensure_single_turn_references()
        self._modes.update(self._positions)
        self._prepared = self._ready = True

    def _ensure_single_turn_references(self) -> None:
        """Clear retained STS turns with torque off; restore the RAM Phase.

        Phase bit 4 hides turns in feedback, but does not clear the controller's
        turn count. A goal equal to wrapped feedback can therefore move a full
        turn. RESET 0x0A clears that count, not EEPROM (RECOVERY 0x06). Keep
        EEPROM locked, verify the result and never rewrite offsets or goals.
        """
        for name in self._positions:
            if self._read_register(name, _TORQUE_ENABLE, 1) != 0:
                raise ConnectionError(f"Position reference check requires torque OFF: {name}")
            if self._read_register(name, _LOCK, 1) != 1:
                raise ConnectionError(f"Position reference check requires EEPROM locked: {name}")
            phase = self._read_register(name, _PHASE, 1)
            primary = None
            try:
                if not phase & 0x10:
                    self._write_verified(name, _PHASE, 1, phase | 0x10)
                    time.sleep(0.02)  # Let firmware refresh the feedback representation.
                raw = self._read_register(name, _START, 2)
                position = -(raw & 0x7FFF) if raw & 0x8000 else raw
                if not 0 <= position < 4096:
                    self._reset_retained_turn(name, position)
            except BaseException as exc:
                primary = exc
                raise
            finally:
                if not phase & 0x10:
                    try:
                        self._write_verified(name, _PHASE, 1, phase)
                        time.sleep(0.02)
                    except Exception as exc:
                        if primary is None:
                            raise
                        if not isinstance(primary, Exception):
                            primary.add_note(f"Phase restoration failed: {exc}")
                        else:
                            raise DeviceOperationError(
                                {"position reference": str(primary), "restore Phase": str(exc)}
                            ) from primary
            if self._read_register(name, _TORQUE_ENABLE, 1) != 0:
                raise ConnectionError(f"Torque changed during position reference check: {name}")

    def _reset_retained_turn(self, name: str, previous: int) -> None:
        """One acknowledged RESET, then check coordinates and torque before proceeding.

        FEETECH magnetic-encoder protocol manual, section 1.3.9: RESET 0x0A.
        No broadcast, retry, mode switch, factory reset or torque-enable fallback.
        """
        fields = (
            (_MIN_POSITION_LIMIT, 2),
            (_MAX_POSITION_LIMIT, 2),
            (_PHASE, 1),
            (_HOMING_OFFSET, 2),
            (_OPERATING_MODE, 1),
            (_TORQUE_ENABLE, 1),
            (_GOAL_POSITION, 2),
            (_LOCK, 1),
        )
        before = {address: self._read_register(name, address, width) for address, width in fields}
        if (
            before[_TORQUE_ENABLE] != 0
            or before[_OPERATING_MODE] != 0
            or before[_LOCK] != 1
            or not before[_PHASE] & 0x10
        ):
            raise ConnectionError(f"Unsafe turn-reset state: {name}; startup aborted")
        port = self._packet_port(register=True)
        motor_id = self._ids[name]
        try:
            # txPacket supplies header/checksum; _PacketPort bounds the ACK wait.
            result = self._handler.txPacket(port, [0, 0, motor_id, 2, 0x0A, 0])
            while result == 0:
                packet, result = port.read_packet()
                if result:
                    break
                if packet[2] != motor_id or len(packet) != 6:
                    continue
                if packet[4]:
                    detail = format_servo_error(packet[4])
                    raise ConnectionError(f"RESET servo_error=0x{packet[4]:02x} ({detail})")
                break
            if result:
                raise ConnectionError(f"RESET transport={result}")
            time.sleep(0.02)
            for address, width in fields:
                if self._read_register(name, address, width) != before[address]:
                    raise ConnectionError(f"RESET changed register {address}")
            current = self._read_register(name, _START, 2)
            delta = (current - previous % 4096 + 2048) % 4096 - 2048
            if not 0 <= current < 4096 or abs(delta) > 4:
                raise ConnectionError(
                    f"RESET position verification failed: {previous} -> {current}"
                )
        except Exception as exc:
            raise ConnectionError(
                f"Cannot clear retained encoder turn: {self._path} {name} (ID {motor_id}); "
                f"{exc}. Power-cycle the motor supply (not just USB), then reuse calibration."
            ) from exc
        finally:
            port.is_using = False
        logger.info("Cleared retained encoder turn: %s, %s -> %s", name, previous, current)

    def _hold_position_target(self, name: str, tick: int) -> int:
        """Keep feedback unchanged; project only endpoint noise into legal goals."""
        if type(tick) is not int or not 0 <= tick < 4096:
            raise ConnectionError(f"Invalid single-turn position feedback: {name}")
        calibration = self._positions[name]
        position = calibration.position_from_tick(tick)
        lower, upper = calibration.position_min_rad, calibration.position_max_rad
        target = min(upper, max(lower, position))
        if abs(target - position) > self._hold_tolerance_rad + 1e-12:
            bounds = sorted(calibration.position_to_tick(value) for value in (lower, upper))
            excess_deg = math.degrees(abs(target - position))
            tolerance_deg = math.degrees(self._hold_tolerance_rad)
            raise ConnectionError(
                f"Cannot hold {self._path} {name} (ID {self._ids[name]}): "
                f"position {tick} is outside the calibrated range [{bounds[0]}, {bounds[1]}] "
                f"by {excess_deg:.2f} deg (endpoint tolerance {tolerance_deg:g} deg); "
                "check joint position and calibration before enabling."
            )
        return tick if target == position else calibration.position_to_tick(target)

    def enable_torque(self) -> None:
        """Refresh and read back every safe target before enabling any motor.

        The caller must prepare all buses first and clean up all of them after
        any failure. Sequential enabling is not an atomic multi-bus operation.
        """
        self._check_thread()
        if not self._prepared or not self._ready:
            raise RuntimeError("Prepare the bus before enabling torque")
        self.stop()
        for name in self._ids:
            self._write_verified(name, _TORQUE_ENABLE, 1, 1)
            self._released_velocities.discard(name)

    def release_velocity(self, name: str) -> None:
        """Zero and unload one verified velocity axis without disabling its bus."""
        self._check_thread()
        if name not in self._velocities or name not in self._verified or name not in self._modes:
            raise ValueError("Release requires a verified velocity-controlled motor")
        errors, interrupts = {}, []
        # Attempt torque-off even if the zero-speed write fails.
        for address, width in ((_GOAL_VELOCITY, 2), (_TORQUE_ENABLE, 1)):
            try:
                self._write_verified(name, address, width, 0)
            except BaseException as exc:
                errors[f"{name} register {address}"] = f"{type(exc).__name__}: {exc}"
                if not isinstance(exc, Exception):
                    interrupts.append(exc)
        _finish_cleanup(errors, interrupts)
        self._released_velocities.add(name)

    def _sync_write(self, address: int, values: Mapping[str, int]) -> None:
        if not values:
            return
        from serial import SerialTimeoutException

        params = []
        for name, value in values.items():
            params.extend([self._ids[name], *value.to_bytes(2, "little")])
        # USB scheduling can exceed the serial port's 5 ms feedback default.
        # Allow the same 50 ms ceiling as register I/O, without a fixed delay,
        # ACK wait, or retry of a possibly partially transmitted motion packet.
        port = self._packet_port(register=True)
        register = {_GOAL_POSITION: "Goal_Position", _GOAL_VELOCITY: "Goal_Velocity"}[address]
        motors = ", ".join(f"{name} (ID {self._ids[name]})" for name in values)
        context = f"{self._path} SyncWrite {register} ({address}) [{motors}]"
        try:
            result = self._handler.syncWriteTxOnly(port, address, 2, params, len(params))
        except OSError as exc:
            detail = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, SerialTimeoutException):
                detail += f"; {_SERIAL_WRITE_TIMEOUT_HINT}"
            raise ConnectionError(f"{context}: {detail}") from exc
        finally:
            port.is_using = False
        if result != 0:
            raise ConnectionError(f"{context}: transport={result}")

    def write_targets(
        self, *, positions_rad: Mapping[str, float], velocities_raw: Mapping[str, int]
    ) -> None:
        """Validate the entire submission before I/O; group writes have no servo ACK.

        Missing targets are not synthesized. Velocity conversion/saturation and
        task-level safety belong to the robot layer, not this register transport.
        """
        self._check_thread()
        if not self._ready:
            raise ConnectionError("Bus has not passed connection validation")
        if not positions_rad and not velocities_raw:
            raise ValueError("Empty motor command")
        if not positions_rad.keys() <= self._positions.keys():
            raise ValueError("Unknown position-controlled motor")
        if not velocities_raw.keys() <= self._velocities.keys():
            raise ValueError("Unknown velocity-controlled motor")
        positions = self.encode_positions(positions_rad)
        velocities = {}
        for name, value in velocities_raw.items():
            if type(value) is not int or abs(value) > self._velocities[name]:
                raise ValueError(f"Velocity target exceeds configured limit: {name}")
            velocities[name] = abs(value) | (0x8000 if value < 0 else 0)
        for name in tuple(velocities):
            if name not in self._released_velocities:
                continue
            if velocities[name] == 0:
                # Do not rewrite an idle goal after explicitly unloading the axis.
                del velocities[name]
                continue
            self._write_verified(name, _GOAL_VELOCITY, 2, 0)
            self._write_verified(name, _TORQUE_ENABLE, 1, 1)
            self._released_velocities.remove(name)
        self._sync_write(_GOAL_POSITION, positions)
        self._sync_write(_GOAL_VELOCITY, velocities)

    def ensure_position_targets(self, positions_rad: Mapping[str, float]) -> None:
        """Confirm accepted position goals before the robot layer raises output.

        Reuse matching goals; repair missing group-write targets with an
        acknowledged write and readback. This confirms the target register,
        not physical motion, and never enables torque or changes output caps.
        """
        self._check_thread()
        if not self._ready or self._verified != self._ids.keys() or self._modes != self._ids.keys():
            raise ConnectionError("Bus has not passed connection validation")
        if not positions_rad or not positions_rad.keys() <= self._positions.keys():
            raise ValueError("Expected nonempty known position-controlled motors")
        positions = self.encode_positions(positions_rad)
        for name, target in positions.items():
            if self._read_register(name, _GOAL_POSITION, 2) != target:
                self._write_verified(name, _GOAL_POSITION, 2, target)

    def _encode_output_limits(self, limits: Mapping[str, float]) -> dict[str, int]:
        self._check_thread()
        if not self._ready or self._verified != self._ids.keys() or self._modes != self._ids.keys():
            raise ConnectionError("Bus has not passed connection validation")
        if not limits or not limits.keys() <= self._positions.keys():
            raise ValueError("Output limits require known position-controlled motors")
        encoded = {}
        for name, value in limits.items():
            finite_number(value, f"Output limit for {name}")
            if not 0 <= value <= 1:
                raise ValueError(f"Output limit must be between zero and one: {name}")
            encoded[name] = int(value * 1000)
        return encoded

    def initialize_output_limits(self, limits: Mapping[str, float]) -> dict[str, float]:
        """Initialize torque-off RAM caps from the persistent maximum at register 16.

        prepare establishes torque-off for the whole bus. Recheck every selected
        position motor before changing any cap, then treat persistent settings as
        authoritative over RAM left by a previous Host. EEPROM is never changed.
        """
        encoded = self._encode_output_limits(limits)
        for name in encoded:
            torque = self._read_register(name, _TORQUE_ENABLE, 1)
            if torque != 0:
                raise ConnectionError(
                    f"Expected torque OFF before output initialization: {self._path} {name} "
                    f"(ID {self._ids[name]}), register 40 raw={torque}; startup aborted"
                )
        baselines, actual = {}, {}
        for name in encoded:
            baseline = self._read_register(name, _MAX_TORQUE_LIMIT, 2)
            current = self._read_register(name, _OUTPUT_LIMIT, 2)
            if not 0 <= baseline <= 1000:
                raise ConnectionError(f"Invalid STS maximum output limit: {name}, raw={baseline}")
            if not 0 <= current <= 1000:
                raise ConnectionError(f"Invalid STS output limit: {name}, raw={current}")
            baselines[name] = baseline
            actual[name] = current / 1000
        self._output_limit_baselines.update(baselines)
        self._output_limits.update(actual)
        return self.write_output_limits(limits)

    def write_output_limits(self, limits: Mapping[str, float]) -> dict[str, float]:
        """Set acknowledged RAM output caps for calibrated position motors.

        Fractions are truncated to STS per-mille units and bounded by the captured
        ceiling: persistent register 16 after initialization, otherwise register
        48 on first access. The robot layer selects the grippers.
        """
        encoded = self._encode_output_limits(limits)

        # Capture every missing value before changing any register. A failed
        # write invalidates its cached actual value but retains the original cap.
        for name in encoded:
            if name not in self._output_limits:
                current = self._read_register(name, _OUTPUT_LIMIT, 2)
                if not 0 <= current <= 1000:
                    raise ConnectionError(f"Invalid STS output limit: {name}, raw={current}")
                self._output_limit_baselines.setdefault(name, current)
                self._output_limits[name] = current / 1000
        for name, value in encoded.items():
            effective = min(value, self._output_limit_baselines[name])
            if self._output_limits[name] != effective / 1000:
                del self._output_limits[name]
                self._write_verified(name, _OUTPUT_LIMIT, 2, effective)
                self._output_limits[name] = effective / 1000
        return {name: self._output_limits[name] for name in encoded}

    def stop_motion(self, feedback: FeedbackBatch) -> None:
        """Watchdog stop: hold measured arm positions and zero base/lift velocity.

        Fast cyclic stop path distinct from the acknowledged stop/readback used
        for startup and fault cleanup. Group writes confirm transmission, not
        servo acceptance or standstill.
        """
        self._check_thread()
        if self._modes != self._ids.keys() or feedback.source_id != self._actuators[0].bus:
            raise ConnectionError("Watchdog stop requires verified modes and matching feedback")
        positions = {}
        for name in self._positions:
            sample = feedback.samples.get(name)
            tick = None if sample is None else sample.registers.get("position_raw")
            if (
                sample is None
                or sample.packet_error
                or name in feedback.failures
                or type(tick) is not int
                or not 0 <= tick < 4096
            ):
                raise ConnectionError(f"Invalid watchdog position feedback: {name}")
            positions[name] = self._hold_position_target(name, tick)
        velocities = {name: 0 for name in self._velocities if name not in self._released_velocities}
        lift = velocities.pop("lift_axis", None)
        errors, interrupts = {}, []
        operations = [
            ("arms", lambda: self._sync_write(_GOAL_POSITION, positions)),
            ("base", lambda: self._sync_write(_GOAL_VELOCITY, velocities)),
        ]
        if lift is not None:
            operations.append(
                ("lift_axis", lambda: self._write_register("lift_axis", _GOAL_VELOCITY, 2, 0))
            )
        for name, operation in operations:
            try:
                operation()
            except BaseException as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
                if not isinstance(exc, Exception):
                    interrupts.append(exc)
        _finish_cleanup(errors, interrupts)

    def stop_velocity(self) -> None:
        """Zero base/lift targets without holding overloaded position joints."""
        self._check_thread()
        errors = {}
        interrupts = []
        for name in self._velocities:
            try:
                if name not in self._modes:
                    if name in self._verified and self._read_register(name, _TORQUE_ENABLE, 1) == 0:
                        continue  # Cancelled startup: unloaded axis needs no motion target.
                    raise ConnectionError("Operating mode not verified; no target written")
                if name in self._released_velocities:
                    self.release_velocity(name)
                    continue
                self._write_register(name, _GOAL_VELOCITY, 2, 0)
                if self._read_register(name, _GOAL_VELOCITY, 2) != 0:
                    raise ConnectionError("Velocity stop target was not accepted")
            except BaseException as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
                if not isinstance(exc, Exception):
                    interrupts.append(exc)
        _finish_cleanup(errors, interrupts)

    def stop(self) -> None:
        """Zero velocity axes, then replace position targets using a fresh read.

        Each target is read back. This confirms the target register, not physical
        standstill. Endpoint noise uses the nearest legal goal within tolerance;
        missing, faulted or farther out-of-range positions never become goals.
        """
        self._check_thread()
        errors, interrupts = {}, []
        try:
            self.stop_velocity()
        except DeviceOperationError as exc:
            errors.update(exc.errors)
        except BaseException as exc:
            errors["velocity stop"] = f"{type(exc).__name__}: {exc}"
            if not isinstance(exc, Exception):
                interrupts.append(exc)
        if self._positions:
            try:
                batch = (
                    self._reader.read_positions(
                        [name for name in self._positions if name in self._modes],
                        timeout_s=_REGISTER_IO_BUDGET_S,
                    )
                    if self._reader is not None
                    else None
                )
            except BaseException as exc:
                batch = None
                errors["feedback"] = f"{type(exc).__name__}: {exc}"
                if not isinstance(exc, Exception):
                    interrupts.append(exc)
            for name in self._positions:
                try:
                    if name not in self._modes or batch is None:
                        if (
                            name in self._verified
                            and self._read_register(name, _TORQUE_ENABLE, 1) == 0
                        ):
                            continue
                        raise ConnectionError(
                            "No verified mode and fresh feedback for position hold"
                        )
                    sample = batch.samples.get(name)
                    if sample is not None and (sample.packet_error or name in batch.failures):
                        raise ConnectionError("Position feedback missing or faulted")
                    # A missing group reply may still have a fresh single-register
                    # response. Never replace servo fault flags or use cached goals.
                    position = (
                        self._read_register(name, _START, 2)
                        if sample is None
                        else sample.registers.get("position_raw")
                    )
                    position = self._hold_position_target(name, position)
                    self._write_register(name, _GOAL_POSITION, 2, position)
                    if self._read_register(name, _GOAL_POSITION, 2) != position:
                        raise ConnectionError("Position hold target was not accepted")
                except BaseException as exc:
                    errors[name] = f"{type(exc).__name__}: {exc}"
                    if not isinstance(exc, Exception):
                        interrupts.append(exc)
        _finish_cleanup(errors, interrupts)

    def disable_torque(self) -> None:
        """Unload every verified motor, then restore captured RAM output ceilings."""
        self._check_thread()
        self._ready = False
        self._prepared = False
        self._passive = False
        errors = {}
        interrupts = []
        for name in self._ids:
            if name not in self._verified:
                errors[name] = "Motor identity not verified; no register written"
                continue
            try:
                self._write_register(name, _TORQUE_ENABLE, 1, 0)
                if self._read_register(name, _TORQUE_ENABLE, 1) != 0:
                    raise ConnectionError("Torque disable was not accepted")
            except BaseException as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
                if not isinstance(exc, Exception):
                    interrupts.append(exc)
        # Raising a cap is safe only after every motor's torque-off readback has
        # succeeded. Keep unload failures intact and leave all caps in place.
        if not errors and not interrupts:
            for name, baseline in self._output_limit_baselines.items():
                try:
                    if self._output_limits.get(name) != baseline / 1000:
                        self._output_limits.pop(name, None)
                        self._write_verified(name, _OUTPUT_LIMIT, 2, baseline)
                        self._output_limits[name] = baseline / 1000
                except BaseException as exc:
                    errors[f"{name} output limit"] = f"{type(exc).__name__}: {exc}"
                    if not isinstance(exc, Exception):
                        interrupts.append(exc)
        _finish_cleanup(errors, interrupts)

    def close(self) -> None:
        """Release the port only; HostSupervisor must stop and disable first."""
        self._check_thread()
        self._ready = False
        self._passive = False
        if self._serial is not None:
            self._serial.close()

"""Malformed servo traffic must not consume a following complete legal reply."""

import importlib.util
import os
import time
from unittest.mock import patch

import pytest

from alohamini.hardware.feetech import FeetechFeedbackReader, _PacketPort
from tests.robots.test_feedback import MemorySerial, motors, packet

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("scservo_sdk") is None, reason="optional Feetech SDK not installed"
)


class FragmentedSerial(MemorySerial):
    def __init__(self, wire, size):
        super().__init__([wire])
        self.size = size

    def read(self, size):
        return super().read(min(size, self.size))


def read(serial, *, positions=False):
    reader = FeetechFeedbackReader(serial, motors(1, 2), clock_id="offline-test")
    return reader.read_positions() if positions else reader.read()


def test_truncated_reply_does_not_swallow_the_next_complete_motor_packet():
    complete = packet(2)
    serial = MemorySerial([packet(1)[:6] + complete])
    result = read(serial)
    assert set(result.samples) == {"joint_2"}
    assert set(result.failures) == {"joint_1"}
    assert result.samples["joint_2"].registers["position_raw"] == 1234
    assert len(serial.writes) == 1


@pytest.mark.parametrize("length", [0, 1])
def test_impossible_status_length_does_not_abort_before_a_complete_legal_reply(length):
    # These six bytes cannot be a status packet: LENGTH must include ERROR and CHECKSUM.
    invalid = bytes([255, 255, 1, length, 0, 0])
    serial = MemorySerial([invalid + packet(2)])
    result = read(serial)
    assert set(result.samples) == {"joint_2"}
    assert set(result.failures) == {"joint_1"}
    assert result.samples["joint_2"].current_a == pytest.approx(0.117)
    assert len(serial.writes) == 1


@pytest.mark.parametrize("fragment", [1, 2, 7])
def test_complete_replies_split_across_reads_are_not_mistaken_for_broken_packets(fragment):
    serial = FragmentedSerial(b"noise\xff" + packet(2) + packet(1), fragment)
    result = read(serial)
    assert set(result.samples) == {"joint_1", "joint_2"}
    assert not result.failures
    assert len(serial.writes) == 1


@pytest.mark.skipif(os.name != "posix", reason="POSIX serial descriptor")
@pytest.mark.parametrize("arrival", ["ready", "timeout", "descheduled"])
def test_empty_read_waits_only_for_remaining_budget_and_preserves_partial_packet(arrival):
    wire = packet(1)
    serial = MemorySerial([wire[:4]])
    serial.fileno = lambda: 17
    now = [1.0]

    def wait(readers, writers, errors, timeout):
        assert (readers, writers, errors) == ([17], [], [])
        assert timeout == pytest.approx(0.0083)
        if arrival == "timeout":
            now[0] += timeout
            return [], [], []
        serial.pending = wire[4:]
        now[0] += 0.001 if arrival == "ready" else 0.012
        return readers, [], []

    with (
        patch("alohamini.hardware.feetech.time.monotonic", side_effect=lambda: now[0]),
        patch("alohamini.hardware.feetech.select.select", side_effect=wait) as select,
        patch.object(serial, "read", wraps=serial.read) as read_bytes,
    ):
        result = FeetechFeedbackReader(serial, motors(1), clock_id="test").read()
    select.assert_called_once()
    assert bool(result.samples) == (arrival == "ready")
    assert read_bytes.call_count == (4 if arrival == "ready" else 2)
    assert len(serial.writes) == 1


def test_checksum_error_does_not_discard_the_complete_reply_which_follows_it():
    bad = bytearray(packet(1))
    bad[-1] ^= 1
    result = read(MemorySerial([bytes(bad) + packet(2)]))
    assert set(result.samples) == {"joint_2"}
    assert set(result.failures) == {"joint_1"}


def test_resynchronized_packet_retains_servo_alarm_instead_of_becoming_healthy():
    result = read(MemorySerial([packet(1)[:6] + packet(2, error=0x01)]))
    assert set(result.samples) == {"joint_2"}
    assert result.samples["joint_2"].packet_error == 0x01
    assert set(result.failures) == {"joint_1", "joint_2"}
    assert "Servo packet error 0x01" in result.failures["joint_2"]


def test_position_only_replies_retain_two_byte_values_under_fragmentation():
    wire = packet(2, data=(3210).to_bytes(2, "little")) + packet(
        1, data=(1234).to_bytes(2, "little")
    )
    result = read(FragmentedSerial(wire, 1), positions=True)
    assert not result.failures
    assert result.samples["joint_1"].registers == {"position_raw": 1234}
    assert result.samples["joint_2"].registers == {"position_raw": 3210}


def test_resynchronizing_continuous_noise_does_not_extend_the_transaction_deadline():
    serial = MemorySerial()
    clock = [1.0]

    def noise(size):
        clock[0] += 0.0001
        return b"\xff" * size

    reader = FeetechFeedbackReader(serial, motors(1, 2), clock_id="offline-test")
    with (
        patch("alohamini.hardware.feetech.time.monotonic", side_effect=lambda: clock[0]),
        patch.object(serial, "read", side_effect=noise),
    ):
        result = reader.read()
    assert not result.samples
    assert set(result.failures) == {"joint_1", "joint_2"}
    assert 0 < result.received_s - result.request_started_s < 0.009
    assert len(serial.writes) == 1


@pytest.mark.parametrize("use_sdk", [False, True], ids=["resynchronizing", "legacy-sdk"])
@pytest.mark.parametrize("error", [0, 0x01])
def test_last_complete_reply_matches_sdk_when_read_returns_after_deadline(use_sdk, error):
    from scservo_sdk.protocol_packet_handler import protocol_packet_handler

    serial = MemorySerial([packet(1, error=error) + packet(2)])
    clock, read_starts = [1.0], []
    read_bytes = serial.read

    def descheduled_read(size):
        read_starts.append(clock[0])
        # The header arrives promptly. While reading its remaining payload the
        # Host loses scheduling time, then receives a complete checksum-valid packet.
        clock[0] += 0.02 if len(read_starts) == 2 else 0.0001
        return read_bytes(size)

    reader = FeetechFeedbackReader(serial, motors(1, 2), clock_id="offline-test")
    receive = (
        (lambda port: protocol_packet_handler().rxPacket(port))
        if use_sdk
        else _PacketPort.read_packet
    )
    with (
        patch("alohamini.hardware.feetech.time.monotonic", side_effect=lambda: clock[0]),
        patch.object(serial, "read", side_effect=descheduled_read),
        patch.object(_PacketPort, "read_packet", receive),
    ):
        result = reader.read()
    assert len(read_starts) == 2
    assert all(start < 1.00852 for start in read_starts)
    assert result.received_s > 1.00852
    assert set(result.samples) == {"joint_1"}
    assert result.samples["joint_1"].registers["position_raw"] == 1234
    assert result.samples["joint_1"].packet_error == error
    assert set(result.failures) == ({"joint_1", "joint_2"} if error else {"joint_2"})
    assert serial.pending == packet(2)
    assert len(serial.writes) == 1


@pytest.mark.parametrize("operation", ["packet", "read", "write", "clear"])
def test_expired_transaction_starts_no_more_serial_io(operation):
    serial = MemorySerial()
    port = _PacketPort(serial, 1.0)
    with (
        patch("alohamini.hardware.feetech.time.monotonic", return_value=1.0),
        patch.object(serial, "read", wraps=serial.read) as read_bytes,
        patch.object(serial, "write", wraps=serial.write) as write_bytes,
        patch.object(serial, "reset_input_buffer", wraps=serial.reset_input_buffer) as clear,
    ):
        with pytest.raises(TimeoutError, match="deadline"):
            if operation == "packet":
                port.read_packet()
            elif operation == "read":
                port.readPort(6)
            elif operation == "write":
                port.writePort(list(packet(1)))
            else:
                port.clearPort()
    read_bytes.assert_not_called()
    write_bytes.assert_not_called()
    clear.assert_not_called()


def test_macos_register_query_keeps_its_reply_without_reconfiguring_the_port():
    from scservo_sdk.protocol_packet_handler import protocol_packet_handler
    from scservo_sdk.scservo_def import COMM_SUCCESS

    class ReconfiguringSerial(MemorySerial):
        @property
        def write_timeout(self):
            return 0.005

        @write_timeout.setter
        def write_timeout(self, _):
            self.reset_input_buffer()

    wire = packet(1, data=(777).to_bytes(2, "little"))
    serial = ReconfiguringSerial([wire])
    with patch("alohamini.hardware.feetech._PLATFORM", "darwin"):
        port = _PacketPort(serial, time.monotonic() + 0.050, write_timeout_s=0.050)
        assert protocol_packet_handler().readTx(port, 1, 3, 2) == COMM_SUCCESS
        assert port.read_packet() == (list(wire), COMM_SUCCESS)

        with patch("time.monotonic", return_value=1.0):
            port = _PacketPort(serial, 1.003, write_timeout_s=0.050)
            with pytest.raises(TimeoutError, match="configured serial write timeout"):
                port.writePort([1])
    assert len(serial.writes) == 1


@pytest.mark.parametrize("malformed", ["partial", "checksum"])
def test_invalid_last_reply_cannot_continue_receiving_after_deadline(malformed):
    wire = packet(1)
    if malformed == "partial":
        wire = wire[:-1]
    else:
        wire = wire[:-1] + bytes([wire[-1] ^ 1]) + packet(2)
    serial = MemorySerial([wire])
    clock, read_starts = [1.0], []
    read_bytes = serial.read

    def descheduled_read(size):
        read_starts.append(clock[0])
        clock[0] += 0.02 if len(read_starts) == 2 else 0.0001
        return read_bytes(size)

    reader = FeetechFeedbackReader(serial, motors(1, 2), clock_id="offline-test")
    with (
        patch("alohamini.hardware.feetech.time.monotonic", side_effect=lambda: clock[0]),
        patch.object(serial, "read", side_effect=descheduled_read),
    ):
        result = reader.read()
    assert len(read_starts) == 2
    assert all(start < 1.00852 for start in read_starts)
    assert result.received_s > 1.00852
    assert not result.samples
    assert set(result.failures) == {"joint_1", "joint_2"}
    assert not result.transient_failures
    assert len(serial.writes) == 1


def test_pure_read_timeout_is_transient_but_corrupt_or_malformed_frames_are_not():
    # 1. Pure silence (no corrupt bytes) for joint_1 -> transient_failures includes joint_1.
    pure_timeout = read(MemorySerial([packet(2)]))
    assert set(pure_timeout.samples) == {"joint_2"}
    assert set(pure_timeout.failures) == {"joint_1"}
    assert pure_timeout.transient_failures == frozenset({"joint_1"})

    # 2. Checksum mismatch before a healthy packet -> NOT transient.
    bad_crc = bytearray(packet(1))
    bad_crc[-1] ^= 1
    res_crc = read(MemorySerial([bytes(bad_crc) + packet(2)]))
    assert set(res_crc.samples) == {"joint_2"}
    assert set(res_crc.failures) == {"joint_1"}
    assert not res_crc.transient_failures
    assert "checksum mismatch" in res_crc.failures["joint_1"]

    # 3. Impossible header length before a healthy packet -> NOT transient.
    bad_hdr = bytes([255, 255, 1, 0, 0, 0])
    res_hdr = read(MemorySerial([bad_hdr + packet(2)]))
    assert set(res_hdr.samples) == {"joint_2"}
    assert not res_hdr.transient_failures
    assert "invalid status frame header/length" in res_hdr.failures["joint_1"]

    # 4. Checksum-valid frame with wrong payload length (e.g. 2-byte reply for 15-byte read).
    wrong_len = packet(1, data=b"\x01\x02")
    res_len = read(MemorySerial([wrong_len + packet(2)]))
    assert set(res_len.samples) == {"joint_2"}
    assert not res_len.transient_failures
    assert "unexpected reply frame length" in res_len.failures["joint_1"]

    # 5. Truncated packet before a healthy packet -> NOT transient.
    res_trunc = read(MemorySerial([packet(1)[:6] + packet(2)]))
    assert set(res_trunc.samples) == {"joint_2"}
    assert not res_trunc.transient_failures

    # 6. Unexpected motor ID -> NOT transient.
    res_id = read(MemorySerial([packet(99) + packet(2)]))
    assert set(res_id.samples) == {"joint_2"}
    assert not res_id.transient_failures
    assert "unexpected or duplicate motor reply ID" in res_id.failures["joint_1"]

    # 7. Duplicate motor ID reply -> NOT transient.
    res_dup = read(MemorySerial([packet(2) + packet(2)]))
    assert set(res_dup.samples) == {"joint_2"}
    assert not res_dup.transient_failures
    assert "unexpected or duplicate motor reply ID" in res_dup.failures["joint_1"]

    # 8. Stray non-header noise bytes alone -> NOT transient.
    res_stray = read(MemorySerial([bytes([0xAA, 0xBB, 0xCC]) + packet(2)]))
    assert set(res_stray.samples) == {"joint_2"}
    assert not res_stray.transient_failures
    assert "stray non-header bytes" in res_stray.failures["joint_1"]


def test_bus_device_read_feedback_only_marks_pure_timeouts_transient():
    from alohamini.hardware.feetech_device import FeetechBusDevice

    class ScriptedSerial(MemorySerial):
        def __init__(self, responses):
            super().__init__()
            self._responses = list(responses)

        def write(self, data):
            self.writes.append(bytes(data))
            self.pending = self._responses.pop(0) if self._responses else b""
            return len(data)

    def _run_case(responses):
        serial = ScriptedSerial(responses)
        specs = motors(1, 2)
        device = FeetechBusDevice(
            "/dev/test-bus",
            specs,
            position_calibrations={},
            velocity_limits={},
        )
        device._serial = serial
        device._verified = {m.name for m in specs}
        device._reader = FeetechFeedbackReader(serial, specs, clock_id="test-bus")
        from scservo_sdk.protocol_packet_handler import protocol_packet_handler

        device._handler = protocol_packet_handler()
        return device.read_feedback()

    # Case A: Pure timeout in primary + pure timeout in fallback -> transient.
    batch_pure = _run_case([packet(2), b"", b""])
    assert set(batch_pure.samples) == {"joint_2"}
    assert batch_pure.transient_failures == frozenset({"joint_1"})

    # Case B: Primary checksum error + fallback pure timeout -> NOT transient.
    bad_crc = bytearray(packet(1))
    bad_crc[-1] ^= 1
    batch_primary_crc = _run_case([bytes(bad_crc) + packet(2), b"", b""])
    assert set(batch_primary_crc.samples) == {"joint_2"}
    assert not batch_primary_crc.transient_failures
    assert "checksum mismatch" in batch_primary_crc.failures["joint_1"]

    # Case C: Primary wrong reply length + fallback pure timeout -> NOT transient.
    batch_primary_len = _run_case([packet(1, data=b"\x01\x02") + packet(2), b"", b""])
    assert set(batch_primary_len.samples) == {"joint_2"}
    assert not batch_primary_len.transient_failures
    assert "unexpected reply frame length" in batch_primary_len.failures["joint_1"]

    # Case D: Primary pure timeout + fallback checksum error -> NOT transient.
    bad_reg = bytearray(packet(1, data=b"\x05\x00"))
    bad_reg[-1] ^= 1
    batch_fallback_crc = _run_case([packet(2), bytes(bad_reg)])
    assert set(batch_fallback_crc.samples) == {"joint_2"}
    assert not batch_fallback_crc.transient_failures
    assert "checksum mismatch" in batch_fallback_crc.failures["joint_1"]

    # Case E: Primary pure timeout + fallback wrong-length frame (e.g. write ACK) -> NOT transient.
    batch_fallback_len = _run_case([packet(2), packet(1, data=b"")])
    assert set(batch_fallback_len.samples) == {"joint_2"}
    assert not batch_fallback_len.transient_failures
    assert "unexpected reply frame length" in batch_fallback_len.failures["joint_1"]


def test_partial_frame_direct_serial_timeout_and_write_timeout_are_not_transient():
    from scservo_sdk.protocol_packet_handler import protocol_packet_handler

    from alohamini.hardware.feetech_device import FeetechBusDevice

    # 1) Direct TimeoutError raised by serial.read() AFTER yielding partial bytes -> NOT transient.
    class PartialThenTimeoutSerial(MemorySerial):
        def __init__(self):
            super().__init__()
            self._calls = 0

        def read(self, size=1):
            self._calls += 1
            if self._calls == 1:
                return packet(1)[:5]
            raise TimeoutError("simulated read stall after partial frame")

    batch_partial = read(PartialThenTimeoutSerial())
    assert "joint_1" in batch_partial.failures
    assert not batch_partial.transient_failures
    assert "truncated/incomplete frame" in batch_partial.failures["joint_1"]

    # 2) Fallback register read where serial.write() raises plain TimeoutError -> NOT transient!
    class WriteTimeoutFallbackSerial(MemorySerial):
        def __init__(self):
            super().__init__()
            self._writes = 0

        def write(self, data):
            self._writes += 1
            if self._writes == 1:
                self.pending = packet(2)
                return len(data)
            raise TimeoutError("simulated transmit write timeout")

    specs = motors(1, 2)
    device = FeetechBusDevice(
        "/dev/test-bus",
        specs,
        position_calibrations={},
        velocity_limits={},
    )
    serial_wt = WriteTimeoutFallbackSerial()
    device._serial = serial_wt
    device._handler = protocol_packet_handler()
    device._reader = FeetechFeedbackReader(serial_wt, specs, clock_id="session-1")
    device._verified = {"joint_1", "joint_2"}
    device._ready = True
    batch_wt = device.read_feedback()
    assert set(batch_wt.samples) == {"joint_2"}
    assert "joint_1" in batch_wt.failures
    assert not batch_wt.transient_failures
    assert "Serial write timed out" in batch_wt.failures["joint_1"]

    # 3) Fallback register read where serial.read() yields partial bytes then raises TimeoutError!
    class PartialFallbackReadSerial(MemorySerial):
        def __init__(self):
            super().__init__()
            self._writes = 0
            self._fb_reads = 0

        def write(self, data):
            self._writes += 1
            if self._writes == 1:
                self.pending = packet(2)
            return len(data)

        def read(self, size=1):
            if self._writes >= 2:
                self._fb_reads += 1
                if self._fb_reads == 1:
                    return packet(1, data=b"\x01\x02")[:3]
                raise TimeoutError("simulated fallback read stall after partial frame")
            return super().read(size)

    device2 = FeetechBusDevice(
        "/dev/test-bus",
        specs,
        position_calibrations={},
        velocity_limits={},
    )
    serial_pf = PartialFallbackReadSerial()
    device2._serial = serial_pf
    device2._handler = protocol_packet_handler()
    device2._reader = FeetechFeedbackReader(serial_pf, specs, clock_id="session-2")
    device2._verified = {"joint_1", "joint_2"}
    device2._ready = True
    batch_pf = device2.read_feedback()
    assert set(batch_pf.samples) == {"joint_2"}
    assert "joint_1" in batch_pf.failures
    assert not batch_pf.transient_failures
    assert "truncated/incomplete frame" in batch_pf.failures["joint_1"]

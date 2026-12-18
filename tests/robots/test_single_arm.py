"""STS packets on simulated shared and independent USB adapters."""

import json
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from alohamini.calibration.single_arm import load_arm_calibration
from alohamini.cli import main
from alohamini.hardware.arm_binding import ArmBinding, arm_actuators, inspect_arm
from alohamini.hardware.feetech_device import FeetechBusDevice
from alohamini.runtime.single_arm import run_single_arm
from alohamini.runtime.startup import open_host
from examples.debug import arm as diagnostics
from tests.robots.test_calibration_procedure import CalibrationSerial

pytest.importorskip("scservo_sdk")
PORT = "/dev/test-arm"


def bind_arm(*selection):
    """Seed a verified binding without fabricating a measurement."""
    with inspect_arm(*selection) as (arm, _):
        arm.save({}, {})
        return arm


def bind_b2():
    return bind_arm("a", PORT, "alohamini3", "b2")


def bind_b2d():
    return bind_arm("b", PORT, "alohamini3", "b2d", range(8, 15))


@pytest.fixture
def station(tmp_path, monkeypatch):
    board = SimpleNamespace(device=PORT, serial_number="ABC123", vid=0x1A86, pid=0x55D3)
    bus = CalibrationSerial()
    template = bus.registers[1]
    bus.registers = {}
    # Raw B2D readings. A shared model register cannot qualify an unverified drive.
    for i, model in enumerate([2825, 2569, 2569, *([2825] * 5), 6666, 2569, *([2825] * 4)], 1):
        bus.registers[i] = template.copy()
        for address, width, value in (
            (3, 2, model),
            (5, 1, i),
            (9, 2, 0),
            (11, 2, 4095),
            (31, 2, 123),
            (40, 1, 0),
            (55, 1, 1),
            (56, 2, 4030),
        ):
            bus.set(i, address, width, value)
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    monkeypatch.setattr("serial.tools.list_ports.comports", lambda **kw: [board])
    monkeypatch.setattr("serial.Serial", lambda **kw: bus)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda msg: "")
    return board, bus


def measure(bus, name, apply=False, *, setup=(), ids=None):
    ids = ids or ArmBinding.load(name).ids
    samples = iter([250, 0, -250, 0])

    def finish():
        change = next(samples, None)
        if change is None:
            return True
        for address in ids:
            tick = 4030 + change
            if address == ids[-1] and change == 0:
                tick += 250
            bus.set(address, 56, 2, tick % 4096)
        return False

    with patch("examples.debug.arm._finish", finish):
        return diagnostics.main(["measure", name, *setup, *(["--apply"] if apply else [])])


def test_scan_serial_and_unqualified_numbers_are_read_only(station, capsys):
    _, bus = station
    assert diagnostics.main(["scan"]) == 0
    assert not bus.requests
    assert diagnostics.main(["scan", "--port", PORT, "--ids", "1", "9"]) == 0
    output = capsys.readouterr().out
    assert "ABC123" in output and "ID 1: sts3250" in output and "unknown (6666)" in output
    assert "position=4030" in output
    bind_b2d()
    assert diagnostics.main(["measure", "b", "--apply"]) == 1
    assert main(["arm", "jog", "b"]) == 1
    assert all(p[4] == 2 for p in bus.requests)


def test_independent_serials_can_reuse_the_same_ids(station, monkeypatch):
    board, bus = station
    second = SimpleNamespace(
        device="/dev/test-b", serial_number="DEF456", vid=board.vid, pid=board.pid
    )
    monkeypatch.setattr("serial.tools.list_ports.comports", lambda **kw: [board, second])
    bind_b2()
    bus.set(2, 3, 2, 6666)
    bus.set(2, 1, 1, 20)
    bind_arm("b", second.device, "alohamini3", "b2d")
    a, b = ArmBinding.load("a"), ArmBinding.load("b")
    assert a.ids == b.ids and a.model_numbers != b.model_numbers
    board.device, second.device = second.device, board.device
    assert a.port == "/dev/test-b" and b.port == PORT
    assert diagnostics.main(["measure", "a"]) == 1
    assert measure(bus, "b") == 0
    assert all(p[4] == 2 for p in bus.requests)


def test_missing_and_damaged_replies_cannot_bind(station, capsys, monkeypatch):
    _, bus = station
    # All bytes on the simulated wire are already queued at write time.
    monkeypatch.setattr(
        "alohamini.hardware.feetech._PacketPort._wait_for_input", lambda self: False
    )
    bus.drop.add((1, 2, 0))
    assert diagnostics.main(["scan", "--port", PORT, "--ids", "1", "2"]) == 1
    assert "No reply at IDs 1" in capsys.readouterr().out
    bus.drop.clear()
    reply = bus.reply

    def damage_position(motor_id, instruction, address, data=b""):
        reply(motor_id, instruction, address, data)
        if motor_id == 7 and address == 56:
            bus.pending = bus.pending[:-1] + bytes([bus.pending[-1] ^ 1])

    bus.reply = damage_position
    assert diagnostics.main(["scan", "--port", PORT]) == 1
    assert "duplicate IDs" in capsys.readouterr().out
    assert diagnostics.main(["measure", "a", "--robot_model", "alohamini3", "--variant", "b2"]) == 1
    assert "corrupt" in capsys.readouterr().err
    with pytest.raises(FileNotFoundError):
        ArmBinding.load("a")
    assert all(p[4] == 2 for p in bus.requests)


def test_shared_controller_measurements_wrap_and_compare(station, capsys):
    board, bus = station
    bind_b2()
    bind_b2d()
    board.device = "/dev/test-new"
    assert ArmBinding.load("a").port == board.device
    assert measure(bus, "a") == measure(bus, "b") == 0
    assert diagnostics.main(["compare", "a", "b"]) == 0
    output = capsys.readouterr().out
    assert "-19.95" in output and "41.92" in output
    assert all(p[4] == 2 for p in bus.requests)
    assert not (ArmBinding.load("a").directory / "motors.json").exists()
    board.serial_number = "replacement"
    assert diagnostics.main(["measure", "a"]) == 1


def test_virtual_middle_matches_the_installed_half_turn_procedure(station):
    _, bus = station
    bind_b2()
    arm = ArmBinding.load("a")
    assert measure(bus, "a") == 0
    report = json.loads((arm.directory / "measurement.json").read_text())
    assert all(p[4] == 2 for p in bus.requests)
    for name, address in arm.addresses.items():
        bus.set(address, 56, 2, report["middle_ticks"][name])
    device = FeetechBusDevice(arm.port, arm.motors, position_calibrations={}, velocity_limits={})
    with closing(device):
        device.connect("comparison")
        with device.calibration_session():
            offsets = device.set_half_turn_homings(list(arm.addresses))
    assert offsets == {n: row["homing_offset"] for n, row in report["candidate"].items()}


def test_reject_duplicate_ids_wrong_model_torque_and_empty_sweep(station):
    _, bus = station
    bind_b2()
    with pytest.raises(ValueError, match="already bound"):
        bind_arm("other", PORT, "alohamini3", "b2")
    with pytest.raises(ValueError, match="Duplicate"):
        bind_arm("b", PORT, "alohamini3", "b2d", [8, 9, 10, 11, 12, 13, 8])
    bus.set(2, 3, 2, 2825)
    assert diagnostics.main(["measure", "a"]) == 1
    bus.set(2, 3, 2, 2569)
    bus.set(2, 40, 1, 1)
    assert diagnostics.main(["measure", "a", "--apply"]) == 1
    bus.set(2, 40, 1, 0)
    with patch("examples.debug.arm._finish", return_value=True):
        assert diagnostics.main(["measure", "a", "--apply"]) == 1
    assert all(p[4] == 2 for p in bus.requests)


@pytest.mark.parametrize(
    "model,numbers",
    [
        ("alohamini1", [777] * 6),
        ("alohamini2", [2569] * 3 + [777] * 4),
        ("alohamini3", [2825, 2569, 2569] + [2825] * 4),
    ],
    ids=["v1", "v2", "v3"],
)
def test_install_jog_and_release_only_selected_arm(station, model, numbers):
    _, bus = station
    for address, number in enumerate(numbers, 1):
        bus.set(address, 3, 2, number)
    bind_arm("a", PORT, model, "b2" if model == "alohamini3" else None)
    untouched = {i: bytes(bus.registers[i]) for i in range(len(numbers) + 1, 15)}
    assert measure(bus, "a", apply=True) == 0
    arm = ArmBinding.load("a")
    values = load_arm_calibration(arm)
    assert values["gripper"].drive_mode == 1
    assert values["shoulder_pan"].homing_offset == -1990  # wrapped offset
    assert all(bus.get(i, 40, 1) == 0 for i in arm.ids)
    assert all(p[4] != 3 or p[5] not in (40, 42, 46) for p in bus.requests)
    commands = iter([{"shoulder_pan": 0.01}, None])
    run_single_arm(arm, lambda positions: next(commands))
    assert any(p[4:6] == bytes([0x83, 42]) and p[7] == 1 for p in bus.requests)
    assert all(bus.get(i, 40, 1) == 0 for i in arm.ids)
    assert not bus.is_open
    assert {i: bytes(bus.registers[i]) for i in untouched} == untouched
    assert all(p[2] in arm.ids or p[2] == 254 for p in bus.requests)
    for packet in bus.requests:
        if packet[2] == 254:
            assert packet[4] in (0x82, 0x83)
            stride = 1 if packet[4] == 0x82 else 1 + packet[6]
            assert set(packet[7:-1:stride]) <= set(arm.ids)


def test_jog_moves_inwards_from_closed_home_and_releases(station, monkeypatch):
    _, bus = station
    bind_b2()
    assert measure(bus, "a", apply=True) == 0
    monkeypatch.setattr("builtins.input", lambda msg: "ENABLE")
    monkeypatch.setattr("sys.stdin.fileno", lambda: 100)
    monkeypatch.setattr("termios.tcgetattr", lambda fd: [])
    monkeypatch.setattr("termios.tcsetattr", lambda *args: None)
    monkeypatch.setattr("tty.setcbreak", lambda fd: None)
    monkeypatch.setattr("select.select", lambda *args: ([100], [], []))
    keys = iter([b"7", b"-", b"+", b"q"])
    monkeypatch.setattr("os.read", lambda fd, count: next(keys))
    assert main(["arm", "jog", "a"]) == 0
    goals = [
        int.from_bytes(p[8:10], "little")
        for p in bus.requests
        if p[4:6] == bytes([0x83, 42]) and p[7] == 7
    ]
    assert goals == [bus.get(7, 56, 2) - 11]
    assert all(bus.get(i, 40, 1) == 0 for i in range(1, 8))


def test_feedback_fault_before_and_after_enable(station):
    _, bus = station
    bind_b2()
    assert measure(bus, "a", apply=True) == 0
    arm = ArmBinding.load("a")
    bus.requests.clear()
    bus.errors[(3, 0x82, 56)] = 0x04
    with pytest.raises(RuntimeError, match="elbow_flex"):
        run_single_arm(arm, lambda positions: None)
    assert not any(p[4:7] == bytes([3, 40, 1]) for p in bus.requests)
    bus.errors.clear()

    def fault(positions):
        assert all(bus.get(i, 40, 1) == 1 for i in arm.ids)
        bus.errors[(3, 0x82, 56)] = 0x04

    with pytest.raises(RuntimeError, match="elbow_flex"):
        run_single_arm(arm, fault)
    assert all(bus.get(i, 40, 1) == 0 for i in arm.ids)
    assert not bus.is_open


def test_install_failure_restores_previous_offsets(station):
    _, bus = station
    bind_b2()
    bus.ignore_writes.add((3, 31))
    assert measure(bus, "a", apply=True) == 1
    for i in range(1, 8):
        assert (bus.get(i, 9, 2), bus.get(i, 11, 2), bus.get(i, 31, 2)) == (0, 4095, 123)
    assert not (ArmBinding.load("a").directory / "motors.json").exists()


def test_standalone_generation_layouts_and_placeholder():
    with pytest.raises(ValueError, match="variant"):
        arm_actuators("alohamini3", None, range(1, 8))
    with pytest.raises(ValueError, match="variant"):
        arm_actuators("alohamini2", "b2", range(1, 8))
    drives = [m.motor_model for m in arm_actuators("alohamini3", "b2d", range(1, 8))]
    assert drives == ["sts3250", "sts3200", "sts3120", *(["sts3250"] * 4)]
    for model, count in [("alohamini1", 6), ("alohamini2", 7), ("alohamini2pro", 7)]:
        motors = arm_actuators(model, None, range(1, count + 1))
        assert motors[-1].name == "gripper"
        assert all(m.bus == "arm" and not m.name.startswith(("base", "lift")) for m in motors)
    with pytest.raises(ValueError, match="standalone"):
        open_host("alohamini3")


@pytest.mark.parametrize(
    "model,j1,j4",
    [("alohamini2", 2569, 777), ("alohamini2pro", 2825, 2825), ("alohamini2edu", 2825, 2825)],
)
def test_auto_home_and_port_renumbering(station, model, j1, j4, monkeypatch):
    board, bus = station
    bus.set(1, 3, 2, j1)
    for i in range(4, 8):
        bus.set(i, 3, 2, j4)
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "")
    assert main(["arm", "calibrate", "bench", "--robot_model", model]) == 0
    assert len(prompts) == 1 and "Home" in prompts[0]
    arm = ArmBinding.load("bench")
    assert arm.controller.serial_number == board.serial_number
    assert arm.ids == tuple(range(1, 8))
    assert not (arm.directory / "measurement.json").exists()
    values = load_arm_calibration(arm)
    assert values["shoulder_pan"].homing_offset == -1990
    assert (values["shoulder_lift"].range_min, values["shoulder_lift"].range_max) == (1023, 3287)
    assert [bus.get(i, 56, 2) for i in arm.ids] == [2047, 1023, 3071, 3036, 2047, 2047, 2047]
    board.device = "/dev/test-new"
    bus.requests.clear()
    assert main(["arm", "calibrate", "bench"]) == 0
    assert arm.port == board.device and load_arm_calibration(arm) == values
    assert all(p[4] not in (3, 0x83) for p in bus.requests)
    board.serial_number = "replaced"
    bus.requests.clear()
    assert main(["arm", "calibrate", "bench"]) == 1
    assert not bus.requests


def test_ambiguous_boards_require_one_insert_and_keep_the_saved_serial(station, monkeypatch):
    board, bus = station
    second = SimpleNamespace(
        device="/dev/other", serial_number="Other", vid=board.vid, pid=board.pid
    )
    ports = iter([[board, second], [second]])
    monkeypatch.setattr(
        "serial.tools.list_ports.comports", lambda **kw: next(ports, [board, second])
    )
    assert main(["arm", "calibrate", "bench", "--robot_model", "alohamini2pro"]) == 0
    assert ArmBinding.load("bench").controller.serial_number == board.serial_number
    assert bus.port == board.device
    bus.requests.clear()
    assert main(["arm", "calibrate", "bench", "--port", second.device]) == 1
    assert not bus.requests


def test_cancel_home_never_writes_a_servo(station, monkeypatch):
    _, bus = station
    monkeypatch.setattr("builtins.input", lambda prompt: "cancel")
    assert main(["arm", "calibrate", "bench", "--robot_model", "alohamini2pro"]) == 1
    assert all(p[4] == 2 for p in bus.requests)
    with pytest.raises(FileNotFoundError):
        ArmBinding.load("bench")


def test_no_home_contract_never_falls_back_to_measurement_or_another_model(station, capsys):
    _, bus = station
    for model in ("alohamini1", "alohamini3"):
        assert main(["arm", "calibrate", "bench", "--robot_model", model]) == 1
        assert "no installed Home specification" in capsys.readouterr().err
    assert not bus.requests
    assert (
        measure(
            bus,
            "a",
            setup=["--robot_model", "alohamini3", "--variant", "b2"],
            ids=tuple(range(1, 8)),
        )
        == 0
    )
    assert all(p[4] == 2 for p in bus.requests)

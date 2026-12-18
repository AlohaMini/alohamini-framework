"""Developer tools for characterizing standalone arms before factory limits exist."""

import argparse
import math
import select
import sys
import time
from dataclasses import asdict

from alohamini.apps.single_arm import add_arm_selection
from alohamini.calibration.procedure import _capture
from alohamini.calibration.reference import json_bytes
from alohamini.calibration.servo import MotorCalibration
from alohamini.calibration.single_arm import _TURN, _confirm, _delta, _install
from alohamini.hardware.arm_binding import ArmBinding, inspect_arm
from alohamini.hardware.feetech_device import StsInspection
from alohamini.model.loader import _read_json

_STABLE = {"samples": 3, "max_span_deg": 0.5}
_INSET = math.ceil(2 * _TURN / 360)


def _scan(port, ids):
    from pathlib import Path

    from alohamini.hardware.feetech_device import _MODEL_NUMBERS
    from alohamini.hardware.usb_setup import usb_ports

    ports = usb_ports()
    if not ports:
        raise OSError("No USB serial controller detected")
    for path, info in ports.items():
        print(f"{path}  {info.vid:04x}:{info.pid:04x}  serial={info.serial_number or '-'}")
    if port is None:
        if ids:
            raise ValueError("Select --port before querying IDs")
        return 0
    if str(Path(port).resolve()) not in ports:
        raise ValueError(f"No USB serial controller at {port}")
    explicit = ids is not None
    ids = ids or list(range(1, 8))
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs")
    models = {number: model for model, number in _MODEL_NUMBERS.items()}
    found = 0
    missing = []
    with StsInspection(port, {str(i): i for i in ids}) as reader:
        for address in ids:
            name = str(address)
            try:
                number, version, torque, tick = reader.probe(name)
            except (ConnectionError, ValueError) as exc:
                if "Read 0: No valid reply" in str(exc):
                    missing.append(str(address))
                else:
                    print(f"ID {address}: {exc}")
                continue
            print(
                f"ID {address}: {models.get(number, 'unknown')} ({number}) "
                f"firmware={version} torque={torque} position={tick}"
            )
            found += 1
    if missing:
        print(f"No reply at IDs {', '.join(missing)}")
    if found + len(missing) < len(ids):
        print("Invalid replies. Check wiring and duplicate IDs on this bus.")
        return 1
    return int(not found or (explicit and found != len(ids)))


def _finish():
    if not select.select([sys.stdin], [], [], 0)[0]:
        return False
    line = sys.stdin.readline()
    if not line or line.strip():
        raise InterruptedError("Arm measurement cancelled")
    return True


def _sweep(reader, middle):
    """Measure in a virtual half-turn frame without touching installed offsets."""
    names = list(middle)
    low = dict.fromkeys(names, 0)
    high = low.copy()
    previous = low.copy()
    display_at = 0
    print("Move each joint slowly through its usable range. Stop at resistance or cable tension.")
    print("Finish at folded Home with the gripper closed. Hold still and press ENTER.")
    while True:
        start = time.monotonic()
        ticks = reader.read_positions(names)
        current = {name: _delta(ticks[name], middle[name]) for name in names}
        for name, value in current.items():
            if abs(value - previous[name]) > 512:
                raise ValueError(f"{name}: position jump or half-turn crossed, recenter and retry")
            low[name] = min(low[name], value)
            high[name] = max(high[name], value)
        previous = current
        if start >= display_at:
            lines = ["Joint                MIN     POS     MAX  (middle = 0 ticks)"]
            for name in names:
                lines.append(f"{name:<17}{low[name]:7}{current[name]:8}{high[name]:8}")
            prefix = f"\033[{len(lines)}A" if display_at and sys.stdout.isatty() else ""
            print(prefix + "\n".join(lines), flush=True)
            display_at = start + 0.1
        if _finish():
            break
        time.sleep(max(0, start + 0.02 - time.monotonic()))
    home = _capture(reader, names, _STABLE)
    for name in names:
        if abs(_delta(home[name], middle[name]) - previous[name]) > 6:
            raise ValueError(f"{name}: hold Home still before pressing ENTER")
    return low, high, home


def _ranges(installed, middle, low, high, home):
    values, relative = {}, {}
    for name, entry in installed.items():
        at_home = _delta(home[name], middle[name])
        lo, hi = min(low[name], at_home), max(high[name], at_home)
        if lo >= -_INSET or hi <= _INSET:
            raise ValueError(f"{name}: insufficient travel on both sides of the middle")
        # The post-offset reading already includes the previous EEPROM offset.
        raw = (middle[name] + entry.homing_offset) % _TURN
        center = 2047 if raw != 4095 else 2048
        offset = _delta(raw, center)
        if not 0 <= center + lo < center + hi <= 4095:
            raise ValueError(f"{name}: span crosses the single-turn boundary, recenter and retry")
        invert = 0
        if name == "gripper":
            if min(at_home - lo, hi - at_home) > _INSET:
                raise ValueError("Close the gripper lightly at Home")
            invert = int(at_home - lo > hi - at_home)
        values[name] = MotorCalibration(entry.id, invert, offset, center + lo, center + hi)
        relative[name] = [at_home - hi, at_home - lo] if invert else [lo - at_home, hi - at_home]
    return values, relative


def measure_arm(args):
    with inspect_arm(args.name, args.port, args.robot_model, args.variant, args.ids) as (
        binding,
        reader,
    ):
        if args.apply:
            binding.require_control()
        installed = reader.read_calibration()
        _confirm("Support the unpowered joints. Place all joints and gripper near mid-travel.")
        middle = _capture(reader, list(installed), _STABLE)
        lo, hi, home = _sweep(reader, middle)
        if reader.read_calibration() != installed:
            raise ValueError("Installed calibration changed during measurement")
    values, travel = _ranges(installed, middle, lo, hi, home)
    report = dict(
        schema_version=1,
        binding=binding.document(),
        installed={name: asdict(value) for name, value in installed.items()},
        middle_ticks=middle,
        home_ticks=home,
        travel_from_home_ticks=travel,
        candidate={name: asdict(value) for name, value in values.items()},
    )
    path = binding.directory / "measurement.json"
    binding.save({path: json_bytes(report)}, {})
    print(f"Measurement saved to {path}")
    for name, (lower, upper) in travel.items():
        print(f"{name:<16} Home travel [{lower * 360 / _TURN:.2f}, {upper * 360 / _TURN:.2f}] deg")
    if not args.apply:
        print("Measurement only. No register changed.")
        return
    _confirm(f"Write measured offsets and limits to {binding.name} IDs {binding.ids}? Keep Home.")
    _install(binding, installed, home, values, policy=_STABLE, signature=None)


def common_travel(bindings):
    """Intersect manually measured encoder travel, never install these as model limits."""
    if len({b.name for b in bindings}) < 2 or len({b.robot_model for b in bindings}) != 1:
        raise ValueError("Compare at least two different arms of one generation")
    spans = []
    for binding in bindings:
        report = _read_json(binding.directory / "measurement.json")
        if report.get("binding") != binding.document():
            raise ValueError("Measurement belongs to a different arm")
        rows = report.get("travel_from_home_ticks")
        if not isinstance(rows, dict) or rows.keys() != binding.addresses.keys():
            raise ValueError("Incomplete joint measurements")
        for pair in rows.values():
            if not (
                isinstance(pair, list)
                and len(pair) == 2
                and all(type(t) is int for t in pair)
                and pair[0] <= 0 <= pair[1]
                and 0 < pair[1] - pair[0] < _TURN
            ):
                raise ValueError("Invalid Home measurements")
        spans.append(rows)
    common = {}
    for name in spans[0]:
        lo = max(row[name][0] for row in spans) + _INSET
        hi = min(row[name][1] for row in spans) - _INSET
        if lo >= hi:
            raise ValueError(f"{name}: no common interval, check Home and encoder direction")
        common[name] = (lo * 360 / _TURN, hi * 360 / _TURN)
    return common


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="operation", required=True)
    scan = actions.add_parser("scan", help="List boards or check servo replies on one port")
    scan.add_argument("--port")
    scan.add_argument("--ids", nargs="+", type=int)
    measure = actions.add_parser("measure", help="Measure middle, travel and Home by hand")
    add_arm_selection(measure)
    measure.add_argument(
        "--apply", action="store_true", help="Install measured limits on confirmation"
    )
    compare = actions.add_parser("compare", help="Compare Home-relative travel")
    compare.add_argument("names", nargs="+")
    args = parser.parse_args(argv)
    try:
        if args.operation == "scan":
            return _scan(args.port, args.ids)
        if args.operation == "measure":
            measure_arm(args)
        else:
            ranges = common_travel([ArmBinding.load(name) for name in args.names])
            print("Candidate encoder travel from Home (deg), 2-degree inset. No limits installed.")
            for name, (lo, hi) in ranges.items():
                print(f"{name:<16} {lo:8.2f} {hi:8.2f}")
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        print(f"Arm diagnostics failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

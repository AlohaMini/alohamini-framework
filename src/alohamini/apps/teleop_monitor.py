"""Low-rate operator feedback without additional robot reads or commands."""

import math
import time


def tracking_rows(payload):
    """Compare Host targets with its sampled positions in their original command units."""
    safety = payload.get("_safety", {})
    targets = safety.get("requested_targets", {})
    currents = safety.get("currents_ma", {})
    motors = payload.get("_robot_metadata", {}).get("motors", {})
    rows = []
    for key, command in sorted(safety.get("accepted_targets", {}).items()):
        if not key.endswith(".pos") or key not in payload:
            continue
        measured = float(payload[key])
        target = float(targets.get(key, command))
        command = float(command)
        if not all(math.isfinite(value) for value in (measured, target, command)):
            continue
        motor = key.removesuffix(".pos")
        current = currents.get(motor)
        current_text = "n/a" if current is None else f"{float(current):+.1f}mA"
        unit = motors.get(motor, {}).get("normalization", "command_units")
        grip_text = ""
        grip = safety.get("gripper_control", {}).get(motor)
        if isinstance(grip, dict):
            phase = grip.get("phase")
            if phase not in ("moving", "holding", "stopped"):
                phase = "unknown"
            output = grip.get("output_limit_fraction")
            output_text = (
                f"{output:.1%}"
                if isinstance(output, (float, int))
                and not isinstance(output, bool)
                and math.isfinite(output)
                and 0 <= output <= 1
                else "n/a"
            )
            grip_text = f" grip_phase={phase} output_limit={output_text}"
        rows.append(
            (
                motor,
                unit,
                abs(command - measured),
                (
                    f"[TELEOP TRACKING][{motor}] target={target:.2f} command={command:.2f} "
                    f"measured={measured:.2f} gap={command - measured:+.2f} "
                    f"unit={unit} current={current_text}{grip_text}"
                ),
            )
        )
    return rows


def peak_current_text(payload) -> str:
    """Format the highest-magnitude motor current across all reported motors."""
    currents = payload.get("_safety", {}).get("currents_ma", {})
    if not isinstance(currents, dict):
        return "n/a"
    best_motor = None
    best_value = None
    best_abs = -1.0
    for motor in sorted(currents):
        raw = currents[motor]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        value = float(raw)
        if not math.isfinite(value):
            continue
        magnitude = abs(value)
        if magnitude > best_abs:
            best_abs = magnitude
            best_motor = motor
            best_value = value
    if best_motor is None or best_value is None:
        return "n/a"
    return f"{best_motor}:{best_value:+.0f}mA"


class TeleopMonitor:
    """Print rates, peak current, and largest gaps per arm/unit at most once per second."""

    def __init__(self):
        self._started_at = time.perf_counter()
        self._cycles = 0
        self._sent = 0

    def update(
        self,
        payload,
        *,
        sent: bool,
        fresh: bool,
        permitted: bool,
        suppress_output: bool = False,
        currents_fresh: bool | None = None,
    ):
        self._cycles += 1
        self._sent += int(sent)
        now = time.perf_counter()
        elapsed = now - self._started_at
        if elapsed < 1.0 or suppress_output:
            return
        safety = payload.get("_safety", {})
        state = (
            "active"
            if fresh and permitted
            else "waiting_feedback"
            if not fresh
            else "control_unavailable"
        )
        if fresh and permitted and not self._sent:
            state = "waiting_send"
        holds = len(safety.get("joint_holds", {})) if fresh else "n/a"
        grip_holds = ""
        if "gripper_holds" in safety:
            count = len(safety["gripper_holds"]) if fresh else "n/a"
            grip_holds = f" gripper_holds={count}"
        show_currents = fresh if currents_fresh is None else currents_fresh
        peak = peak_current_text(payload) if show_currents else "n/a"
        print(
            f"[TELEOP] loop_hz={self._cycles / elapsed:.1f} sent_hz={self._sent / elapsed:.1f} "
            f"state={state} joint_holds={holds}{grip_holds} peak_current={peak}",
            flush=True,
        )
        if fresh:
            rows = tracking_rows(payload)
            for prefix in ("arm_left_", "arm_right_"):
                arm_rows = [row for row in rows if row[0].startswith(prefix)]
                # Grippers and arm joints may use different normalization ranges.
                for unit in sorted({row[1] for row in arm_rows}):
                    group = [row for row in arm_rows if row[1] == unit]
                    print(max(group, key=lambda row: row[2])[3], flush=True)
        self._started_at = now
        self._cycles = 0
        self._sent = 0

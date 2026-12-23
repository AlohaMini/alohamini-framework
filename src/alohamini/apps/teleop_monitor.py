"""Low-rate operator feedback without additional robot reads or commands."""

from __future__ import annotations

import math
import time
from typing import Any

from alohamini.apps._terminal_panel import (
    ANSI_BOLD,
    ANSI_CYAN,
    ANSI_DIM,
    ANSI_GREEN,
    ANSI_RED,
    ANSI_YELLOW,
    LivePanel,
    style_text,
)

_TELEOP_KEYS_HINT = "WASD/ZX base | U/J lift | H height | T/G speed | Esc quit"

_SHORT_JOINT_NAMES = {
    "shoulder_pan": "pan",
    "shoulder_lift": "lift",
    "elbow_flex": "elbow",
    "wrist_flex": "w_flex",
    "wrist_yaw": "w_yaw",
    "wrist_roll": "w_roll",
    "gripper": "grip",
}

_SHORT_SPECIAL_MOTORS = {
    "base_left_wheel": "base.L",
    "base_back_wheel": "base.B",
    "base_right_wheel": "base.R",
    "lift_axis": "lift",
}

_TELEOP_BADGES = {
    "active": ("[ACTIVE]", ANSI_GREEN),
    "waiting_feedback": ("[WAIT FEEDBACK]", ANSI_YELLOW),
    "waiting_send": ("[WAIT SEND]", ANSI_YELLOW),
    "control_unavailable": ("[NO CONTROL]", ANSI_RED),
}


def short_joint_name(motor: str) -> str:
    """Return a compact joint token for an arm motor name."""
    for prefix in ("arm_left_", "arm_right_"):
        if motor.startswith(prefix):
            suffix = motor.removeprefix(prefix)
            return _SHORT_JOINT_NAMES.get(suffix, suffix)
    return _SHORT_SPECIAL_MOTORS.get(motor, motor)


def short_motor_label(motor: str) -> str:
    """Return a concise, human-scannable motor label for interactive status panels."""
    if motor.startswith("arm_left_"):
        return f"L.{short_joint_name(motor)}"
    if motor.startswith("arm_right_"):
        return f"R.{short_joint_name(motor)}"
    return _SHORT_SPECIAL_MOTORS.get(motor, motor)


def hold_status_text(payload: dict[str, Any] | None, *, fresh: bool) -> str:
    """Format arm stall and gripper clamp holds in plain operator-facing words."""
    if not fresh or payload is None:
        return "n/a"
    safety = payload.get("_safety", {})
    arms = len(safety.get("joint_holds", {}))
    grippers = len(safety.get("gripper_holds", {}))
    if arms == 0 and grippers == 0:
        return "none"
    if arms == 0:
        return f"{grippers} grip"
    if grippers == 0:
        return f"{arms} arm"
    return f"{arms}a/{grippers}g"


def _tracking_entries(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract finite accepted-vs-measured motor entries in command units."""
    safety = payload.get("_safety", {})
    targets = safety.get("requested_targets", {})
    currents = safety.get("currents_ma", {})
    motors = payload.get("_robot_metadata", {}).get("motors", {})
    gripper_control = safety.get("gripper_control", {})
    entries: list[dict[str, Any]] = []
    for key, command in sorted(safety.get("accepted_targets", {}).items()):
        if not key.endswith(".pos") or key not in payload:
            continue
        measured = float(payload[key])
        target = float(targets.get(key, command))
        command = float(command)
        if not all(math.isfinite(value) for value in (measured, target, command)):
            continue
        motor = key.removesuffix(".pos")
        raw_current = currents.get(motor)
        current = (
            float(raw_current)
            if isinstance(raw_current, (int, float))
            and not isinstance(raw_current, bool)
            and math.isfinite(float(raw_current))
            else None
        )
        unit = motors.get(motor, {}).get("normalization", "command_units")
        grip = gripper_control.get(motor)
        grip_phase = None
        grip_output = None
        if isinstance(grip, dict):
            phase = grip.get("phase")
            grip_phase = phase if phase in ("moving", "holding", "stopped") else "unknown"
            output = grip.get("output_limit_fraction")
            if (
                isinstance(output, (float, int))
                and not isinstance(output, bool)
                and math.isfinite(output)
                and 0 <= output <= 1
            ):
                grip_output = float(output)
        entries.append(
            {
                "motor": motor,
                "unit": unit,
                "target": target,
                "command": command,
                "measured": measured,
                "gap": command - measured,
                "abs_gap": abs(command - measured),
                "current": current,
                "grip_phase": grip_phase,
                "grip_output": grip_output,
            }
        )
    return entries


def tracking_rows(payload):
    """Compare Host targets with its sampled positions in their original command units."""
    rows = []
    for entry in _tracking_entries(payload):
        current = entry["current"]
        current_text = "n/a" if current is None else f"{current:+.1f}mA"
        grip_text = ""
        if entry["grip_phase"] is not None:
            output = entry["grip_output"]
            output_text = f"{output:.1%}" if output is not None else "n/a"
            grip_text = f" grip_phase={entry['grip_phase']} output_limit={output_text}"
        rows.append(
            (
                entry["motor"],
                entry["unit"],
                entry["abs_gap"],
                (
                    f"[TELEOP TRACKING][{entry['motor']}] target={entry['target']:.2f} "
                    f"command={entry['command']:.2f} measured={entry['measured']:.2f} "
                    f"gap={entry['gap']:+.2f} unit={entry['unit']} "
                    f"current={current_text}{grip_text}"
                ),
            )
        )
    return rows


def peak_current_text(payload, *, compact: bool = False) -> str:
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
    if compact:
        return f"{short_motor_label(best_motor)} {best_value:+.0f}mA"
    return f"{best_motor}:{best_value:+.0f}mA"


def lift_height_text(payload, *, spaced: bool = False) -> str:
    """Format live Host lift height in mm when valid."""
    safety = payload.get("_safety", {})
    raw = payload.get("lift_axis.height_mm")
    if (
        safety.get("lift_reference_valid") is not True
        or isinstance(raw, bool)
        or not isinstance(raw, (int, float))
    ):
        return f"{'n/a':>8}" if spaced else "n/a"
    value = float(raw)
    if not math.isfinite(value):
        return f"{'n/a':>8}" if spaced else "n/a"
    return f"{value:5.1f} mm" if spaced else f"{value:.1f}mm"


def format_teleop_panel(
    *,
    loop_hz: float,
    sent_hz: float,
    state: str,
    payload: dict[str, Any],
    fresh: bool,
    currents_fresh: bool,
    target_hz: float | None = None,
    color: bool = False,
) -> list[str]:
    """Build a constant-height 4-line status panel for interactive TTY teleoperation."""
    badge_text, badge_color = _TELEOP_BADGES.get(state, (f"[{state.upper()}]", ANSI_YELLOW))
    title = style_text("AlohaMini Teleop", ANSI_BOLD, enabled=color)
    badge = style_text(badge_text, badge_color, enabled=color)
    sep = style_text("  |  ", ANSI_DIM, enabled=color)

    if target_hz is not None and math.isfinite(target_hz) and target_hz > 0:
        loop_text = f"loop {loop_hz:5.1f}/{target_hz:g} Hz"
    else:
        loop_text = f"loop {loop_hz:5.1f} Hz"
    rate_label = style_text(f"{'Rate':<6}", ANSI_CYAN, enabled=color)
    rate_line = f"  {rate_label} {loop_text:<16}{sep}sent {sent_hz:5.1f} Hz"

    lift = lift_height_text(payload, spaced=True) if fresh else f"{'n/a':>8}"
    hold_text = hold_status_text(payload, fresh=fresh)
    peak = peak_current_text(payload, compact=True) if currents_fresh else "n/a"
    body_label = style_text(f"{'Body':<6}", ANSI_CYAN, enabled=color)
    body_line = f"  {body_label} {f'lift {lift}':<16}{sep}hold {hold_text:<7}{sep}peak {peak}"

    keys_line = style_text(f"  {'Keys':<6} {_TELEOP_KEYS_HINT}", ANSI_DIM, enabled=color)
    return [f"{title}  {badge}", rate_line, body_line, keys_line]


class TeleopMonitor:
    """Render rates, lift, holds, and peak current in place at most once per second."""

    def __init__(self, *, interactive: bool | None = None, target_hz: float | None = None):
        self._panel = LivePanel(interactive=interactive)
        self._target_hz = target_hz
        self._started_at = time.perf_counter()
        self._cycles = 0
        self._sent = 0

    def is_interactive(self) -> bool:
        return self._panel.is_interactive()

    def suspend(self) -> None:
        """Detach cursor tracking before external logs or prompts print."""
        self._panel.suspend()

    def finish(self) -> None:
        """Leave the final panel visible when teleoperation ends."""
        self._panel.finish()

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
        if suppress_output:
            self._panel.suspend()
            return
        now = time.perf_counter()
        elapsed = now - self._started_at
        if elapsed < 1.0:
            return
        loop_hz = self._cycles / elapsed
        sent_hz = self._sent / elapsed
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
        show_currents = fresh if currents_fresh is None else currents_fresh

        if self._panel.is_interactive():
            lines = format_teleop_panel(
                loop_hz=loop_hz,
                sent_hz=sent_hz,
                state=state,
                payload=payload,
                fresh=fresh,
                currents_fresh=show_currents,
                target_hz=self._target_hz,
                color=self._panel.supports_color(),
            )
        else:
            holds = len(safety.get("joint_holds", {})) if fresh else "n/a"
            grip_holds = ""
            if "gripper_holds" in safety:
                count = len(safety["gripper_holds"]) if fresh else "n/a"
                grip_holds = f" gripper_holds={count}"
            peak = peak_current_text(payload) if show_currents else "n/a"
            lift = lift_height_text(payload) if fresh else "n/a"
            lines = [
                f"[TELEOP] loop_hz={loop_hz:.1f} sent_hz={sent_hz:.1f} "
                f"state={state} joint_holds={holds}{grip_holds} lift={lift} peak_current={peak}"
            ]
            if fresh:
                rows = tracking_rows(payload)
                for prefix in ("arm_left_", "arm_right_"):
                    arm_rows = [row for row in rows if row[0].startswith(prefix)]
                    # Grippers and arm joints may use different normalization ranges.
                    for unit in sorted({row[1] for row in arm_rows}):
                        group = [row for row in arm_rows if row[1] == unit]
                        lines.append(max(group, key=lambda row: row[2])[3])
        self._panel.render(lines)
        self._started_at = now
        self._cycles = 0
        self._sent = 0

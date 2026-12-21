"""AlohaMini task card for the Fast-RUA dual-arm prompt.

Adapted from Fast-RUA ff50c03, benches/robotwin/session.py and prompts/robotwin/
(Copyright 2026 RobotEra Team, Apache-2.0). Only the instruction, robot and
camera observations may enter the card. Object poses belong to the evaluator.
"""

from math import degrees
from pathlib import Path

import numpy as np

# RuaHarness's card.system_prompt joins this to its own prompt root.
PROMPT_DIR = str(Path(__file__).resolve().with_name("prompts"))


def _camera_lines(views, sam3_url):
    lines = [f"Pictures 1-{len(views)} below, at the start, in this order:"]
    calibrated, depth = [], []
    for name, view in views.items():
        h, w = view.rgb.shape[:2]
        geometry = "uncalibrated"
        kind = "RGB-D" if view.depth is not None else "RGB only"
        if view.K is not None and view.world_from_camera is not None:
            view.require_calibration()
            calibrated.append(name)
            geometry = "calibrated"
            if view.depth is not None:
                depth.append(name)
        lines.append(f"- {name} ({w} x {h} pixels, {kind}, {geometry})")

    if not sam3_url:
        lines.append(
            "SAM3 is off. robot.find and robot.measure are unavailable. "
            "Use robot.look and robot.image."
        )
    elif depth:
        lines.append(
            "SAM3 is on. Use robot.find in any picture and robot.measure "
            "with calibrated RGB-D views."
        )
    else:
        lines.append("SAM3 is on. Use robot.find for 2-D outlines. robot.measure is unavailable.")

    if calibrated:
        lines.append(
            "Use robot.camera, robot.to_pixel and robot.to_world only on calibrated views."
        )
        if depth:
            lines.append(
                f"robot.to_world(cam, xy) can read measured depth from {', '.join(depth)}."
            )
        else:
            lines.append("No calibrated depth is available.")
        if len(calibrated) > len(depth):
            method = "a known height z="
            if len(calibrated) > 1:
                method += " or pair= with a second calibrated view"
            lines.append(f"RGB-only projection requires {method}.")
    else:
        lines.append(
            "No calibrated views. robot.camera, robot.to_world and robot.to_pixel are unavailable."
        )
    return lines, depth


def _joint_limits(backend, side, host):
    # The Host enforces command insets. EmbodiChain checks its loaded URDF ranges.
    source = (
        getattr(backend, "spec", None)
        if host
        else getattr(getattr(backend, "world", None), "space", None)
    )
    if source is None:
        return []
    limits = []
    prefix = side + "_"
    for name, joint in source.joints.items():
        if name.startswith(prefix) and name != prefix + "gripper":
            low, high = joint.command_limits if host else joint.position_limits
            label = name.removeprefix(prefix).removesuffix("_joint")
            limits.append(f"{label} [{degrees(low):.2f}, {degrees(high):.2f}]")
    return limits


def _xyz(values):
    return "(" + ", ".join(f"{v:.4f}" for v in values) + ")"


def _workspace(bounds):
    from .motion import WORLD_FROM_PLATFORM

    # Platform X forward, Y left. Transform both opposite corners and re-order
    # each interval because the world X axis reverses platform Y.
    corners = np.asarray(bounds) @ WORLD_FROM_PLATFORM[:3, :3].T + WORLD_FROM_PLATFORM[:3, 3]
    return f"World TCP limits (m): {_xyz(corners.min(axis=0))} to {_xyz(corners.max(axis=0))}."


def build_card(tools, motion, *, host, sam3_url) -> tuple[str, dict]:
    """Return the initial user message and the facts used by the episode record."""
    backend = tools.backend
    contract = backend.action_contract()
    task = motion.task()
    state = motion.state()
    read_only = host and not (getattr(backend, "_motion", False) and state.arms)
    table = getattr(backend, "table", None)
    lines = [
        "# Task card",
        "",
        f"Instruction (authoritative): {task.instruction!r}",
        f"Robot: {contract.get('robot_model', 'AlohaMini')}. World axes: x right, y forward, z up.",
    ]
    if host:
        lines.append("Read-only. No motion." if read_only else "Physical arm motion enabled.")
        lines.append(
            "The operator judges success. Use finish with status 'done' to report completion."
        )
        if getattr(backend, "bounds", None) is not None:
            lines.append(_workspace(backend.bounds))
    else:
        lines.append("The episode ends by itself when the simulator reports success.")
    if task.step_limit is not None:
        lines.append(
            f"Step budget: {task.step_limit} steps for the episode (used so far: {task.step or 0})."
        )
    fps = contract.get("control_fps", getattr(backend, "control_fps", None))
    if fps:
        lines.append(f"One wait step is {1 / fps:.5g} s ({fps:g} Hz).")
    if table is not None:
        lines.append(f"Table top: z = {table:.4f} m.")
    else:
        lines.append("Table height unknown. Do not assume a support plane.")

    if not state.arms:
        lines.append("Arm reference calibration unavailable. No arm poses, IK or motion.")
    else:
        lines.append(f"Control point: {task.point}. Start pose of each arm:")
        for side, arm in state.arms.items():
            xyz, angles = task.start[side]
            p, y, r = angles
            lines.append(
                f"- {side}: {task.point} {_xyz(xyz)}, pitch {p:.1f} yaw {y:.1f} "
                f"roll {r:.1f}, gripper {arm.gripper:.2f}"
            )
            if task.point == "grasp point":
                closed = motion.tcp_to_grasp(side, 0.0)
                opened = motion.tcp_to_grasp(side, 1.0)
                lines.append(
                    f"  TCP to grasp point in hand axes (m): {_xyz(closed)} when closed, "
                    f"{_xyz(opened)} when open, linear in opening."
                )
            limits = _joint_limits(backend, side, host)
            if limits:
                lines.append(f"  {side} joint limits in degrees: {', '.join(limits)}.")
        closed, opened = contract.get("gripper_closed_rad"), contract.get("gripper_open_rad")
        if closed is not None and opened is not None:
            lines.append(
                f"Gripper opening: 0 closed ({closed:.4g} rad), 1 open ({opened:.4g} rad)."
            )
        gap = getattr(backend, "gap_limits_m", None)
        if gap is not None:
            lines.append(
                f"Approximate pad gap: {gap[0] * 1000:.1f} mm closed "
                f"to {gap[1] * 1000:.1f} mm open."
            )
        elif host:
            lines.append("Finger gap in metres is uncalibrated. Check the pictures.")

    pictures, depth = _camera_lines(tools.views, sam3_url)
    lines.extend(pictures)
    return "\n".join(lines) + "\n", {
        "task": task.task_name,
        "table_z": table,
        "cameras": list(tools.views),
        "depth": bool(depth),
        "sam3": bool(sam3_url),
        "read_only": read_only,
        "point": task.point,
    }

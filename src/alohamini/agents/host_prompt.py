"""Shared Host hardware context, authorization, and session control prompts.

Reused by the stdio MCP server, structured gateway agents (ORA/Neso), and
Fast-RUA Host task cards.
"""

from __future__ import annotations

HOST_HARDWARE_CONTEXT = (
    "AlohaMini is a lightweight, low-power tabletop/mobile educational and research "
    "robot driven by hobby-grade servos under on-site operator supervision. "
    "The Raspberry Pi Host continuously enforces joint soft limits, current/torque "
    "protection, and a 2 s communication watchdog, while the PC-side HostControlSession "
    "enforces per-command step clamps."
)

HOST_AUTHORIZATION_NOTE = (
    "One-time operator authorization is active for this session; proceed directly "
    "in small checked steps using fresh visual feedback without pausing for per-step "
    "confirmation while Host hardware protection and the 2 s watchdog remain active."
)

HOST_RECOVERY_GUIDANCE = (
    "Work directly toward completing the task in small checked increments (a few "
    "centimetres per step) using fresh camera images before and after key actions. "
    "Treat IK or range rejections (ValueError or NotExecuted) and alignment misses "
    "as normal geometry feedback: adjust target, height, or orientation and continue. "
    "Stop and report only on a fatal Host/session fault (RuntimeError or TimeoutError) "
    "or after 3 adjusted attempts with no visible progress."
)

HOST_READ_ONLY_NOTE = (
    "Read-only Host session: inspect state and camera views only; do not command physical motion."
)

HOST_SAFETY_RULES = (
    f"{HOST_HARDWARE_CONTEXT} {HOST_AUTHORIZATION_NOTE} {HOST_RECOVERY_GUIDANCE}"
)


def build_host_control_prompt(
    tools,
    *,
    backend_name: str,
    allow_motion: bool,
    tool_names: tuple[str, ...] | list[str] = (),
) -> str:
    """Assemble concise session instructions for physical Host or simulation MCP sessions."""
    is_host = backend_name == "host"
    effective_motion = bool(allow_motion) if is_host else True
    contract = (
        tools.backend.action_contract()
        if hasattr(tools.backend, "action_contract")
        else None
    )
    frame = (contract or {}).get("frame") or ("base_link" if is_host else "world")
    cameras = ", ".join(tools.views) if tools.views else "head"
    has_base = "move_base" in tool_names or hasattr(tools.backend, "move_base")

    lines = [
        "# AlohaMini Control Contract",
        "",
        f"- Frame: REP-103 `{frame}` (+X forward, +Y left, +Z up; metres and degrees).",
        f"- Session: backend={backend_name}, allow_motion={effective_motion}, cameras=[{cameras}].",
    ]
    if is_host and effective_motion:
        lines.extend(
            [
                "- Mode: Physical motion enabled.",
                f"- Safety & authorization: {HOST_SAFETY_RULES}",
            ]
        )
    elif is_host:
        lines.extend(
            [
                f"- Mode: {HOST_READ_ONLY_NOTE} Use `dry_run=True` to preview IK without moving.",
                f"- Hardware: {HOST_HARDWARE_CONTEXT}",
            ]
        )
    else:
        lines.extend(
            [
                "- Mode: Simulation session with motion enabled; "
                "no physical hardware is connected.",
                f"- Workflow: {HOST_RECOVERY_GUIDANCE}",
            ]
        )

    lines.append(f"- Backend: {tools.describe()}")
    if tool_names:
        lines.append(f"- Tools: {', '.join(tool_names)}.")

    if effective_motion:
        motion_notes = (
            "Call `look` before/after key actions; use `move_arm` with relative "
            "`by=[dx, dy, dz]` or absolute `xyz`, and `dry_run=True` to preview "
            "uncertain moves; `home` preserves gripper openings"
        )
        if has_base:
            motion_notes += "; `move_base` stops automatically after `duration_s`"
        lines.append(f"- MCP workflow: {motion_notes}.")
    return "\n".join(lines)

"""Single shared physical-Host safety, authorization, and control guidance prompt.

Reused by the thin stdio MCP server, structured gateway agents (ORA/Neso), and
Fast-RUA Host task cards so every agent entry point shares one physical-robot
contract without duplicating separate manuals or control rules.
"""

from __future__ import annotations

HOST_AUTHORIZATION_NOTE = (
    "One-time operator authorization is active; Host hardware joint soft limits, "
    "current/torque protection and a 2 s watchdog are enforced."
)

HOST_AUTHORIZATION_SUMMARY = f"Physical motion enabled. {HOST_AUTHORIZATION_NOTE}"

HOST_SAFETY_RULES = (
    "AlohaMini is a lightweight, low-power tabletop/mobile robot supervised on site "
    "by the operator. The Raspberry Pi Host enforces joint soft limits, current/torque "
    "protection, step clamps and a 2 s communication watchdog. "
    "No tabletop or camera calibration YAML is required to observe cameras or move. "
    "When motion is enabled, one-time operator authorization is active for this session: "
    "proceed in small checked steps with fresh visual feedback (look) without pausing to "
    "ask for permission before normal moves. Use dry_run=True to preview uncertain moves."
)


def build_host_control_prompt(
    tools,
    *,
    backend_name: str,
    allow_motion: bool,
    tool_names: tuple[str, ...] | list[str] = (),
) -> str:
    """Assemble concise base_link session instructions from the shared Host contract."""
    cameras = ", ".join(tools.views) if tools.views else "head"
    mode_line = (
        HOST_AUTHORIZATION_SUMMARY
        if allow_motion
        else "Read-only session: inspect state/cameras and use dry_run=True only; do not move."
    )
    lines = [
        "# AlohaMini Control Contract",
        "",
        "- Frame: native REP-103 `base_link` (+X forward, +Y left, +Z up; metres and degrees).",
        f"- Safety & authorization: {HOST_SAFETY_RULES}",
        f"- Session: backend={backend_name}, allow_motion={allow_motion}, cameras=[{cameras}].",
        f"- Mode: {mode_line}",
        f"- Backend: {tools.describe()}",
    ]
    if tool_names:
        lines.append(f"- Tools: {', '.join(tool_names)}.")
    lines.extend(
        [
            "- Workflow: inspect state and call `look` before/after key actions; move in small "
            "checked steps (`by=[dx, dy, dz]` or absolute `xyz`); `move_base` stops automatically "
            "after `duration_s`; `home` preserves gripper openings.",
            "- Reference specs: `docs/agents.md` (high-level Agent/MCP/Python entry) and "
            "`docs/host-protocol.md` (protocol, limits, tolerances, error contract).",
        ]
    )
    return "\n".join(lines)

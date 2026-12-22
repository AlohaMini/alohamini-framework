"""A turn-based interaction loop shared by simulator and Host sessions."""

import json
from dataclasses import dataclass
from functools import partial

from alohamini.agents.cells import NotFound, RobotError


@dataclass(frozen=True)
class Decision:
    code: str | None = None
    text: str = ""
    finish: bool = False
    status: str | None = None
    function: dict | None = None


def run_cell(turn, code, tools, cells, session):
    """Execute one decision, then feed the observed state back to the agent."""
    return _execute(turn, code, tools, session, lambda: cells.run(code))


def _execute(turn, code, tools, session, run):
    tools.calls.clear()
    tools.pictures.clear()
    output, error = run()
    if not tools.views:
        tools.refresh()
    if tools.pictures and tools.pictures[-1][2].get("before_action"):
        tools.pictures.extend(
            (name, view.rgb, {"after_action": True}) for name, view in tools.views.items()
        )
    state = tools.backend.state()
    session.feedback(turn, code, output, error, tools, state)
    return output, error, state


def _invoke(agent, function, tools):
    try:
        value = agent.invoke(function, tools)
    except (RobotError, NotFound, TypeError, ValueError, PermissionError) as exc:
        return "", str(exc)
    return json.dumps(value, allow_nan=False), None


def run_episode(agent, tools, cells, session, *, max_turns):
    tools.refresh()
    state = tools.state()
    session.start(agent.prompt(tools), tools.instruction, tools.views, state)
    result = {"success": None, "turns": 0, "end": "turn_limit", "cells": 0, "errors": 0}
    for turn in range(1, max_turns + 1):
        decision = agent.decide(session)
        if decision is None:
            result["end"] = "program_end"
            break
        result["turns"] = turn
        session.decision(turn, decision)
        if decision.finish:
            result["end"] = "finish"
            result["finish_status"] = decision.status
            break
        if decision.function:
            _, error, _ = _execute(
                turn, "", tools, session, partial(_invoke, agent, decision.function, tools)
            )
        elif decision.code:
            _, error, _ = run_cell(turn, decision.code, tools, cells, session)
        else:
            session.retry()
            continue
        result["cells"] += 1
        result["errors"] += int(bool(error))
        if error and getattr(agent, "stop_on_error", False):
            result["end"] = "program_error"
            break
        if tools.backend.verdict().get("success") is True:
            result["end"] = "success"
            break
        if not tools.remaining:
            result["end"] = "call_limit"
            break
    result.update(tools.backend.verdict())
    if result["end"] == "program_error":
        result["success"] = False
    return result

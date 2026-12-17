import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from alohamini import cli
from alohamini.agents import cells
from alohamini.agents import cli as agent_cli
from alohamini.agents.fast_rua.adapter import FastRua
from alohamini.agents.runtime import Decision, run_episode
from alohamini.agents.tools import RobotTools
from alohamini.agents.types import CameraView
from alohamini.agents.vision import Vision


class Robot:
    def __init__(self):
        self.moves = []

    def state(self):
        return {"right": {"xyz": [0.1, 0, 0.7]}}

    def describe(self):
        return "Test robot"

    def cameras(self):
        return {"head": CameraView(np.full((48, 64, 3), [0, 0, 255], dtype=np.uint8))}

    def goto(self, arm, xyz, **options):
        if not options["dry_run"]:
            self.moves.append((arm, xyz))
        return {"target": xyz}

    def verdict(self):
        return {"success": bool(self.moves)}


def test_agent_dispatch_preserves_native_model_python(monkeypatch):
    monkeypatch.setenv("ALOHAMINI_EMBODICHAIN_PYTHON", sys.executable)
    runner = Mock(return_value=SimpleNamespace(returncode=2))
    monkeypatch.setattr("alohamini.simulation.cli.subprocess.run", runner)
    args = ["run", "--source", "repo", "--task", "reach", "--local-model", "4B", "--viewer"]
    assert cli._main(["agent", *args]) == 2
    assert runner.call_args.args[0] == [
        sys.executable,
        "-I",
        "-m",
        "alohamini.agents.cli",
        *args,
        "--model-python",
        sys.executable,
    ]


def test_agent_checkout_uses_workspace_and_allows_override(tmp_path, monkeypatch):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    args = ["run", "--task", "reach", "--program", "demo.py"]
    checkout = tmp_path / "tools" / "Fast-RUA"
    with pytest.raises(ValueError, match="--source") as error:
        agent_cli.main(args, in_simulator=True)
    assert str(checkout) in str(error.value)
    monkeypatch.setattr(agent_cli, "_run", lambda opts: opts.source)
    assert agent_cli.main(args, in_simulator=True) == checkout
    override = tmp_path / "custom"
    assert agent_cli.main([*args, "--source", str(override)], in_simulator=True) == override


def test_expert_replays_distinct_seeds_and_reports_failed_attempts(tmp_path, monkeypatch, capsys):
    from alohamini.agents import runtime, session

    args = ["run", "--task", "tangram", "--source", str(tmp_path), "--seed", "42"]
    for extra in (
        ["--expert", "--backend", "host"],
        ["--expert", "--agent", "ora"],
        ["--expert", "--episodes", "0"],
        ["--expert", "--episodes", "2", "--seed", "4294967295"],
        ["--expert", "--program", "demo.py"],
        ["--program", "demo.py", "--episodes", "2"],
    ):
        with pytest.raises(SystemExit):
            agent_cli.main([*args, *extra], in_simulator=True)
    entry = tmp_path / "harness/src/rua_harness/kernel/worker.py"
    entry.parent.mkdir(parents=True)
    entry.touch()
    attempts = []
    recordings = []

    def demonstrate(task, seed, asset_dir):
        assert task == "tangram" and asset_dir is None
        attempts.append(seed)
        if seed == 43:
            raise RuntimeError("teacher failed")
        return [f"robot.wait({seed})", "robot.home()"]

    def record(root, meta):
        recordings.append(meta)
        return nullcontext((SimpleNamespace(observe=None), meta))

    def replay(agent, *args, **kwargs):
        seed = recordings[-1]["seed"]
        assert agent.decide(None).code == f"robot.wait({seed})"
        assert agent.decide(None).code == "robot.home()"
        assert agent.decide(None) is None
        return {"success": seed == 42}

    monkeypatch.setitem(
        sys.modules,
        "alohamini_embodichain.demonstrations",
        SimpleNamespace(DemonstrationFailed=RuntimeError, demonstration=demonstrate),
    )
    monkeypatch.setattr(agent_cli, "_backend", lambda args: nullcontext(Robot()))
    monkeypatch.setattr(cells, "Cells", lambda *args: nullcontext())
    monkeypatch.setattr(session, "record_episode", record)
    monkeypatch.setattr(runtime, "run_episode", replay)
    assert agent_cli.main([*args, "--expert", "--episodes", "3"], in_simulator=True) == 2
    assert attempts == [42, 43, 44]
    assert [item["seed"] for item in recordings if item["expert"]] == [42, 44]
    assert json.loads(capsys.readouterr().out) == {"attempted": 3, "successful": 1}
    assert agent_cli.main([*args, "--expert"], in_simulator=True) == 0
    assert json.loads(capsys.readouterr().out) == {"attempted": 1, "successful": 1}


def test_host_roles_and_read_only_default(monkeypatch):
    backend = Mock()
    monkeypatch.setitem(
        sys.modules, "alohamini.agents.backends.host", SimpleNamespace(Backend=backend)
    )
    monkeypatch.setattr(agent_cli, "_run", agent_cli._backend)
    args = [
        "agent",
        "run",
        "--source",
        "repo",
        "--task",
        "inspect",
        "--program",
        "example.py",
        "--backend",
        "host",
        "--host",
        "mock",
        "--robot_model",
        "alohamini2pro",
    ]
    cli._main([*args, "--camera", "head=forward_left", "--camera", "wrist=wrist_left"])
    backend.assert_called_once_with(
        "mock",
        "alohamini2pro",
        cameras={"head": "forward_left", "wrist": "wrist_left"},
        calibration=None,
        allow_motion=False,
    )
    for extra in [
        ["--viewer"],
        ["--allow-motion"],
        ["--allow-motion", "--calibration", "mock", "--metric3d-url", "http://127.0.0.1:18644"],
        ["--camera", "head=forward", "--camera", "head=chest"],
        ["--camera", "wrist=forward"],
        ["--camera", "head=missing"],
    ]:
        with pytest.raises(SystemExit):
            cli._main([*args, *extra])
    assert backend.call_count == 1


def test_tools_validate_dispatch_and_limit():
    robot = Robot()
    tools = RobotTools(robot, Vision(), "demo", max_calls=5)
    with pytest.raises(ValueError, match="Unavailable"):
        tools.dispatch("__dict__", [], {})
    with pytest.raises(ValueError):
        tools.dispatch("goto", ["left", [0, 0, float("nan")]], {})
    tools.dispatch("goto", ["right"], {"by": [0.1, 0, 0], "dry_run": True})
    assert not robot.moves
    tools.dispatch("goto", ["right"], {"by": [0.1, 0, 0]})
    assert robot.moves == [("right", [0.2, 0, 0.7])]
    with pytest.raises(ValueError):
        tools.dispatch("gripper", ["right", True], {})
    with pytest.raises(ValueError, match="budget"):
        tools.dispatch("state", [], {})


def test_gateway_uses_only_explicit_calls(monkeypatch):
    gateway = Mock()
    monkeypatch.setitem(
        sys.modules, "rua_harness.runtime.episode", SimpleNamespace(TOOLS=["tools"])
    )
    monkeypatch.setitem(
        sys.modules,
        "rua_harness.runtime.llm",
        SimpleNamespace(Gateway=lambda *a, **kw: gateway, GatewayError=RuntimeError),
    )
    agent = FastRua("http://example.invalid", "demo")

    def reply(name, **arguments):
        return {"function": {"name": name, "arguments": json.dumps(arguments)}}

    gateway.ask.return_value = SimpleNamespace(text="robot.home()", calls=[])
    assert agent.decide(Mock()).code is None
    move = reply("python", code="robot.state()")
    gateway.ask.return_value = SimpleNamespace(text="", calls=[move, move])
    with pytest.raises(ValueError, match="one tool"):
        agent.decide(Mock())
    gateway.ask.return_value = SimpleNamespace(text="", calls=[move])
    assert agent.decide(Mock()).code == "robot.state()"
    finish = reply("finish", status="stuck", summary="No route")
    gateway.ask.return_value = SimpleNamespace(text="", calls=[finish])
    assert agent.decide(Mock()) == Decision(text="No route", finish=True, status="stuck")
    agent.close()
    gateway.close.assert_called_once()


def test_session_retries_and_only_backend_scores():
    robot = Robot()
    tools = RobotTools(robot, Vision(), "demo")
    agent = Mock(stop_on_error=False)
    session = Mock()
    worker = Mock()
    agent.decide.side_effect = [
        Decision(text="done"),
        Decision("1+1"),
        Decision(finish=True, status="stuck"),
    ]
    worker.run.return_value = ("2", None)
    result = run_episode(agent, tools, worker, session, max_turns=5)
    assert result["end"] == "finish" and result["success"] is False
    worker.run.assert_called_once_with("1+1")
    session.retry.assert_called_once()
    agent.stop_on_error = True
    agent.decide.side_effect = [Decision("raise ValueError")]
    worker.run.return_value = ("", "ValueError")
    result = run_episode(agent, tools, worker, session, max_turns=5)
    assert result["errors"] == 1 and result["end"] == "program_error"


def test_look_then_move_includes_the_new_view():
    robot = Robot()
    tools = RobotTools(robot, Vision(), "demo")
    agent = Mock(stop_on_error=True)
    agent.decide.return_value = Decision("look_and_move()")

    def execute(code):
        tools.pictures.append(("head", tools.views["head"].rgb, {}))
        tools.dispatch("goto", ["right", [0.2, 0, 0.7]], {})
        return "", None

    run_episode(agent, tools, SimpleNamespace(run=execute), Mock(), max_turns=1)
    assert [info for _, _, info in tools.pictures] == [
        {"before_action": True},
        {"after_action": True},
    ]
    assert tools.pictures[-1][1] is tools.views["head"].rgb


def test_unreachable_dry_run_returns_a_receipt_without_changing_angles():
    robot = Robot()
    robot.goto = Mock(side_effect=ValueError("No IK solution"))
    tools = RobotTools(robot, Vision(), "demo")
    result = tools.dispatch("goto", ["right", [1, 0, 1]], {"dry_run": True, "pitch": 30})
    assert result == {"executed": False, "reachable": False, "reason": "No IK solution"}
    assert not tools.angles
    with pytest.raises(ValueError, match="No IK"):
        tools.dispatch("goto", ["right", [1, 0, 1]], {})


def test_only_completed_control_sessions_can_be_scored_once(tmp_path):
    record = tmp_path / "result.json"
    result = dict(bench="host", allow_motion=True, infrastructure_valid=True, cells=1, success=None)
    args = ["agent", "score", str(tmp_path), "--outcome", "success"]
    for invalid in (
        {"bench": "embodichain"},
        {"allow_motion": False},
        {"infrastructure_valid": False},
        {"success": False},
        {"cells": 0},
    ):
        record.write_text(json.dumps({**result, **invalid}))
        with pytest.raises(ValueError, match="unscored"):
            cli._main(args)
    record.write_text(json.dumps(result))
    assert cli._main(args) == 0
    assert json.loads(record.read_text())["success"] is True
    with pytest.raises(ValueError, match="unscored"):
        cli._main(args)


@pytest.mark.skipif(
    not os.getenv("ALOHAMINI_FAST_RUA_SOURCE"), reason="requires the Fast-RUA harness"
)
@pytest.mark.parametrize("expert", [False, True])
def test_real_harness_isolated_episode(monkeypatch, tmp_path, expert):
    from alohamini.perception.depth_service import Metric3DClient

    source = Path(os.environ["ALOHAMINI_FAST_RUA_SOURCE"])
    robot = Robot()
    image = robot.cameras()["head"].rgb
    robot.cameras = lambda: {"head": CameraView(image, np.eye(3), np.eye(4))}
    requests = []

    def predict(client, rgb, fx):
        requests.append((client.url, fx))
        return np.ones(rgb.shape[:2], np.float32)

    monkeypatch.setattr(Metric3DClient, "__call__", predict)
    monkeypatch.setattr(agent_cli, "_backend", lambda args: nullcontext(robot))
    monkeypatch.setattr(agent_cli, "find_spec", lambda name: True)
    monkeypatch.delenv("ALOHAMINI_EMBODICHAIN_PYTHON", raising=False)
    program = tmp_path / "program.py"
    program.write_text("""m=robot.find("head", text="blue")
print(robot.estimate_3d("head", target=m[0]))
robot.look(grid=True,masks=m,marks=[(20,20,"a")],tile=True)
target=robot.state().right.xyz
# %%
robot.goto("right",target)
""")
    if expert:
        monkeypatch.setitem(
            sys.modules,
            "alohamini_embodichain.demonstrations",
            SimpleNamespace(demonstration=lambda *_: program, DemonstrationFailed=RuntimeError),
        )
    args = [
        "agent",
        "run",
        "--source",
        str(source),
        "--task",
        "reach",
        "--output-dir",
        str(tmp_path),
        "--metric3d-url",
        "http://127.0.0.1:18644",
    ]
    args.extend(["--expert"] if expert else ["--program", str(program)])
    assert cli._main(args) == 0
    (record,) = tmp_path.glob("*/result.json")
    result = json.loads(record.read_text())
    assert result["program"] == program.name and result.get("expert", False) is expert
    assert result["success"] and result["turns"] == 2 and result["infrastructure_valid"]
    entries = [json.loads(row) for row in (record.parent / "cells.jsonl").read_text().splitlines()]
    assert requests == [("http://127.0.0.1:18644/metric3d", 1)]
    assert result["depth_estimator"] == "metric3d"
    assert entries[0]["calls"][1]["result"]["estimated"] is True
    assert entries[1]["calls"][0]["name"] == "goto" and len(robot.moves) == 1
    capture = entries[0]["calls"][0]["capture"]
    with np.load(record.parent / f"frames/{capture:05d}_0.npz") as sample:
        assert np.array_equal(sample["rgb"], robot.cameras()["head"].rgb)
        assert "depth" not in sample
    with cells.Cells(source / "harness" / "src", Mock()) as worker:
        _, error = worker.run("open(" + repr(str(program)) + ").read()")
        assert error and "target=robot.state" not in error

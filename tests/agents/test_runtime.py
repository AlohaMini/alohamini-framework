import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from alohamini import cli
from alohamini.agents import cells
from alohamini.agents import cli as agent_cli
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
    args = ["run", "--task", "reach", "--local-model", "4B", "--viewer"]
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


@pytest.mark.parametrize(
    "mode",
    [["--local-model", "4B"], ["--agent", "ora", "--model", "demo", "--api-base", "http://fake"]],
)
def test_chat_template_switch_requires_fast_rua_gateway(mode, capsys):
    with pytest.raises(SystemExit):
        agent_cli.main(
            ["run", "--task", "reach", *mode, "--no-chat-template-kwargs"], in_simulator=True
        )
    assert "requires a Fast-RUA gateway" in capsys.readouterr().err


def test_model_requires_pinned_harness_before_starting_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    monkeypatch.setitem(sys.modules, "rua_harness", None)
    args = ["run", "--task", "reach", "--local-model", "4B"]
    with pytest.raises(FileNotFoundError, match="Fast-RUA-4B-SFT"):
        agent_cli.main(args, in_simulator=True)
    assert not (tmp_path / "tools").exists()
    (tmp_path / "pretrained/Fast-RUA-4B-SFT").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="Fast-RUA harness unavailable"):
        agent_cli.main([*args, "--source", str(tmp_path)], in_simulator=True)
    fake = tmp_path / "harness/src/rua_harness/runtime/episode.py"
    fake.parent.mkdir(parents=True)
    fake.write_text("raise AssertionError()")
    with pytest.raises(ValueError, match="Unexpected Fast-RUA"):
        agent_cli.main([*args, "--source", str(tmp_path)], in_simulator=True)


def test_simulation_wrist_roles_keep_the_head_view(monkeypatch):
    run = ["run", "--task", "tangram", "--program", "demo.py"]
    backend = Mock()
    monkeypatch.setitem(
        sys.modules, "alohamini_embodichain.agent", SimpleNamespace(Backend=backend)
    )
    monkeypatch.setattr(agent_cli, "_run", agent_cli._backend)
    agent_cli.main(run, in_simulator=True)
    assert backend.call_args.kwargs["cameras"] == ("head",)
    agent_cli.main([*run, "--camera", "left_wrist", "--camera", "right_wrist"], in_simulator=True)
    assert backend.call_args.kwargs["cameras"] == ("head", "left_wrist", "right_wrist")
    for options in (["head=forward"], ["wrist_left"], ["left_wrist", "--camera", "left_wrist"]):
        with pytest.raises(SystemExit):
            agent_cli.main([*run, "--camera", *options], in_simulator=True)


def test_expert_replays_distinct_seeds_and_reports_failed_attempts(tmp_path, monkeypatch, capsys):
    from alohamini.agents import runtime, session

    args = ["run", "--task", "reach", "--seed", "42"]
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
    program = tmp_path / "reach.py"
    program.write_text("# %% locate\nrobot.measure('blue')\n# %%\nrobot.home()\n")
    demonstrate = Mock(return_value=program)
    recordings = []

    def record(root, meta):
        recordings.append(meta)
        return nullcontext((SimpleNamespace(observe=None), meta))

    def replay(agent, *args, **kwargs):
        assert agent.decide(None).code == "robot.measure('blue')"
        assert agent.decide(None).code == "robot.home()"
        assert agent.decide(None) is None
        return {"success": recordings[-1]["seed"] != 43}

    monkeypatch.setitem(
        sys.modules,
        "alohamini_embodichain.demonstrations",
        SimpleNamespace(demonstration=demonstrate),
    )
    monkeypatch.setattr(agent_cli, "_backend", lambda args: nullcontext(Robot()))
    monkeypatch.setattr(cells, "Cells", lambda *args: nullcontext())
    monkeypatch.setattr(session, "record_episode", record)
    monkeypatch.setattr(runtime, "run_episode", replay)
    assert agent_cli.main([*args, "--expert", "--episodes", "3"], in_simulator=True) == 2
    demonstrate.assert_called_once_with("reach")
    assert all(item["expert"] and item["program"] == program.name for item in recordings)
    assert [(item["seed"], item["success"]) for item in recordings] == [
        (42, True),
        (43, False),
        (44, True),
    ]
    assert json.loads(capsys.readouterr().out) == {"attempted": 3, "successful": 2}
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
    cli._main([*args, "--allow-motion"])
    assert backend.call_args.kwargs == dict(
        cameras={"head": "forward"},
        calibration=None,
        allow_motion=True,
    )
    # MCP subcommand parses physical Host args cleanly (including optional --skills).
    mcp_calls = []
    monkeypatch.setattr(agent_cli, "_mcp", lambda parsed: mcp_calls.append(parsed) or 0)
    assert (
        cli._main(
            [
                "agent",
                "mcp",
                "--backend",
                "host",
                "--host",
                "mock",
                "--robot_model",
                "alohamini2pro",
                "--allow-motion",
                "--skills",
                "skills.json",
            ]
        )
        == 0
    )
    assert (
        mcp_calls[0].allow_motion is True
        and mcp_calls[0].camera == {"head": "forward"}
        and str(mcp_calls[0].skills) == "skills.json"
    )
    for extra in [
        ["--viewer"],
        ["--allow-motion", "--metric3d-url", "http://127.0.0.1:18644"],
        ["--allow-motion", "--calibration", "mock", "--metric3d-url", "http://127.0.0.1:18644"],
        ["--camera", "head=forward", "--camera", "head=chest"],
        ["--camera", "wrist=forward"],
        ["--camera", "head=missing"],
    ]:
        with pytest.raises(SystemExit):
            cli._main([*args, *extra])
    # --no-sandbox is forbidden for model agents.
    with pytest.raises(SystemExit):
        cli._main(
            [
                "agent",
                "run",
                "--task",
                "reach",
                "--model",
                "m",
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--no-sandbox",
            ]
        )
    assert backend.call_count == 2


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


def test_carry_requires_positive_feedback_and_does_not_block_recovery():
    robot = Robot()
    tools = RobotTools(robot, Vision(), "carry")
    target = [0.3, 0, 0.8]
    for state in ({"holding": None}, {"holding": False}, {}, None):
        robot.state = Mock(return_value={"right": state})
        with pytest.raises(cells.NotExecuted, match="holding"):
            tools.dispatch("goto", ["right", target], {"require_holding": True})
    with pytest.raises(ValueError, match="grasp_width_m"):
        tools.goto("right", target, grasp_width_m=0.02)
    with pytest.raises(ValueError, match="grasp_width_m"):
        tools.gripper("right", "close", grasp_width_m=0.02)
    with pytest.raises(ValueError, match="require_holding"):
        tools.goto("right", target, require_holding=True, grip="open")
    assert not robot.moves
    tools.goto("right", target)
    robot.state = Mock(return_value={"right": {"holding": True}})
    tools.goto("right", target, require_holding=True)
    assert robot.moves == [("right", target)] * 2


def test_gateway_uses_only_explicit_calls():
    from alohamini.agents.gateway import _message

    message = {"content": "robot.home()"}
    choice = {"message": message}
    response = {"choices": [choice]}
    assert _message(response) == ("robot.home()", None, None)
    call = {"function": {"name": "observe", "arguments": "{}"}}
    message["tool_calls"] = [call, call]
    with pytest.raises(ValueError, match="one tool"):
        _message(response)
    message["tool_calls"] = [call]
    assert _message(response) == ("robot.home()", "observe", {})
    choice["finish_reason"] = "length"
    with pytest.raises(ValueError, match="incomplete"):
        _message(response)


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
    assert result["reason"] == "No IK solution" and result["dry_run"]
    assert not any(result[k] for k in ("executed", "reachable", "reached", "ok", "moved"))
    assert result["target"] == [1, 0, 1] and result["target_angles"][0] == 30
    assert not tools.angles
    with pytest.raises(cells.NotExecuted, match="No IK"):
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


@pytest.mark.parametrize("expert", [False, True])
def test_native_isolated_episode(monkeypatch, tmp_path, expert):
    from alohamini.perception.depth_service import Metric3DClient

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    monkeypatch.setitem(sys.modules, "rua_harness", None)
    robot = Robot()
    image = robot.cameras()["head"].rgb
    views = {"head": CameraView(image, np.eye(3), np.eye(4))}
    robot.camera_sources = {"head": "workspace"}
    if expert:
        robot.camera_sources["left_wrist"] = "left_camera"
        views["left_wrist"] = CameraView(
            image.copy(), np.eye(3), np.eye(4), np.ones(image.shape[:2], dtype=np.float32)
        )
    robot.cameras = lambda: views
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
            SimpleNamespace(demonstration=lambda task: program),
        )
    args = [
        "agent",
        "run",
        "--task",
        "reach",
        "--output-dir",
        str(tmp_path),
        "--metric3d-url",
        "http://127.0.0.1:18644",
    ]
    args.extend(["--expert", "--camera", "left_wrist"] if expert else ["--program", str(program)])
    assert cli._main(args) == 0
    (record,) = tmp_path.glob("*/result.json")
    result = json.loads(record.read_text())
    assert result["agent"] == "program"
    assert result["program"] == program.name and result.get("expert", False) is expert
    assert result["cameras"] == robot.camera_sources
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
    if expert:
        assert (record.parent / "pictures/002_start_left_wrist.jpg").is_file()
        with np.load(record.parent / f"frames/{capture:05d}_1.npz") as sample:
            np.testing.assert_array_equal(sample["depth"], views["left_wrist"].depth)
    with cells.Cells(Mock()) as worker:
        _, error = worker.run("open(" + repr(str(program)) + ").read()")
        assert error and "target=robot.state" not in error

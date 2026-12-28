import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from alohamini.agents import cli
from alohamini.agents.registry import AGENTS
from alohamini.agents.runtime import run_episode
from alohamini.agents.tools import RobotTools
from alohamini.agents.types import CameraView, tcp_rotation
from alohamini.agents.vision import Vision
from alohamini.simulation.frames import rotation_rpy


def scene():
    pose = {
        "xyz": [0.1, 0.1, 0.9],
        "rotation": rotation_rpy([0, 0, np.pi / 2]).tolist(),
        "opening": 0.7,
    }
    robot = SimpleNamespace(
        state=lambda: {"right": pose, "left": pose},
        describe=lambda: "Simulation",
        goto=Mock(return_value={"executed": True}),
        gripper=Mock(return_value={"opening": 1}),
        cameras=lambda: {"head": CameraView(np.zeros((32, 32, 3), np.uint8))},
        verdict=lambda: {"success": False},
    )
    tools = RobotTools(robot, Vision(), "Move", max_calls=16)
    tools.refresh()
    return tools


def agent_with_replies(name, *calls):
    driver = AGENTS[name].__new__(AGENTS[name])
    driver.ask = Mock(side_effect=[("", name, args) for name, args in calls])
    return driver


@pytest.mark.parametrize("name", ["ora", "neso"])
def test_structured_gateways_do_not_inherit_fast_rua_credentials(monkeypatch, name):
    monkeypatch.delenv("ALOHAMINI_AGENT_API_KEY", raising=False)
    monkeypatch.setenv("FAST_RUA_API_KEY", "rua-only")
    agent = AGENTS[name]("http://127.0.0.1:1/v1", "demo")
    try:
        assert agent.gateway.headers["Authorization"] == "Bearer local"
    finally:
        agent.close()


def test_neso_world_delta_left_multiplies_current_orientation():
    tools = scene()
    driver = agent_with_replies(
        "neso",
        ("get_observation", {}),
        (
            "move_by",
            dict(right_eef_position_delta=[0.1, 0, 0], right_eef_rotation_delta_deg=[90, 0, 0]),
        ),
        ("set_gripper", dict(right_gripper="open")),
    )
    session = Mock()
    result = run_episode(driver, tools, None, session, max_turns=3)
    assert result["errors"] == 0 and result["cells"] == 3
    feedback = json.loads(session.feedback.call_args_list[0].args[2])
    assert feedback["state"]["right_eef_rotation_deg"] == pytest.approx([0, 0, 90])
    call = tools.backend.goto.call_args
    assert call.args[0] == "right" and call.args[1] == pytest.approx([0.2, 0.1, 0.9])
    measured = tcp_rotation(*[call.kwargs[key] for key in ("pitch", "yaw", "roll")])
    assert measured == pytest.approx(
        rotation_rpy([np.pi / 2, 0, 0]) @ rotation_rpy([0, 0, np.pi / 2])
    )
    tools.backend.gripper.assert_called_once_with("right", 1.0)


def test_ora_tcp_frames_and_finish_do_not_override_environment():
    tools = scene()
    driver = agent_with_replies(
        "ora",
        (
            "move_pose",
            {
                "targets": {
                    "left": {
                        "position_mode": "delta",
                        "position_frame": "end_effector",
                        "translation_m": [0.1, 0, 0],
                        "orientation_mode": "absolute_quaternion",
                        "orientation_xyzw": [0, 0, 0, 1],
                    }
                }
            },
        ),
        ("finish_episode", dict(outcome="success", reason="done")),
    )
    result = run_episode(driver, tools, None, Mock(), max_turns=2)
    assert (
        result["errors"] == 0
        and result["finish_status"] == "success"
        and result["success"] is False
    )
    call = tools.backend.goto.call_args
    assert call.args[1] == pytest.approx([0.1, 0.2, 0.9])
    assert call.kwargs["yaw"] == -90
    bad = agent_with_replies(
        "ora", ("move_to", {"targets": {"right": {"position_m": [0, 0, 1], "path": "auto"}}})
    )
    with pytest.raises(ValueError, match="move_to"):
        run_episode(bad, tools, None, Mock(), max_turns=1)
    assert tools.backend.goto.call_count == 1


def test_structured_actions_respect_read_only_and_report_rejection():
    tools = scene()
    tools.backend.goto.side_effect = PermissionError("read only")
    driver = agent_with_replies(
        "neso", ("move_to", dict(right_eef_position=[1, 0, 0])), ("get_observation", {})
    )
    session = Mock()
    result = run_episode(driver, tools, None, session, max_turns=2)
    assert result["errors"] == 1 and result["turns"] == 2
    assert session.feedback.call_args_list[0].args[3] == "read only"


def test_cli_structured_skill_only_uses_the_operator_config(monkeypatch, tmp_path):
    backend = scene().backend
    backend.run_policy = Mock(return_value={"submitted": 3})
    driver = agent_with_replies("neso", ("run_policy", {"name": "pick"}))
    driver.gateway = Mock()
    monkeypatch.setitem(AGENTS, "neso", lambda *args: driver)
    monkeypatch.setattr(cli, "_backend", lambda args: nullcontext(backend))
    policy = SimpleNamespace(fps=20, checkpoint_manifest_sha256="test")
    monkeypatch.setattr("alohamini.agents.skills.PolicySkills._load", lambda *a: policy)
    config = tmp_path / "skills.json"
    config.write_text(json.dumps({"pick": {"task": "pick", "duration_s": 1, "path": "."}}))
    args = [
        "run",
        "--agent",
        "neso",
        "--model",
        "test",
        "--api-base",
        "unused",
        "--max-turns",
        "1",
        "--backend",
        "host",
        "--host",
        "mock",
        "--robot_model",
        "alohamini2pro",
        "--task",
        "pick",
        "--output-dir",
        str(tmp_path),
        "--skills",
        str(config),
    ]
    with pytest.raises(SystemExit):
        cli.main(args)
    backend.run_policy.assert_not_called()
    assert cli.main([*args, "--allow-motion", "--calibration", "mock"]) == 2
    backend.run_policy.assert_called_once_with(policy, fps=20, duration_s=1)
    driver.gateway.close.assert_called_once()


def test_optional_estimate_is_a_shared_structured_tool():
    tools = scene()
    driver = agent_with_replies("ora", ("estimate_3d", {"cam": "head", "xy": [2, 3]}))
    driver.prompt(tools)
    assert "estimate_3d" not in {item["function"]["name"] for item in driver.tools}
    estimator = Mock(source="metric3d", return_value=np.ones((32, 32)))
    robot = tools.backend
    robot.cameras = lambda: {
        "head": CameraView(np.zeros((32, 32, 3), np.uint8), np.eye(3), np.eye(4))
    }
    tools = RobotTools(robot, Vision(estimator=estimator), "Inspect")
    tools.refresh()
    driver.prompt(tools)
    decision = driver.decide(None)
    result = driver.invoke(decision.function, tools)
    assert result["xyz"] == [2, 3, 1] and result["source"] == "metric3d"
    assert result["estimated"] and not robot.goto.called


@pytest.mark.parametrize("name", ["ora", "neso"])
def test_structured_agents_dynamically_expose_and_dispatch_lift_and_base(name):
    # 1) Tabletop backend without lift/base: tools stay hidden and calls are rejected.
    tabletop = scene()
    driver = agent_with_replies(name, ("set_lift", {"height_m": 0.3}))
    prompt_text = driver.prompt(tabletop)
    exposed = {item["function"]["name"] for item in driver.tools}
    assert "set_lift" not in exposed and "move_base" not in exposed
    assert "Whole-body tools" not in prompt_text
    with pytest.raises(ValueError, match="Unknown agent action set_lift"):
        driver.decide(None)

    # 2) Partial capability gating via supports_tool: only move_base exposed.
    partial_robot = SimpleNamespace(
        **{
            **tabletop.backend.__dict__,
            "set_lift": Mock(return_value={"executed": True}),
            "move_base": Mock(return_value={"executed": True}),
            "supports_tool": lambda tool_name: tool_name == "move_base",
        }
    )
    partial_tools = RobotTools(partial_robot, Vision(), "Drive", max_calls=8)
    partial_tools.refresh()
    driver = agent_with_replies(name)
    driver.prompt(partial_tools)
    exposed_partial = {item["function"]["name"] for item in driver.tools}
    assert "move_base" in exposed_partial and "set_lift" not in exposed_partial

    # 3) Whole-body backend (like HostBackend): both set_lift and move_base exposed & dispatched.
    pose = tabletop.backend.state()["left"]
    wb_state = {
        "left": pose,
        "right": pose,
        "lift_m": 0.25,
        "lift_limits_m": [0.0, 0.6],
        "base_vel": [0.0, 0.0, 0.0],
    }
    wb_robot = SimpleNamespace(
        state=lambda: wb_state,
        describe=lambda: "Host whole-body",
        goto=Mock(return_value={"executed": True}),
        gripper=Mock(return_value={"opening": 1}),
        set_lift=Mock(return_value={"executed": False, "dry_run": True, "height_m": 0.35}),
        move_base=Mock(return_value={"executed": True, "vx": 0.1, "vy": 0.0, "vtheta_deg": 15.0}),
        supports_tool=lambda tool_name: tool_name in ("set_lift", "move_base"),
        cameras=lambda: {"head": CameraView(np.zeros((32, 32, 3), np.uint8))},
        verdict=lambda: {"success": False},
    )
    wb_tools = RobotTools(wb_robot, Vision(), "Whole body", max_calls=16)
    wb_tools.refresh()

    calls = [
        ("set_lift", {"height_m": 0.35, "seconds": 1.5, "dry_run": True}),
        ("move_base", {"vx": 0.1, "vtheta_deg": 15.0, "duration_s": 0.4}),
    ]
    if name == "neso":
        calls.insert(0, ("get_observation", {}))
    driver = agent_with_replies(name, *calls)
    session = Mock()
    result = run_episode(driver, wb_tools, None, session, max_turns=len(calls))
    assert result["errors"] == 0 and result["cells"] == len(calls)
    wb_prompt = session.start.call_args.args[0]
    assert "set_lift" in wb_prompt and "move_base" in wb_prompt
    wb_robot.set_lift.assert_called_once_with(0.35, seconds=1.5, dry_run=True)
    wb_robot.move_base.assert_called_once_with(0.1, 0.0, 15.0, duration_s=0.4)
    if name == "neso":
        obs_payload = json.loads(session.feedback.call_args_list[0].args[2])
        assert obs_payload["state"]["lift_m"] == pytest.approx(0.25)
        assert obs_payload["state"]["lift_limits_m"] == [0.0, 0.6]
        assert obs_payload["state"]["base_vel"] == [0.0, 0.0, 0.0]

    # 4) Schema validation rejects malformed set_lift / empty or duration-only move_base calls.
    bad_lift = agent_with_replies(name, ("set_lift", {"height_m": 0.3, "seconds": 0}))
    bad_lift.prompt(wb_tools)
    with pytest.raises(ValueError, match="set_lift"):
        bad_lift.decide(None)
    bad_base = agent_with_replies(name, ("move_base", {}))
    bad_base.prompt(wb_tools)
    with pytest.raises(ValueError, match="move_base"):
        bad_base.decide(None)
    zero_vel_base = agent_with_replies(name, ("move_base", {"duration_s": 0.5}))
    zero_vel_base.prompt(wb_tools)
    with pytest.raises(ValueError, match="move_base"):
        zero_vel_base.decide(None)

    # 5) Read-only Host backend prompt clarifies dry_run=true only without misleading motion text.
    ro_robot = SimpleNamespace(**{**wb_robot.__dict__, "_motion": False})
    ro_tools = RobotTools(ro_robot, Vision(), "Inspect", max_calls=8)
    ro_tools.refresh()
    ro_driver = agent_with_replies(name)
    ro_prompt = ro_driver.prompt(ro_tools)
    assert "Whole-body tools available:" not in ro_prompt
    assert "dry_run=true only" in ro_prompt

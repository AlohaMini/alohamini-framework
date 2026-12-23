"""In-memory Host only. No hardware or network transport."""

import json
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import yaml

from alohamini.agents import cells, cli
from alohamini.agents.backends import _cameras, host
from alohamini.agents.skills import PolicySkills
from alohamini.agents.tools import RobotTools
from alohamini.agents.vision import Vision
from alohamini.calibration.encoder import HostPositionUnits
from alohamini.datasets.record import state_names
from alohamini.hardware.camera import JpegSnapshot
from alohamini.perception.rgbd import Calibration, DepthFrame, Intrinsics
from alohamini.protocol import IDLE_LEASE, HostSnapshot
from alohamini.runtime.camera_stream import encode_camera_stream_message
from alohamini.schema import CommandIdentity
from tests.inference.test_replay import Clock, replay_snapshot
from tests.robots.test_model_coordinate_binding import standard_robot

MODEL = "alohamini2pro"
TARGET = [0.33, 0.19, 0.55]


def jpeg(pixel):
    return cv2.imencode(".jpg", np.full((8, 12, 3), pixel, np.uint8))[1].tobytes()


class FakeClient:
    client_id = "test-agent"
    connected = closed = stuck = ignore = False

    def __init__(self):
        self.clock = Clock()
        self.sent = []
        self.data = standard_robot(1000).payload
        self.status = self.data["_safety"]
        self.status["supports_idle_lease"] = True
        self.data["lift_axis.height_mm"] = 300.0
        self.data["lift_axis.reference_sequence"] = 1
        metadata = self.data["_robot_metadata"]
        for name, tick in metadata["reference_calibration"]["reference_ticks"].items():
            m = metadata["motors"][name]
            units = HostPositionUnits(
                **{k: m[k] for k in ("normalization", "range_min", "range_max", "drive_mode")}
            )
            self.data[f"{name}.pos"] = units.from_tick(tick)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def connect_control(self):
        self.connected = True
        return self.refresh()

    def refresh(self, **kwargs):
        self.clock.sleep(0.001)
        now = self.clock.now
        payload = deepcopy(self.data)
        payload["_host_timing"] = {
            "state_sample_started_monotonic_s": now,
            "state_sample_finished_monotonic_s": now,
            "camera_capture_monotonic_s": {"forward": now},
        }
        images = {"forward": jpeg([240, 25, 10])} if kwargs.get("include_images") else {}
        return HostSnapshot(payload, images, now, now)

    read = refresh

    def send_command(self, targets, *, based_on):
        assert self.connected
        self.sent.append(dict(targets))
        identity = CommandIdentity(
            self.client_id, len(self.sent), "session", self.status["control_epoch"]
        )
        idle = targets == {IDLE_LEASE: 1}
        if not self.ignore:
            self.status.update(
                control_owner=self.client_id,
                command=asdict(identity),
                target_source="idle" if idle else "command",
                phase="ready" if idle else "active",
            )
            if not idle and not self.stuck:
                self.data.update(targets)
                feedback = self.data.get("_motor_feedback", {}).get("motors")
                if feedback:
                    motors = self.data["_robot_metadata"]["motors"]
                    for key, value in targets.items():
                        if key.endswith(".pos"):
                            name = key.removesuffix(".pos")
                            m = motors[name]
                            fields = ("normalization", "range_min", "range_max", "drive_mode")
                            units = HostPositionUnits(**{k: m[k] for k in fields})
                            feedback[name]["position_raw"] = units.to_tick(value)
        return identity


@pytest.fixture
def fake(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(host, "HostClient", lambda *a, **kw: client)
    monkeypatch.setattr(host.time, "monotonic", lambda: client.clock.now)
    monkeypatch.setattr(host.time, "sleep", client.clock.sleep)
    return client


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(dict(robot_model=MODEL, table_z_m=0.4)))
    return path


def backend(config=None, *, motion=False, camera="forward"):
    return host.Backend(
        "fake", MODEL, cameras={"head": camera}, allow_motion=motion, calibration=config
    )


def test_readonly_dry_run_and_state(fake):
    args = SimpleNamespace(
        backend="host",
        host="fake",
        robot_model=MODEL,
        camera={"head": "forward"},
        calibration=None,
        allow_motion=False,
    )
    with cli._backend(args) as robot:
        tools = RobotTools(robot, Vision(), "inspect")
        assert "Read-only" in robot.describe()
        assert robot.action_contract() == dict(
            robot_model=MODEL,
            frame="base_link",
            gripper_closed_rad=0.32,
            gripper_open_rad=pytest.approx(-1.8030294104),
            home_moves_gripper=False,
        )
        assert robot.verdict() == {"success": None}
        state = tools.dispatch("wait", [1], {})
        json.dumps(state, allow_nan=False)
        assert state["left"]["xyz"] == pytest.approx([0.51765, 0.19029, 0.7952], abs=0.002)
        tools.refresh()
        view = tools.view("head")
        assert view.K is None and view.rgb[0, 0, 0] > 220
        offset = (np.array(TARGET) - state["left"]["xyz"]).tolist()
        kept = tools.dispatch("goto", ["left"], dict(by=offset, dry_run=True))
        assert not kept["reachable"] and not kept["executed"]
        plan = tools.dispatch(
            "goto", ["left"], dict(by=offset, dry_run=True, pitch=90, yaw=0, roll=0)
        )
        assert plan["reachable"] and not plan["executed"] and plan["duration_s"] > 1
        with pytest.raises(PermissionError):
            robot.goto("left", TARGET)
        with pytest.raises(PermissionError):
            robot.gripper("left", 0.5)
        with pytest.raises(PermissionError):
            robot.home()
        with pytest.raises(PermissionError):
            robot.run_policy(None, fps=30, duration_s=1)
    assert fake.closed and not fake.connected and not fake.sent


def test_host_cli_records_the_action_contract(fake, tmp_path):
    program = tmp_path / "inspect.py"
    program.write_text("print(robot.goto('left',[.33,.19,.55],dry_run=True).executed)")
    args = [
        "run",
        "--backend",
        "host",
        "--host",
        "fake",
        "--robot_model",
        MODEL,
        "--task",
        "inspect",
        "--program",
        str(program),
        "--output-dir",
        str(tmp_path),
    ]
    assert cli.main(args) == 0
    (record,) = tmp_path.glob("*/result.json")
    result = json.loads(record.read_text())
    assert result["errors"] == 0 and result["success"] is None
    assert result["action_contract"]["frame"] == "base_link"
    assert result["action_contract"]["home_moves_gripper"] is False
    assert not fake.connected and not fake.sent


def test_motion_without_calibration_yaml_and_optional_table(fake, config, tmp_path):
    with pytest.raises(ValueError, match="boolean"):
        backend(motion=1)
    # Motion works directly without any calibration or tabletop YAML.
    with backend(motion=True) as robot:
        assert robot.table is None
        moved = robot.goto("left", TARGET, pitch=90, yaw=0, roll=0)
        assert moved["xyz"] == pytest.approx(TARGET, abs=0.003)
        home = robot.home("left")
        assert home["left"]["xyz"] == pytest.approx([0.51765, 0.19029, 0.7952], abs=0.003)
    assert fake.sent and fake.sent[-1] == {IDLE_LEASE: 1}
    fake.sent.clear()

    # Optional table_z_m is exposed when provided; invalid non-finite values fail fast.
    bad_table = tmp_path / "bad_table.yaml"
    bad_table.write_text(yaml.safe_dump(dict(robot_model=MODEL, table_z_m="nan")))
    with pytest.raises(ValueError, match="table_z_m"):
        backend(bad_table, motion=True)

    # Unreachable IK targets, invalid gripper values, lift shifts and missing reference still fail.
    with backend(config, motion=True) as robot:
        assert robot.table == 0.4 and "Table Z 0.4 m" in robot.describe()
        with pytest.raises(ValueError):
            robot.goto("left", [2.0, 0.1, 0.1])
        with pytest.raises(ValueError):
            robot.gripper("right", 1.2)
        fake.data["lift_axis.reference_sequence"] += 1
        with pytest.raises(RuntimeError, match="Lift"):
            robot.home()
    assert not fake.sent
    del fake.data["_robot_metadata"]["reference_calibration"]
    with pytest.raises(ValueError, match="reference"), backend(motion=True):
        pass


def test_host_move_example_runs_without_calibration_yaml(fake, tmp_path):
    from pathlib import Path

    example = Path(__file__).resolve().parents[2] / "examples/agents/host_move.py"
    args = [
        "run",
        "--backend",
        "host",
        "--host",
        "fake",
        "--robot_model",
        MODEL,
        "--allow-motion",
        "--task",
        "nudge",
        "--program",
        str(example),
        "--output-dir",
        str(tmp_path),
    ]
    assert cli.main(args) == 0
    (record,) = tmp_path.glob("*/result.json")
    result = json.loads(record.read_text())
    assert result["errors"] == 0 and result["allow_motion"] is True
    assert fake.connected and fake.sent and fake.sent[-1] == {IDLE_LEASE: 1}
    # Trusted --program also runs with --no-sandbox (LocalCells) and MCP CLI starts cleanly.
    out_ns = tmp_path / "no_sandbox"
    assert cli.main([*args[:-1], str(out_ns), "--no-sandbox"]) == 0
    monkeypatch_mod = __import__("alohamini.agents.mcp_server", fromlist=["serve_stdio"])
    orig_serve = monkeypatch_mod.serve_stdio
    served = []
    monkeypatch_mod.serve_stdio = lambda srv: served.append(srv) or 0
    try:
        assert (
            cli.main(
                [
                    "mcp",
                    "--backend",
                    "host",
                    "--host",
                    "fake",
                    "--robot_model",
                    MODEL,
                    "--allow-motion",
                ]
            )
            == 0
        )
    finally:
        monkeypatch_mod.serve_stdio = orig_serve
    assert len(served) == 1 and served[0].allow_motion is True


def test_readonly_without_reference_never_infers_a_tcp(fake):
    fake.data = replay_snapshot("alohamini1").payload
    fake.data["lift_axis.reference_sequence"] = 1
    with host.Backend("fake", "alohamini1", cameras={"head": "forward"}) as robot:
        assert robot.action_contract()["gripper_open_rad"] is None
        state = robot.state()
        assert state["left"]["xyz"] is None
        assert (
            state["host_positions"]["arm_right_gripper.pos"] == fake.data["arm_right_gripper.pos"]
        )
        assert robot.cameras()["head"].world_from_camera is None
        with pytest.raises(ValueError, match="reference"):
            robot.goto("left", TARGET, dry_run=True)
    assert not fake.connected


def test_raw_feedback_and_session_loss(fake, config):
    ticks = fake.data["_robot_metadata"]["reference_calibration"]["reference_ticks"]
    fake.data["_motor_feedback"] = {
        "version": 1,
        "motors": {k: {"position_raw": v} for k, v in ticks.items()},
    }
    # A saturated normalized field cannot supersede actual post-offset encoder ticks.
    fake.data["arm_left_shoulder_pan.pos"] = 100.0
    with backend(config, motion=True) as robot:
        assert robot.state()["left"]["joints"][0] == 0.0
        fake.clock.sleep(1.0)
        fake.data["_motor_feedback"]["motors"]["arm_left_shoulder_pan"]["packet_error"] = 1
        with pytest.raises(RuntimeError, match="raw feedback"):
            robot.gripper("left", 0.3)
        fake.status["host_session_id"] = "other"
        with pytest.raises(RuntimeError):
            robot.home()
    assert not fake.sent


def test_arm_tools_with_measured_feedback(fake, config):
    with backend(config, motion=True) as robot:
        tools = RobotTools(robot, Vision(), "pick")
        initial = robot.state()
        with pytest.raises(ValueError, match="calibrated"):
            tools.goto("left", TARGET, grasp_width_m=0.025)
        with pytest.raises(ValueError, match="calibrated"):
            tools.gripper("left", "close", grasp_width_m=0.025)
        with pytest.raises(cells.NotExecuted):
            tools.goto("left", [2.0, 0.1, 0.1])
        assert not fake.sent
        moved = tools.dispatch("goto", ["left", TARGET], dict(pitch=90, yaw=0, roll=0))
        assert moved["ok"] and moved["at"] == moved["xyz"] and not moved["blocked"]
        assert moved["xyz"] == pytest.approx(TARGET, abs=0.003)
        np.testing.assert_allclose(moved["rotation"], host.tcp_rotation(90, 0, 0), atol=0.003)
        assert robot.state()["right"] == initial["right"]
        assert fake.sent[-1] == {IDLE_LEASE: 1}
        assert len(fake.sent) > 30
        fake.status.update(control_owner=None, control_epoch=1)
        assert tools.dispatch("gripper", ["left", 0.2], {})["opening"] == pytest.approx(
            0.2, abs=0.003
        )
        home = tools.dispatch("home", ["left"], {})
        assert home["left"]["xyz"] == pytest.approx(initial["left"]["xyz"], abs=0.003)
        assert home["left"]["opening"] == pytest.approx(0.2, abs=0.003)
        assert all(
            set(row) == {IDLE_LEASE} or all(k.startswith("arm_left") for k in row)
            for row in fake.sent
        )


@pytest.mark.parametrize("cause,error", [("stuck", RuntimeError), ("ignore", TimeoutError)])
def test_no_false_success_without_motion_and_ack(fake, config, cause, error):
    setattr(fake, cause, True)
    with backend(config, motion=True) as robot, pytest.raises(error):
        robot.gripper("left", 0.5)
    assert fake.sent
    if cause == "stuck":
        assert fake.sent[-1] == {IDLE_LEASE: 1}
    else:
        assert fake.sent[-1]["theta.vel"] == 0


@pytest.mark.parametrize("idle", [False, True])
def test_host_validation_after_command_is_not_an_ik_refusal(fake, config, monkeypatch, idle):
    send = host._Control.send_command

    def reject_after_motion(control, targets, *, based_on):
        if fake.sent and (targets == {IDLE_LEASE: 1}) == idle:
            raise ValueError("Invalid joint feedback")
        return send(control, targets, based_on=based_on)

    monkeypatch.setattr(host._Control, "send_command", reject_after_motion)
    with backend(config, motion=True) as robot:
        tools = RobotTools(robot, Vision(), "move")
        with pytest.raises(RuntimeError, match="Invalid joint feedback"):
            tools.goto("left", TARGET, pitch=90, yaw=0, roll=0)
    assert len(fake.sent) >= 2 and fake.sent[-1] == {IDLE_LEASE: 1}


def test_policy_uses_evaluator_and_checks_commands(fake, config):
    calls = []
    changes = {}

    def select(snapshot):
        calls.append("select")
        assert snapshot.images["forward"]
        return {k: snapshot.payload[k] for k in state_names(MODEL)} | changes

    policy = SimpleNamespace(
        robot_metadata=fake.data["_robot_metadata"],
        cameras=("forward",),
        fps=20,
        checkpoint_manifest_sha256="example",
        reset=lambda: calls.append("reset"),
        select_action=select,
    )
    with backend(config, motion=True) as robot:
        path = config.parent / "skills.json"
        path.write_text(json.dumps({"skill": dict(path=".", task="test", duration_s=0.12)}))
        skills = PolicySkills(path, robot, robot_model=MODEL, device="cpu")
        skills.loaded["skill"] = policy
        tools = RobotTools(robot, Vision(), "test", skills=skills)
        assert "skill" in tools.describe()
        # Whole-body policy actions (base velocity + lift height + arms) pass through unchanged.
        changes.update({"x.vel": 0.12, "lift_axis.height_mm": 330.0})
        result = tools.dispatch("run_policy", ["skill"], {})
        skills.close()
        assert calls[0] == "reset" and result["submitted"] == calls.count("select") > 0
        assert fake.sent[-1] == {IDLE_LEASE: 1}
        assert any(row.get("lift_axis.height_mm") == 330.0 for row in fake.sent)
        assert any(row.get("x.vel") == 0.12 for row in fake.sent)
        for name, value in [
            ("x.vel", 1.0),
            ("theta.vel", 200.0),
            ("lift_axis.height_mm", 900.0),
            ("arm_left_gripper.pos", 105.0),
            ("arm_left_shoulder_pan.pos", 70.0),
        ]:
            changes.clear()
            changes[name] = value
            with pytest.raises(ValueError):
                robot.run_policy(policy, fps=20, duration_s=0.12)
            assert all(row.get(name) != value for row in fake.sent)


def test_whole_body_host_controls_arms_grippers_lift_and_base(fake):
    right_target = [0.33, -0.19, 0.55]
    with backend(motion=True) as robot:
        tools = RobotTools(robot, Vision(), "whole-body")
        state = tools.dispatch("state", [], {})
        assert state["base_vel"] == [0.0, 0.0, 0.0]
        assert len(state["lift_limits_m"]) == 2

        # Synchronized dual-arm move.
        dual = tools.dispatch(
            "move_arms",
            [
                {
                    "left": {"xyz": TARGET, "pitch": 90, "yaw": 0, "roll": 0},
                    "right": {"xyz": right_target, "pitch": 90, "yaw": 0, "roll": 0},
                }
            ],
            {},
        )
        assert dual["left"]["xyz"] == pytest.approx(TARGET, abs=0.003)
        assert dual["right"]["xyz"] == pytest.approx(right_target, abs=0.003)

        # Synchronized dual-gripper move.
        grips = tools.dispatch("set_grippers", [{"left": 0.4, "right": 0.6}], {})
        assert grips["left"]["opening"] == pytest.approx(0.4, abs=0.01)
        assert grips["right"]["opening"] == pytest.approx(0.6, abs=0.01)

        # Lift dry-run, execution, 1-tick negative homed jitter projection, and bounds check.
        preview = tools.dispatch("set_lift", [0.42], {"dry_run": True})
        assert preview["reachable"] and not preview["executed"]
        lifted = tools.dispatch("set_lift", [0.42], {})
        assert lifted["lift_m"] == pytest.approx(0.42, abs=0.004)
        fake.data["lift_axis.height_mm"] = -131.0 / 4096.0
        zeroed = tools.dispatch("set_lift", [0.0], {})
        assert zeroed["lift_m"] == pytest.approx(0.0, abs=0.003)
        fake.data["lift_axis.height_mm"] = -131.0 / 4096.0
        slow = tools.dispatch("set_lift", [0.15], {"seconds": 10.0})
        assert slow["lift_m"] == pytest.approx(0.15, abs=0.004)
        with pytest.raises(ValueError, match="Lift height"):
            tools.dispatch("set_lift", [1.5], {})

        # Base velocity drive + mandatory zero-velocity stop frame before IDLE_LEASE.
        fake.sent.clear()
        base_preview = tools.dispatch(
            "move_base", [0.15, -0.05, 30.0], {"duration_s": 0.1, "dry_run": True}
        )
        assert base_preview["reachable"] and not base_preview["executed"] and not fake.sent
        tools.dispatch("move_base", [0.15, -0.05, 30.0], {"duration_s": 0.1})
        assert any(row.get("x.vel") == 0.15 and row.get("theta.vel") == 30.0 for row in fake.sent)
        assert fake.sent[-2] == {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
        assert fake.sent[-1] == {IDLE_LEASE: 1}
        with pytest.raises(ValueError, match="linear velocity"):
            tools.dispatch("move_base", [0.8, 0.0, 0.0], {"duration_s": 0.1})


def test_mcp_server_single_step_whole_body_and_inline_images(fake):
    import base64
    import io

    from alohamini.agents.mcp_server import AlohaMiniMcpServer, serve_stdio

    with backend(motion=True) as robot:
        tools = RobotTools(robot, Vision(), "interactive")
        server = AlohaMiniMcpServer(tools, backend_name="host", allow_motion=True)
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "prompts/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "prompts/get",
                "params": {"name": "alohamini_control_guide"},
            },
            {"jsonrpc": "2.0", "id": 4, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "get_robot_info", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "look", "arguments": {"cams": "all"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "set_lift", "arguments": {"height_m": 0.35}},
            },
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "move_base", "arguments": {"vx": 0.1, "duration_s": 0.08}},
            },
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "set_gripper",
                    "arguments": {"left": "open", "right": 0.5},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "move_arm", "arguments": {"arm": "left", "xyz": [2.0, 0, 0]}},
            },
        ]
        stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
        stdout = io.StringIO()
        assert serve_stdio(server, stdin=stdin, stdout=stdout) == 0
        rows = map(json.loads, stdout.getvalue().splitlines())
        replies = {row["id"]: row["result"] for row in rows}
        assert set(replies) == set(range(1, 11))
        assert "base_link" in replies[1]["instructions"]
        assert replies[2]["prompts"][0]["name"] == "alohamini_control_guide"
        assert "base_link" in replies[3]["messages"][0]["content"]["text"]
        tool_names = {t["name"] for t in replies[4]["tools"]}
        expected_tools = {
            "get_robot_info",
            "get_state",
            "look",
            "move_arm",
            "move_arms",
            "set_gripper",
            "set_lift",
            "move_base",
            "home",
        }
        assert expected_tools <= tool_names
        info = json.loads(replies[5]["content"][0]["text"])
        assert info["allow_motion"] is True and info["frame"] == "base_link"
        image_blocks = [b for b in replies[6]["content"] if b["type"] == "image"]
        assert len(image_blocks) == 1 and image_blocks[0]["mimeType"] == "image/jpeg"
        assert base64.b64decode(image_blocks[0]["data"]).startswith(b"\xff\xd8")
        lift_res = json.loads(replies[7]["content"][0]["text"])
        assert lift_res["lift_m"] == pytest.approx(0.35, abs=0.004)
        assert not replies[8].get("isError")
        grips = json.loads(replies[9]["content"][0]["text"])
        assert grips["right"]["opening"] == pytest.approx(0.5, abs=0.01)
        assert replies[10]["isError"] is True

        # TimeoutError and RuntimeError surface as MCP tool isError (never JSON-RPC -32603).
        fake.ignore = True
        timeout_reply = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "set_gripper", "arguments": {"left": 0.5}},
            }
        )
        assert "error" not in timeout_reply and timeout_reply["result"]["isError"] is True
        assert json.loads(timeout_reply["result"]["content"][0]["text"])["error_type"] == (
            "TimeoutError"
        )
        fake.ignore = False
        fake.stuck = True
        runtime_reply = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "set_gripper", "arguments": {"left": 0.2}},
            }
        )
        assert "error" not in runtime_reply and runtime_reply["result"]["isError"] is True
        assert json.loads(runtime_reply["result"]["content"][0]["text"])["error_type"] == (
            "RuntimeError"
        )


def test_shared_host_prompt_reused_by_mcp_and_structured_agents(fake):
    from types import SimpleNamespace

    from alohamini.agents import host_prompt, mcp_server
    from alohamini.agents.neso import Neso
    from alohamini.agents.ora import Ora
    from alohamini.perception.projection import CameraView

    assert not hasattr(mcp_server, "MCP_CONTROL_GUIDE")
    with backend(motion=True) as robot:
        tools = RobotTools(robot, Vision(), "inspect")
        tools.refresh()
        server = mcp_server.AlohaMiniMcpServer(tools, backend_name="host", allow_motion=True)
        init = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        instructions = init["result"]["instructions"]
        assert host_prompt.HOST_HARDWARE_CONTEXT in instructions
        assert host_prompt.HOST_AUTHORIZATION_NOTE in instructions
        assert host_prompt.HOST_RECOVERY_GUIDANCE in instructions
        assert "ValueError or NotExecuted" in host_prompt.HOST_RECOVERY_GUIDANCE
        assert "RuntimeError or TimeoutError" in host_prompt.HOST_RECOVERY_GUIDANCE
        assert "3 adjusted attempts" in host_prompt.HOST_RECOVERY_GUIDANCE
        assert host_prompt.HOST_SAFETY_RULES in instructions
        assert "allow_motion=True" in instructions
        assert "docs/agents.md" not in instructions
        assert "docs/host-protocol.md" not in instructions
        for agent in (Ora("http://unused", "model"), Neso("http://unused", "model")):
            prompt = agent.prompt(tools)
            assert host_prompt.HOST_SAFETY_RULES in prompt
            assert "dry_run=True" not in prompt
            assert "`look`" not in prompt

    with backend(motion=False) as robot:
        tools = RobotTools(robot, Vision(), "inspect")
        tools.refresh()
        server = mcp_server.AlohaMiniMcpServer(tools, backend_name="host", allow_motion=False)
        init = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        instructions = init["result"]["instructions"]
        assert host_prompt.HOST_READ_ONLY_NOTE in instructions
        assert host_prompt.HOST_HARDWARE_CONTEXT in instructions
        assert host_prompt.HOST_AUTHORIZATION_NOTE not in instructions
        assert "allow_motion=False" in instructions
        info_reply = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "get_robot_info", "arguments": {}},
            }
        )
        info = json.loads(info_reply["result"]["content"][0]["text"])
        assert info["backend"] == "host" and info["allow_motion"] is False
        assert info["frame"] == "base_link"
        for agent in (Ora("http://unused", "model"), Neso("http://unused", "model")):
            prompt = agent.prompt(tools)
            assert host_prompt.HOST_READ_ONLY_NOTE in prompt
            assert host_prompt.HOST_AUTHORIZATION_NOTE not in prompt

    # EmbodiChain simulation sessions must enable motion and omit physical-Host warnings.
    sim_view = CameraView(np.zeros((8, 12, 3), np.uint8), np.eye(3), np.eye(4), None)
    sim_backend = SimpleNamespace(
        describe=lambda: "AlohaMini2 Pro simulation.",
        action_contract=lambda: {"robot_model": "alohamini2pro", "frame": "world"},
        state=lambda: {"step": 0},
        cameras=lambda: {"head": sim_view},
        goto=lambda *a, **kw: {},
        move_arms=lambda *a, **kw: {},
        gripper=lambda *a, **kw: {},
        home=lambda *a, **kw: {},
        wait=lambda *a, **kw: {},
    )
    sim_tools = RobotTools(sim_backend, Vision(), "reach")
    sim_tools.refresh()
    sim_server = mcp_server.AlohaMiniMcpServer(
        sim_tools, backend_name="embodichain", allow_motion=False
    )
    assert sim_server.allow_motion is True
    sim_init = sim_server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    sim_instructions = sim_init["result"]["instructions"]
    assert "Simulation session with motion enabled" in sim_instructions
    assert "allow_motion=True" in sim_instructions
    assert "REP-103 `world`" in sim_instructions
    assert host_prompt.HOST_RECOVERY_GUIDANCE in sim_instructions
    assert "Read-only" not in sim_instructions
    assert "Raspberry Pi Host" not in sim_instructions
    assert host_prompt.HOST_AUTHORIZATION_NOTE not in sim_instructions
    assert "move_base" not in sim_instructions
    assert "docs/agents.md" not in sim_instructions
    sim_tools_reply = sim_server.handle(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
    )
    sim_tool_schemas = {t["name"]: t for t in sim_tools_reply["result"]["tools"]}
    assert {"get_robot_info", "move_arm", "move_arms", "to_world"} <= set(sim_tool_schemas)
    sim_schemas_json = json.dumps(sim_tools_reply["result"]["tools"])
    assert "base_link" not in sim_schemas_json
    for name in ("get_robot_info", "move_arm", "move_arms", "to_world"):
        assert "world" in json.dumps(sim_tool_schemas[name])
    sim_info_reply = sim_server.handle(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "get_robot_info", "arguments": {}},
        }
    )
    sim_info = json.loads(sim_info_reply["result"]["content"][0]["text"])
    assert sim_info["backend"] == "embodichain"
    assert sim_info["allow_motion"] is True
    assert sim_info["frame"] == "world"
    for agent in (Ora("http://unused", "model"), Neso("http://unused", "model")):
        sim_prompt = agent.prompt(sim_tools)
        assert host_prompt.HOST_SAFETY_RULES not in sim_prompt
        assert host_prompt.HOST_READ_ONLY_NOTE not in sim_prompt


def test_mcp_cli_enables_motion_for_simulation(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from alohamini.agents import cli as agents_cli
    from alohamini.agents import mcp_server
    from alohamini.perception.projection import CameraView

    sim_view = CameraView(np.zeros((8, 12, 3), np.uint8), None, None, None)
    sim_backend = SimpleNamespace(
        instruction="reach",
        describe=lambda: "AlohaMini2 Pro simulation.",
        action_contract=lambda: {"robot_model": "alohamini2pro", "frame": "world"},
        state=lambda: {"step": 0},
        cameras=lambda: {"head": sim_view},
        goto=lambda *a, **kw: {},
        gripper=lambda *a, **kw: {},
        home=lambda *a, **kw: {},
        wait=lambda *a, **kw: {},
    )
    captured = {}

    def fake_serve(server):
        captured["backend_name"] = server.backend_name
        captured["allow_motion"] = server.allow_motion
        return 0

    monkeypatch.setattr(agents_cli, "_backend", lambda args: nullcontext(sim_backend))
    monkeypatch.setattr(mcp_server, "serve_stdio", fake_serve)
    args = SimpleNamespace(
        backend="embodichain",
        allow_motion=False,
        sam3_url=None,
        skills=None,
        robot_model=None,
        device="auto",
        task="reach",
        max_calls=100,
    )
    assert agents_cli._mcp(args) == 0
    assert captured == {"backend_name": "embodichain", "allow_motion": True}


def test_camera_binding(fake, config):
    info = dict(
        image_width=12,
        image_height=8,
        camera_name="forward",
        frame_id="forward_camera_optical",
        distortion_model="plumb_bob",
        distortion_coefficients=dict(data=[0.1, 0, 0, 0, 0]),
        camera_matrix=dict(data=[12, 0, 6, 0, 12, 4, 0, 0, 1]),
        rectification_matrix=dict(data=np.eye(3).ravel().tolist()),
        projection_matrix=dict(data=[0] * 12),
    )
    ext = dict(
        status="accepted_test",
        camera_name="forward",
        mount_link="base_link",
        optical_frame=info["frame_id"],
        T_mount_link_from_camera_optical=dict(xyz_m=[0.1, 0.2, 0.3], quaternion_xyzw=[0, 0, 0, 1]),
    )
    (config.parent / "info.yaml").write_text(yaml.safe_dump(info))
    (config.parent / "ext.yaml").write_text(yaml.safe_dump(ext))
    cfg = yaml.safe_load(config.read_text())
    cfg["cameras"] = {"forward": {"intrinsics": "info.yaml", "extrinsics": "ext.yaml"}}
    config.write_text(yaml.safe_dump(cfg))
    with backend(config) as robot:
        view = robot.cameras()["head"]
        assert view.K[0, 0] == 12 and view.depth is None
        np.testing.assert_allclose(view.world_from_camera[:3, 3], [0.1, 0.2, 0.3])
    ext["status"] = "candidate"
    (config.parent / "ext.yaml").write_text(yaml.safe_dump(ext))
    with pytest.raises(ValueError, match="non-accepted"):
        backend(config)


def test_rgbd_session_and_alignment(fake, monkeypatch):
    lens = Intrinsics(12, 8, 12, 12, 6, 4, "none", (0,) * 5)
    calibration = Calibration("S1", 0.001, lens, lens, tuple(np.eye(3).ravel().tolist()), (0, 0, 0))
    depth = DepthFrame(calibration, np.full((8, 12), 700, "<u2").tobytes(), "test", 1, 1)

    def packet(session, age):
        snap = JpegSnapshot(fake.clock.now - age, jpeg([10, 25, 240]), 12, 8, depth)
        return encode_camera_stream_message(
            "forward_d435i", snap, 1, host_session_id=session, rgbd=True
        )

    # Ignore the queued capture preceding the feedback sample before checking sequence.
    packets = iter([("session", 0.001), ("session", 0), ("other", 0)])
    monkeypatch.setattr(_cameras, "default_camera_transform", lambda *a, **kwargs: np.eye(4))
    with patch("zmq.Context") as context, backend(camera="forward_d435i") as robot:
        socket = context.return_value.__enter__.return_value.socket.return_value
        sub = socket.__enter__.return_value
        sub.connect.assert_called_once_with("tcp://fake:5557")
        sub.subscribe.assert_called_once_with(b"rgbd/forward_d435i")
        sub.recv_multipart.side_effect = lambda: packet(*next(packets))
        view = robot.cameras()["head"]
        assert sub.recv_multipart.call_count == 2
        assert view.rgb[0, 0, 0] > 220 and view.K[0, 0] == 12
        np.testing.assert_allclose(view.depth, 0.7, atol=1e-6)
        with pytest.raises(RuntimeError, match="session"):
            robot.cameras()
    assert not fake.connected


def test_one_tick_lift_and_gripper_boundary_jitter_allows_backend_and_cameras(fake, config):
    import math

    # Reproduces real-robot homing jitter: tick 1301 -> 1302 yields -131/4096 mm.
    one_tick_mm = -131.0 / 4096.0
    fake.data["lift_axis.height_mm"] = one_tick_mm
    ticks = dict(fake.data["_robot_metadata"]["reference_calibration"]["reference_ticks"])
    # Closed right gripper (direction -1) bounced one encoder tick past closed_rad=0.32.
    ticks["arm_right_gripper"] = (ticks["arm_right_gripper"] - 1) % 4096
    fake.data["_motor_feedback"] = {
        "version": 1,
        "motors": {k: {"position_raw": v} for k, v in ticks.items()},
    }
    with backend() as robot:
        state = robot.state()
        assert state["lift_m"] == pytest.approx(one_tick_mm / 1000.0)
        assert state["right"]["gripper_rad"] > 0.32
        view = robot.cameras()["head"]
        assert view.rgb.shape == (8, 12, 3)

    # A closed gripper resting 1 tick past closed_rad and an arm joint +0.5 deg past
    # its limit can still move inward without failing tick-0 target encoding.
    with backend(config, motion=True) as robot:
        moved = robot.gripper("right", 0.5)
        assert moved["opening"] == pytest.approx(0.5, abs=0.01)
        encoder = robot.space.encoders["right_wrist_flex"]
        over_pos = robot.spec.joints["right_wrist_flex"].lower - math.radians(0.5)
        over_tick = round(
            encoder.reference_tick
            + encoder.direction * (over_pos - encoder.reference_position_rad) * 4096 / math.tau
        ) % 4096
        fake.data["_motor_feedback"]["motors"]["arm_right_wrist_flex"]["position_raw"] = over_tick
        q = robot._feedback(robot.client.refresh())
        assert q["right_wrist_flex"] < robot.spec.joints["right_wrist_flex"].lower
        escaped = robot._move(q, {"right_wrist_flex": 0.0})
        wrist_idx = robot.chains["right"].joint_names.index("right_wrist_flex")
        assert escaped["right"]["joints"][wrist_idx] == pytest.approx(0.0, abs=0.02)

    # Genuine overrun beyond feedback tolerance remains rejected for motion and IK,
    # while read-only camera inspection stays available.
    fake.data["lift_axis.height_mm"] = -2.0
    with pytest.raises(RuntimeError, match="vertical_move"), backend(config, motion=True):
        pass
    with backend() as robot:
        assert robot.cameras()["head"].rgb.shape == (8, 12, 3)
        state = robot.state()
        assert state["left"]["xyz"] is None
        assert "vertical_move" in state["feedback_warning"]
        with pytest.raises(RuntimeError, match="vertical_move"):
            robot.goto("left", TARGET, dry_run=True)


def test_readonly_cameras_open_despite_out_of_range_joint_or_raw_warning(
    fake, config, monkeypatch
):
    import math

    lens = Intrinsics(12, 8, 12, 12, 6, 4, "none", (0,) * 5)
    calibration = Calibration(
        "S1", 0.001, lens, lens, tuple(np.eye(3).ravel().tolist()), (0, 0, 0)
    )
    depth = DepthFrame(calibration, np.full((8, 12), 700, "<u2").tobytes(), "test", 1, 1)

    def rgbd_packet():
        snap = JpegSnapshot(fake.clock.now, jpeg([10, 25, 240]), 12, 8, depth)
        return encode_camera_stream_message(
            "forward_d435i", snap, 1, host_session_id="session", rgbd=True
        )

    ticks = dict(fake.data["_robot_metadata"]["reference_calibration"]["reference_ticks"])
    fake.data["_motor_feedback"] = {
        "version": 1,
        "motors": {k: {"position_raw": v} for k, v in ticks.items()},
    }
    monkeypatch.setattr(_cameras, "default_camera_transform", lambda *a, **kwargs: np.eye(4))

    # Case 1: non-fatal raw motor warning (e.g. packet_error=1) allows read-only RGB-D cameras.
    fake.data["_motor_feedback"]["motors"]["arm_left_shoulder_pan"]["packet_error"] = 1
    with patch("zmq.Context") as context, backend(camera="forward_d435i") as robot:
        sub = context.return_value.__enter__.return_value.socket.return_value.__enter__.return_value
        sub.connect.assert_called_once_with("tcp://fake:5557")
        sub.recv_multipart.side_effect = rgbd_packet
        view = robot.cameras()["head"]
        assert view.rgb.shape == (8, 12, 3)
        np.testing.assert_allclose(view.depth, 0.7, atol=1e-6)
        state = robot.state()
        assert state["read_only"] is True
        assert state["left"]["xyz"] is None
        assert "raw feedback" in state["feedback_warning"]
        with pytest.raises(RuntimeError, match="raw feedback"):
            robot.goto("left", TARGET, dry_run=True)
    assert not fake.connected and not fake.sent
    with pytest.raises(RuntimeError, match="raw feedback"), backend(config, motion=True):
        pass

    # Case 2: arm joint far outside model limits still allows read-only RGB cameras.
    fake.connected = False
    fake.data["_motor_feedback"]["motors"]["arm_left_shoulder_pan"]["packet_error"] = 0
    with backend() as probe:
        encoder = probe.space.encoders["right_wrist_flex"]
        over_pos = probe.spec.joints["right_wrist_flex"].lower - math.radians(15.0)
        over_tick = round(
            encoder.reference_tick
            + encoder.direction * (over_pos - encoder.reference_position_rad) * 4096 / math.tau
        ) % 4096
    fake.data["_motor_feedback"]["motors"]["arm_right_wrist_flex"]["position_raw"] = over_tick
    with backend() as robot:
        assert robot.cameras()["head"].rgb.shape == (8, 12, 3)
        state = robot.state()
        assert state["read_only"] is True
        assert state["right"]["xyz"] is None
        assert "right_wrist_flex" in state["feedback_warning"]
        with pytest.raises(RuntimeError, match="right_wrist_flex"):
            robot.goto("left", TARGET, dry_run=True)
    assert not fake.connected and not fake.sent
    with pytest.raises(RuntimeError, match="right_wrist_flex"), backend(config, motion=True):
        pass

    # Case 3: out-of-range raw encoder tick (e.g. negative) still allows read-only cameras.
    fake.connected = False
    fake.data["_motor_feedback"]["motors"]["arm_right_wrist_flex"]["position_raw"] = -5
    with backend() as robot:
        assert robot.cameras()["head"].rgb.shape == (8, 12, 3)
        state = robot.state()
        assert state["read_only"] is True
        assert state["right"]["xyz"] is None
        assert "raw feedback" in state["feedback_warning"]
        with pytest.raises(RuntimeError, match="raw feedback"):
            robot.goto("left", TARGET, dry_run=True)
    assert not fake.connected and not fake.sent
    with pytest.raises(RuntimeError, match="raw feedback"), backend(config, motion=True):
        pass
    assert not fake.sent


def test_host_backend_cameras_retries_transient_wifi_image_timeout(fake):
    from alohamini.errors import ResponseTimeoutError

    attempts = {"refresh": 0, "read": 0}
    real_refresh = fake.refresh
    started_at = [0.0]

    def flaky_refresh(**kwargs):
        if kwargs.get("include_images"):
            attempts["refresh"] += 1
            started_at[0] = fake.clock.now
            fake.clock.sleep(0.25)
            raise ResponseTimeoutError("slow first image poll")
        return real_refresh(**kwargs)

    def followup_read(**kwargs):
        if kwargs.get("include_images"):
            attempts["read"] += 1
            fake.clock.sleep(0.15)
            snap = real_refresh(**kwargs)
            # Simulate a 400ms Wi-Fi JPEG reply whose request_started_s preceded the first poll.
            return HostSnapshot(snap.payload, snap.images, started_at[0], fake.clock.now)
        return real_refresh(**kwargs)

    fake.refresh = flaky_refresh
    fake.read = followup_read
    with backend(motion=True) as robot:
        views = robot.cameras()
    assert views["head"].rgb.shape == (8, 12, 3)
    assert attempts == {"refresh": 1, "read": 1}


def test_host_backend_calibration_default_uses_workspace_then_bundled(fake, tmp_path, monkeypatch):
    from alohamini.calibration.camera_info import bundled_camera_calibration_dir

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    robot_default = host.Backend(
        "fake",
        MODEL,
        cameras={"head": "forward", "right_wrist": "wrist_right"},
        calibration="default",
    )
    assert robot_default.rgb["head"].info is not None
    assert robot_default.rgb["head"].info["status"] == "accepted_model_default"
    assert robot_default.rgb["head"].parent == "front_camera"
    assert robot_default.rgb["right_wrist"].info is not None
    assert robot_default.rgb["right_wrist"].parent == "right_camera"

    # Local workspace override takes precedence when both intrinsics and extrinsics exist.
    ws_cam = tmp_path / "calibration" / "cameras"
    (ws_cam / "intrinsics").mkdir(parents=True)
    (ws_cam / "extrinsics").mkdir(parents=True)
    bundled = bundled_camera_calibration_dir(MODEL)
    assert bundled is not None
    local_intr = yaml.safe_load((bundled / "intrinsics/forward.yaml").read_text())
    local_intr["status"] = "accepted_local_test"
    local_ext = yaml.safe_load((bundled / "extrinsics/forward.yaml").read_text())
    local_ext["status"] = "accepted_local_test"
    (ws_cam / "intrinsics/forward.yaml").write_text(yaml.safe_dump(local_intr))
    (ws_cam / "extrinsics/forward.yaml").write_text(yaml.safe_dump(local_ext))

    robot_override = host.Backend(
        "fake",
        MODEL,
        cameras={"head": "forward", "right_wrist": "wrist_right"},
        calibration="default",
    )
    assert robot_override.rgb["head"].info["status"] == "accepted_local_test"
    assert robot_override.rgb["right_wrist"].info["status"] == "accepted_model_default"

    # Half-populated local workspace fails fast rather than mixing local and bundled files.
    (ws_cam / "extrinsics/forward.yaml").unlink()
    with pytest.raises(ValueError, match="incomplete local calibration"):
        host.Backend("fake", MODEL, cameras={"head": "forward"}, calibration="default")

    # Cross-model workspace extrinsic must fail fast under calibration="default".
    wrong_ext = dict(local_ext, robot_model="alohamini2edu")
    (ws_cam / "extrinsics/forward.yaml").write_text(yaml.safe_dump(wrong_ext))
    with pytest.raises(ValueError, match="robot_model"):
        host.Backend("fake", MODEL, cameras={"head": "forward"}, calibration="default")
    (ws_cam / "intrinsics/forward.yaml").unlink()
    (ws_cam / "extrinsics/forward.yaml").unlink()

    # Under calibration="default", forward_d435i stays unbound for serial-first RealSense lookup.
    robot_rgbd = host.Backend(
        "fake",
        MODEL,
        cameras={"head": "forward_d435i", "right_wrist": "wrist_right"},
        calibration="default",
    )
    assert robot_rgbd.depth is not None and robot_rgbd.depth.pose is None
    assert robot_rgbd.rgb["right_wrist"].info["status"] == "accepted_model_default"

    # End-to-end Backend.cameras() works with 640x480 Host frames using bundled calibration.
    fake.data["_robot_metadata"]["cameras"] = ["forward", "wrist_right"]
    frame_640 = cv2.imencode(".jpg", np.full((480, 640, 3), 120, np.uint8))[1].tobytes()
    orig_refresh = fake.refresh

    def refresh_640(**kwargs):
        snap = orig_refresh(**kwargs)
        now = snap.payload["_host_timing"]["state_sample_finished_monotonic_s"]
        snap.payload["_host_timing"]["camera_capture_monotonic_s"] = {
            "forward": now,
            "wrist_right": now,
        }
        imgs = (
            {"forward": frame_640, "wrist_right": frame_640}
            if kwargs.get("include_images")
            else {}
        )
        return HostSnapshot(snap.payload, imgs, snap.request_started_s, snap.received_s)

    fake.refresh = refresh_640
    fake.read = refresh_640
    with robot_default:
        views = robot_default.cameras()
    assert views["head"].rgb.shape == (480, 640, 3)
    assert views["head"].K is not None and views["head"].world_from_camera is not None
    assert views["right_wrist"].rgb.shape == (480, 640, 3)
    assert (
        views["right_wrist"].K is not None and views["right_wrist"].world_from_camera is not None
    )

    # A literal file path "./default" must NOT trigger the "default" preset.
    parsed = cli._parser().parse_args(
        ["mcp", "--backend", "host", "--host", "fake", "--calibration", "./default"]
    )
    assert parsed.calibration == "./default" and parsed.calibration != "default"

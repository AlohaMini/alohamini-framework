"""Fast-RUA RPCs using the official proxy and CPU-only robot feedback."""

from types import SimpleNamespace

import numpy as np
import pytest

from alohamini.agents import cells
from alohamini.agents.tools import RobotTools
from alohamini.agents.types import tcp_rotation


class Backend:
    control_fps = 30
    supports_path_options = True

    def __init__(self):
        self.actions = []
        self.lag = 0
        self.drop = False
        self.home()

    def state(self):
        return dict(self.arms, step=len(self.actions), step_limit=2400)

    def home(self, arm="both"):
        self.arms = {
            side: dict(
                xyz=[0.25, y, 0.93],
                rotation=tcp_rotation(60, -90, 180),
                opening=1.0,
                width_m=0.08,
                holding=False,
                joints=[0.0] * 6,
            )
            for side, y in (("left", 0.1), ("right", -0.1))
        }
        return {"steps": 3}

    def goto(self, arm, xyz, *, pitch, yaw, roll, dry_run, **options):
        if pitch == 20:
            if not dry_run:
                raise cells.NotExecuted("Refused")
            return dict(
                reachable=False,
                reason="Unreachable at TCP [0.347, -0.2199, 0.877] m",
                reachable_alternative=dict(xyz=xyz, pitch=60, yaw=-90, roll=180),
            )
        if dry_run:
            return dict(reachable=True, steps=5, path="line")
        self.actions.append((arm, xyz, pitch, yaw, roll, options))
        self.arms[arm] = dict(
            self.arms[arm],
            xyz=np.add(xyz, [0, 0, self.lag]),
            rotation=tcp_rotation(pitch, yaw, roll),
        )
        if options.get("grip") is not None:
            self.arms[arm]["opening"] = options["grip"]
        if not options.get("contact"):
            if self.drop:
                raise cells.Dropped("Lost grip")
            if self.lag > 0.025:
                raise cells.Blocked("Stopped")
        return dict(self.arms[arm], executed=True, steps=5, path="line", dropped=self.drop)

    def gripper(self, arm, opening):
        self.arms[arm].update(opening=opening, width_m=0.02 + opening * 0.06, holding=opening == 0)
        return dict(self.arms[arm], steps=4)

    def wait(self, n):
        self.actions.extend(["wait"] * n)


@pytest.fixture
def api():
    pytest.importorskip("rua_harness")
    from rua_harness.benches.robotwin.proxy import Robot
    from rua_harness.robot import proxy, results

    from alohamini.agents.fast_rua.motion import Motion

    def connect(backend):
        motion = Motion(RobotTools(backend, None, "Move the block"))
        return motion, Robot(motion.dispatch)

    return SimpleNamespace(connect=connect, proxy=proxy, results=results)


def test_dual_arm_frames_and_relative_commands(api):
    backend = Backend()
    motion, robot = api.connect(backend)
    assert isinstance(robot.task, api.results.TaskInfo)
    assert robot.task.point == "TCP"
    assert robot.task.start["left"] == ((-0.1, 0.25, 0.93), (60, 0, 0))
    assert isinstance(robot.state(), api.results.Status)
    assert robot.state().right.at == (0.1, 0.25, 0.93)
    hand = motion.hands()["left"]
    np.testing.assert_allclose(hand()[:3, 0], [0, 0.5, -np.sqrt(3) / 2], atol=1e-9)
    first = robot.goto("left", [-0.165, 0.195, 0.89], pitch=60, yaw=25, roll=-12, gentle=True)
    assert isinstance(first, api.results.Move) and first.ok
    assert first.at == first.target == (-0.165, 0.195, 0.89)
    assert first.angles == (60, 25, -12)
    assert backend.actions[-1][1:5] == ([0.195, 0.165, 0.89], 60, -65, 168)
    assert backend.actions[-1][5]["gentle"]
    moved = robot.goto("left", by=[0.02, -0.01, -0.05])
    assert moved.target == (-0.145, 0.185, 0.84)
    assert moved.angles == first.angles
    np.testing.assert_allclose(hand()[:3, 3], moved.at)
    assert robot.task.start["left"][0] != moved.at
    assert robot.state().left.home_dist_m > 0.1
    waited = robot.wait(4)
    assert isinstance(waited, api.results.Waited)
    assert waited.steps == 4 and waited.step_s == pytest.approx(1 / 30)
    homed = robot.home()
    assert isinstance(homed, api.results.Homing) and homed.ok
    assert robot.goto("left", by=[0, 0, 0.01]).target_angles == (60, 0, 0)
    with pytest.raises(TypeError, match="grasp_width_m"):
        motion.dispatch("goto", ("left",), {"grasp_width_m": 0.02})
    with pytest.raises(api.proxy.RobotError):
        motion.dispatch("hands", (), {})


def test_pad_midpoint_follows_the_requested_opening(api):
    sim = pytest.importorskip("alohamini_embodichain.agent")
    import torch

    backend = Backend()
    native = sim.Backend("push")
    backend.grasp_offset = native.grasp_offset
    motion, robot = api.connect(backend)
    assert robot.task.point == "grasp point"
    for opening in (0, 1, 0.4):
        move = robot.goto("left", [-0.165, 0.195, 0.89], pitch=90, yaw=0, roll=0, grip=opening)
        width = np.interp(opening, [0, 1], native.gap_limits_m)
        expected = [0.194, 0.165 + width / 2 - 0.006, 0.88]
        np.testing.assert_allclose(backend.actions[-1][1], expected, atol=1e-9)
        assert move.ok and move.at == move.target
        np.testing.assert_allclose(motion.hands()["left"]()[:3, 3], move.target)
        assert robot.state().left.at == move.target
        assert backend.actions[-1][5]["_pivot_offset"] == pytest.approx(
            native.grasp_offset("left", opening)
        )
    # The measured gap when fully open is not a valid object width for a scripted grasp.
    controller = sim.Manipulation(SimpleNamespace(drive=torch.zeros(1, 1), indices=[0]))
    with pytest.raises(ValueError, match="Object width"):
        controller.pick_place(
            "left",
            "block",
            [0.0] * 3,
            [0.0] * 3,
            width_m=native.gap_limits_m[1],
            clearance_z=0.9,
        )


def test_reach_uses_scored_tcp_at_any_opening(api):
    sim = pytest.importorskip("alohamini_embodichain.agent")
    backend = sim.Backend("reach")
    arm = Backend()
    backend.state, backend.goto = arm.state, arm.goto
    motion, robot = api.connect(backend)
    assert robot.task.point == "TCP"
    assert robot.task.start["right"][0] == (0.1, 0.25, 0.93)
    for grip, pitch in [(0.0, 90), (1.0, 60)]:
        result = robot.goto("right", (0.14, 0.32, 0.88), pitch=pitch, grip=grip)
        assert result.at == result.target == robot.state().right.at
        np.testing.assert_allclose(arm.actions[-1][1], (0.32, -0.14, 0.88))
        assert "_pivot_offset" not in arm.actions[-1][5]


def test_alternative_from_simulator_is_in_the_same_grasp_frame(api):
    sim = pytest.importorskip("alohamini_embodichain.agent")
    backend = sim.Backend("push")
    backend.state = Backend().state
    expected = np.array([0.342, 0.165, 0.88])
    offset = backend.grasp_offset("left", 0.4)

    def plan(arm, xyz, rotation, **kwargs):
        np.testing.assert_allclose(xyz + rotation @ offset, expected, atol=1e-12)
        if np.allclose(rotation, tcp_rotation(75, -90, 180)):
            raise ValueError("No solution")
        return "line", [0], [[0]]

    backend.motion = SimpleNamespace(plan_tcp=plan)
    _, robot = api.connect(backend)
    point = (-0.165, 0.342, 0.88)
    failed = robot.goto("left", point, pitch=75, grip=0.4, dry_run=True)
    assert failed.alternatives == [f"{point} pitch 60 yaw 0 roll 0"]
    assert robot.goto("left", point, pitch=60, grip=0.4, dry_run=True).ok


def test_refused_dry_run_and_real_move_preserve_pose_and_angles(api):
    backend = Backend()
    _, robot = api.connect(backend)
    dry = robot.goto("left", pitch=65, dry_run=True)
    assert dry.ok and dry.dry_run and not dry.moved and dry.steps == 5
    failed = robot.goto("left", pitch=20, dry_run=True)
    assert not failed.reached and not failed.moved
    assert failed.notes == ["Unreachable"]
    assert "at TCP" not in str(failed)
    assert "of None" not in str(robot.state())
    assert failed.alternatives == ["(-0.1, 0.25, 0.93) pitch 60 yaw 0 roll 0"]
    with pytest.raises(api.proxy.NotExecuted, match="reachable instead"):
        robot.goto("left", pitch=20)
    assert not backend.actions
    assert robot.goto("left", by=[0, 0, 0.01]).target_angles == (60, 0, 0)


def test_contact_drop_and_open_finger_obstruction(api):
    backend = Backend()
    _, robot = api.connect(backend)
    backend.lag = 0.015
    assert robot.goto("left", by=[0, 0, -0.03]).blocked
    with pytest.raises(api.proxy.Blocked, match="NOT closed"):
        robot.gripper("left", "close")
    assert robot.state().left.gripper == 1
    grip = robot.gripper("left", "close")
    assert isinstance(grip, api.results.Grip) and grip.holding and grip.width_m == 0.02
    assert robot.state().left.holding
    backend.lag = 0.03
    with pytest.raises(api.proxy.Blocked, match="BLOCKED"):
        robot.goto("left", by=[0, 0, -0.04])
    assert robot.goto("left", by=[0, 0, -0.04], contact=True).blocked
    backend.lag, backend.drop = 0, True
    with pytest.raises(api.proxy.Dropped):
        robot.goto("left", by=[0, 0, 0.04])
    assert robot.goto("left", by=[0, 0, 0.04], contact=True).dropped


@pytest.fixture
def host_client(monkeypatch):
    from tests.agents import test_host

    client = test_host.FakeClient()
    monkeypatch.setattr(test_host.host, "HostClient", lambda *args, **kwargs: client)
    monkeypatch.setattr(test_host.host.time, "monotonic", lambda: client.clock.now)
    return test_host, client


def test_host_keeps_reference_axes_and_read_only_mode(api, host_client):
    test_host, client = host_client
    with test_host.backend() as backend:
        _, robot = api.connect(backend)
        assert robot.task.point == "TCP"
        for side in ("left", "right"):
            assert robot.state()[side].angles == pytest.approx((0, 0, 0), abs=0.1)
        assert robot.state().left.at == pytest.approx((-0.1903, 0.5177, 0.7952), abs=0.002)
        target = [-0.19, 0.33, 0.55]
        assert robot.goto("left", target, pitch=90, yaw=-90, roll=0, dry_run=True).ok
        with pytest.raises(PermissionError, match="read-only"):
            robot.goto("left", target, pitch=90, yaw=-90, roll=0)
    assert not client.connected and not client.sent


def test_uncalibrated_host_has_no_fabricated_arm_poses(api, host_client):
    test_host, client = host_client
    client.data = test_host.replay_snapshot("alohamini1").payload
    client.data["lift_axis.reference_sequence"] = 1
    with test_host.host.Backend("fake", "alohamini1", cameras={"head": "forward"}) as backend:
        motion, robot = api.connect(backend)
        assert robot.task.point == "TCP"
        assert robot.state().arms == robot.task.start == motion.hands() == {}
        with pytest.raises(api.proxy.NotExecuted, match="calibrated"):
            robot.goto("right", [0, 0.1, 0.1])
    assert not client.connected and not client.sent


def test_session_preserves_proxy_error_categories_and_dry_run_frames(api, tmp_path):
    from rua_harness.kernel.host import CallFailed

    from alohamini.agents.fast_rua.adapter import AlohaMiniSession
    from alohamini.agents.types import CameraView

    backend = Backend()
    backend.cameras = lambda: {"head": CameraView(np.zeros((16, 16, 3), np.uint8))}
    backend.action_contract = lambda: {}
    backend.verdict = lambda: {"success": False}
    session = AlohaMiniSession(
        backend, dict(bench="embodichain", task="reach", seed=0, instruction="Reach the block")
    )
    frames = []
    (tmp_path / "frames").mkdir()
    records = SimpleNamespace(dir=tmp_path, event=frames.append, state=lambda event: None)
    session.open(SimpleNamespace(sam3_url=None), records, None)
    try:
        status = session.dispatch("state", (), {})
        assert isinstance(status, api.results.Status)
        assert not str(status).startswith("\n")
        dry = session.dispatch("goto", ("left",), {"pitch": 20, "dry_run": True})
        assert not dry.ok and len(frames) == 1
        assert dry.steps_left == status.steps_left == 2400
        with pytest.raises(CallFailed) as error:
            session.dispatch("goto", ("left",), {"pitch": 20})
        assert error.value.kind == "NotExecuted"
        assert "pitch 60 yaw 0 roll 0" in error.value.text
        assert session.remaining == 197
        assert len(frames) == 1
        backend.lag = 0.035
        with pytest.raises(CallFailed) as error:
            session.dispatch("goto", ("left",), {"pitch": 60})
        assert error.value.kind == "Blocked"
        assert len(frames) == 2 and session.step == 1
        assert session.scene.views()["head"].step == 1
        backend.verdict = lambda: {"success": True}
        waited = session.dispatch("wait", (1,), {})
        assert waited.steps_left == 2398
        assert session.over_text() == (
            "The episode is over: the environment reports SUCCESS: the task is complete."
        )
    finally:
        session.close()

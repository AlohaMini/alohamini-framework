from types import SimpleNamespace

import numpy as np
import pytest
import torch
from alohamini_embodichain.manipulation import Manipulation
from alohamini_embodichain.runtime import FPS, SETTLING_FRAMES


def test_bimanual_targets_share_each_tick_and_reject_a_wrist_wrap(monkeypatch):
    world = SimpleNamespace(
        drive=torch.zeros(1, 2), indices=[0, 1], velocity_limits=np.array([4.2, 1.0])
    )
    motion = Manipulation(world)
    samples = []
    goals = {"left": ([0], np.array([0.3])), "right": ([1], np.array([-0.6]))}
    monkeypatch.setattr(motion, "_solve", lambda side, *_: goals[side])
    monkeypatch.setattr(motion, "_tick", lambda: samples.append(motion.target.copy()))
    poses = {side: (None, None) for side in goals}
    motion.move_arms(poses, 0.5)
    path = np.array(samples)
    np.testing.assert_allclose(path[:, 1], -2 * path[:, 0])
    np.testing.assert_allclose(path[-1], [0.3, -0.6])
    assert np.max(np.abs(np.diff(path[:, 1]))) * FPS <= 1
    goals["right"] = ([1], np.array([np.pi]))
    with pytest.raises(ValueError, match="change IK branch"):
        motion.move_arms(poses, 0.5)
    np.testing.assert_allclose(motion.target, samples[-1])
    endpoint = np.float32(np.deg2rad(2))
    world.acceleration_limits = np.array([1.0, 2.0])
    samples.clear()
    motion._ramp([0], np.array([endpoint]), 0.5)
    assert motion.target[0] == endpoint
    assert np.max(abs(np.diff(np.array(samples)[:, 0], n=2))) * FPS**2 <= 1.0


def test_line_clock_does_not_round_each_waypoint_independently(monkeypatch):
    world = SimpleNamespace(drive=torch.zeros(1, 1), indices=[0], link_pose=lambda name: np.eye(4))
    motion = Manipulation(world)
    monkeypatch.setattr(
        motion, "_solve", lambda side, tip, rotation, **kwargs: ([0], np.array([tip[0]]))
    )
    # Fifteen segments share 36 ticks at 30 Hz. Joint speed limits are not active.
    _, _, path = motion.plan_tcp(
        "right", np.array([0.149, 0, 0]), np.eye(3), path="line", gentle=False, grip=None
    )
    assert path.shape == (36, 1)
    assert path[-1, 0] == pytest.approx(0.149)
    assert np.max(np.diff(path[:, 0])) <= 2 / 30


def test_return_verifies_both_arms_and_grippers_throughout_the_settling_window(monkeypatch):
    names = [
        "right_gripper",
        "left_wrist_flex",
        "vertical_move",
        "right_wrist_flex",
        "left_gripper",
    ]
    parts = {f"{s}_arm": [f"{s}_wrist_flex"] for s in ("left", "right")}
    parts.update({f"{s}_eef": [f"{s}_gripper"] for s in ("left", "right")})
    start = torch.tensor([[0.27, 1.26, 0.29, 1.27, 0.30]])
    world = SimpleNamespace(
        names=names,
        drive=start,
        indices=list(range(5)),
        robot=SimpleNamespace(cfg=SimpleNamespace(control_parts=parts)),
    )
    motion = Manipulation(world)
    motion.target[:] = [-0.75, 0.4, 0.20, 0.2, -0.75]
    monkeypatch.setattr(motion, "_tick", lambda: None)
    goal = start[0].numpy()
    for index in (0, 1, 3, 4):
        stuck = goal.copy()
        stuck[index] += 0.1
        world.joints = iter([goal] * (SETTLING_FRAMES - 1) + [stuck]).__next__
        outcome = motion.return_to_start()
        assert not outcome["reached"] and outcome["worst_joint"] == names[index]
    world.joints = lambda: goal
    assert motion.return_to_start()["reached"]
    np.testing.assert_allclose(motion.target, [0.27, 1.26, 0.20, 1.27, 0.30])


def test_dropped_object_is_not_chased_down_after_an_observed_lift(monkeypatch):
    pose = torch.eye(4)[None]
    pose[0, :3, 3] = torch.tensor([0.16, 0.10, 0.75])
    body = SimpleNamespace(get_local_pose=lambda **kwargs: pose)
    commands = []
    world = SimpleNamespace(
        objects={"piece": body},
        drive=torch.zeros(1, 2),
        indices=[0, 1],
        names=["left_shoulder_pan", "left_gripper"],
        joints=lambda: commands[-1] if commands else np.zeros(2),
        rgb=lambda: len(commands),
        command=lambda targets: commands.append(targets.copy()),
        sim=SimpleNamespace(update=lambda **kw: None),
    )
    positions = []
    samples = []

    def solve(side, tip, rotation):
        positions.append(tip.copy())
        # The object was raised successfully, then slipped during horizontal transport.
        if len(positions) == 3:
            pose[0, 2, 3] += 0.065
        elif len(positions) == 4:
            pose[0, 2, 3] -= 0.065
        return [0], tip[:1]

    motion = Manipulation(world, capture=lambda q, a, frame: samples.append((q, a, frame)))
    monkeypatch.setattr(motion, "_solve", solve)
    result = motion.pick_place(
        "left",
        "piece",
        [0.16, 0.10, 0.78],
        [0.28, 0.11, 0.782],
        width_m=0.024,
        clearance_z=0.85,
        yaw=np.pi / 2,
    )
    assert result["lifted_m"] > 0.06
    assert not result["carried"]
    assert result["release_error_xy_m"] is None
    assert len(positions) == 4 and commands[-1][1] == -0.75
    assert len(samples) == motion.frames
    np.testing.assert_array_equal([s[2] for s in samples], np.arange(motion.frames))
    np.testing.assert_allclose([s[0] for s in samples[1:]], commands[:-1])
    np.testing.assert_allclose([s[1] for s in samples], commands)

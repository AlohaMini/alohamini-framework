import json
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from alohamini_embodichain import agent, tangram, tasks
from alohamini_embodichain.manipulation import Manipulation
from alohamini_embodichain.runtime import BASE_XYZ
from alohamini_embodichain.tangram import FLOOR, TABLE_Z, Piece
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def test_layout_respects_board_frame_clearances_and_rotation_mix():
    np.testing.assert_allclose(tangram.BOARD_XY - BASE_XYZ[:2], [0.276, 0.011])
    counts = set()
    seen = set()
    radii = np.array([33, 35, 40])
    for seed in range(384):
        index, handles, offsets = tangram._layout(np.random.default_rng(seed))
        local = (handles - tangram.BOARD_XY) @ tangram.BOARD_ROTATION * 1000
        assert np.all(local[:, 0] > 95)
        assert np.all(np.linalg.norm(np.maximum(0, abs(local) - [117.5, 45]), axis=1) > radii)
        distances = np.linalg.norm(local - np.roll(local, 1, axis=0), axis=1)
        assert (distances > radii + np.roll(radii, 1)).all()
        template = tangram._layouts()[index]
        assert abs(local - template[:6].reshape(3, 2)).max() <= 12
        assert offsets[0] == 0 and abs(offsets[1]) <= 36 and abs(offsets[2]) <= 45
        counts.add(np.count_nonzero(offsets))
        seen.add(index)
    assert counts == {0, 1, 2} and len(seen) == 46
    a, b = (tangram._layout(np.random.default_rng(42)) for _ in range(2))
    np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_array_equal(a[2], b[2])


def test_alignment_uses_the_observed_pose_and_nearest_equivalent_slot():
    piece = _piece("part", 0)
    assert piece.alignment(np.eye(3)) == 0
    for goal, period, observed, turn in [(-82, 72, 10, -20), (98, 90, 73, 25)]:
        shaped = replace(piece, slot_yaw_deg=goal, symmetry_deg=period)
        pose = Rotation.from_euler("z", observed, degrees=True).as_matrix()
        assert np.rad2deg(shaped.alignment(pose)) == pytest.approx(turn)


def test_board_registration_and_handle_offsets_match_across_entry_points(
    tmp_path, monkeypatch, capsys
):
    import trimesh
    from alohamini_embodichain import cli, collection, print_assets, runtime

    # Four contours at slot height and an eccentric handle as in the pentagon print.
    def box(x, y, dx, dy, h):
        return trimesh.creation.box([dx, dy, h]).apply_translation([x, y, h / 2])

    board = trimesh.util.concatenate(
        [box(0, 0, 0.235, 0.090, 0.016)]
        + [box(x, 0, 0.06, 0.06, 0.016) for x in (-0.073, 0.002, 0.077)]
    )
    for name in ("circle", "pentagon", "square"):
        handle = box(0, 0.003 if name == "pentagon" else 0, 0.018, 0.018, 0.044).apply_translation(
            [0, 0, 0.013]
        )
        trimesh.util.concatenate([box(0, 0, 0.056, 0.056, 0.012), handle]).export(
            tmp_path / f"{name}.obj"
        )
    board.export(tmp_path / "board.obj")
    kit = print_assets.PrintKit(tmp_path, {})
    monkeypatch.setattr(print_assets, "load_kit", lambda *_: kit)
    args = ["tangram", "--seed", "42"]
    assert cli.main(["generate", *args]) == 0
    (description,) = json.loads(capsys.readouterr().out)
    assert description["board_yaw_deg"] == 90
    assert description["recipe"] == "alohamini_printed_three_slot_v5"
    np.testing.assert_allclose(
        [p["slot_xy_m"][0] for p in description["pieces"]], tangram.BOARD_XY[0]
    )
    index, handles, _ = tangram._layout(np.random.default_rng(42))
    assert description["layout_index"] == index
    piece = description["pieces"][1]
    turn = Rotation.from_euler("z", piece["start_yaw_deg"], degrees=True)
    np.testing.assert_allclose(
        piece["start_xy_m"] + turn.apply([0, 0.003, 0])[:2], handles[1], atol=1e-7
    )
    slots = (
        np.array([p["slot_xy_m"] for p in description["pieces"]]) - tangram.BOARD_XY
    ) @ tangram.BOARD_ROTATION
    np.testing.assert_allclose(slots[:, 0], [-0.073, 0.002, 0.077])
    assert agent.Backend("tangram", seed=42).scene.description() == description

    def check_scene(scene, **kwargs):
        assert scene.description() == description
        raise RuntimeError("scene checked")

    monkeypatch.setattr(runtime, "open_world", check_scene)
    monkeypatch.setattr(collection, "open_world", check_scene)
    for command in (
        ["demo", *args, "--headless"],
        ["collect", *args, "--output", str(tmp_path / "data")],
    ):
        with pytest.raises(RuntimeError, match="scene checked"):
            cli.main(command)


def _piece(uid, y):
    xy = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]], dtype=float)
    bottom = np.column_stack([0.028 * xy, np.zeros(4)])
    return Piece(
        uid=uid,
        initial_xy=(-0.12, y),
        handle=np.array([0.0, 0.0, 0.035]),
        width=0.025,
        flange=np.vstack([bottom, bottom + [0, 0, 0.012]]),
        bottom=bottom,
        slot_xy=np.array([0.0, y]),
        half_spaces=ConvexHull(0.030 * xy + [0, y]).equations,
    )


def test_centered_piece_must_fit_the_slot_in_angle_and_depth():
    piece = _piece("square", 0)
    pose = np.eye(4)
    pose[2, 3] = TABLE_Z + FLOOR
    overlap, height, _ = piece.measure_seat(pose)
    np.testing.assert_allclose([overlap, height], [-0.002, 0.0], atol=1e-9)

    pose[:3, :3] = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    overlap, _, _ = piece.measure_seat(pose)
    assert overlap > 0.009
    pose[:3, :3] = np.eye(3)
    pose[2, 3] = TABLE_Z + 0.016
    _, height, _ = piece.measure_seat(pose)
    assert height > 0.013


@pytest.fixture
def layout():
    pieces = [_piece(name, i * 0.1) for i, name in enumerate(("green", "orange", "purple"))]
    scene = SimpleNamespace(pieces=pieces, description=lambda: {"recipe": "test"})
    bodies = {}
    for piece in pieces:
        pose = torch.eye(4, dtype=torch.float64)
        pose[:3, 3] = torch.tensor([*piece.initial_xy, TABLE_Z])
        bodies[piece.uid] = SimpleNamespace(get_local_pose=Mock(return_value=pose[None]))
    joints = np.zeros(4)
    tcp = np.array([0.0, 0.0, 1.0])
    parts = {
        "left_arm": ["left_joint"],
        "left_eef": ["left_gripper"],
        "right_arm": ["right_joint"],
        "right_eef": ["right_gripper"],
    }
    world = SimpleNamespace(
        objects=bodies,
        robot=SimpleNamespace(cfg=SimpleNamespace(control_parts=parts)),
        names=["left_joint", "left_gripper", "right_joint", "right_gripper"],
        joints=joints.copy,
        drive=torch.zeros(1, 4),
        indices=list(range(4)),
        command=lambda target: None,
        sim=SimpleNamespace(update=lambda **_: None),
        tcp_xyz=lambda side: tcp,
        link_pose=lambda link: np.eye(4),
    )

    def feedback(uid, *, z=FLOOR, closed=False, distance=0.08, offset=0.0):
        pose = bodies[uid].get_local_pose(to_matrix=True)[0].numpy()
        pose[0, 3], pose[2, 3] = offset, TABLE_Z + z
        tcp[:] = pose[:3, 3] + [0, 0, 0.035 + distance]
        joints[1] = 0.0 if closed else -0.75

    return world, scene, feedback


def test_agent_requires_ordered_carry_release_withdrawal_and_home(layout, monkeypatch):
    world, scene, feedback = layout
    monkeypatch.setattr(agent, "make_scene", lambda *_: scene)
    monkeypatch.setattr(agent, "open_world", lambda *a, **kw: nullcontext(world))
    with pytest.raises(ValueError, match="tangram"):
        agent.Backend("unknown")
    with agent.Backend("tangram") as backend:
        assert set(backend.state()) == {"left", "right", "step"}
        assert "left gripper" in backend.instruction

        settling = tangram.SETTLING_FRAMES
        assert settling == 8
        assert "at least 8 ticks" in backend.describe()
        assert f"One tick is {1 / 30:g} s" in backend.describe()

        def sample(uid, ticks=1, **kwargs):
            feedback(uid, **kwargs)
            backend.wait(ticks)
            return backend.verdict()["metrics"]["placements"][uid]

        def carry(uid, height=0.05):
            return sample(uid, z=height, closed=True, distance=0.01)

        assert carry("orange") == "pending"
        assert sample("orange", settling) == "pending"
        assert carry("green", 0.02) == "pending"
        assert sample("green", settling) == "pending"
        assert carry("green") == "carried"
        assert sample("green", settling - 1, offset=0.0015) == "released"
        assert sample("green") == "released"  # Fits but moved over 1 mm.
        assert sample("green", settling - 1, distance=0.01) == "released"
        assert sample("green") == "placed"
        # Seating the next piece briefly rocks the first one in its recess.
        assert sample("green", z=0.00412, offset=0.00364) == "placed"
        assert sample("green") == "placed"
        for uid in ("orange", "purple"):
            assert carry(uid) == "carried"
            assert sample(uid, settling - 1) == "released"
            assert sample(uid) == "placed"
        assert not backend.verdict()["success"]
        sample("purple", settling, closed=True)
        assert backend.verdict()["success"]

        # The disturbed seat must settle again even after returning home.
        assert sample("green", z=0.00412, closed=True) == "placed"
        sample("green", settling - 1, closed=True)
        assert not backend.verdict()["success"]
        sample("green", closed=True)
        assert backend.verdict()["success"]

        # Pushing a disturbed piece back into its slot cannot replace a fresh lift.
        assert sample("green", offset=0.08) == "pending"
        assert sample("green", settling, closed=True) == "pending"
        assert not backend.verdict()["success"]
        assert carry("green") == "carried"
        assert sample("green", settling) == "placed"
        sample("green", settling, closed=True)
        assert backend.verdict()["success"]


def test_scripted_tangram_keeps_per_attempt_and_terminal_seat_checks(layout, monkeypatch):
    world, scene, feedback = layout

    def place(self, side, uid, *args, **kwargs):
        assert side == "left"
        feedback(uid)
        return {"carried": True, "lifted_m": 0.05}

    def home(self):
        feedback("green", offset=0.01)
        return {"reached": True}

    monkeypatch.setattr(Manipulation, "pick_place", place)
    monkeypatch.setattr(Manipulation, "return_to_start", home)
    report = tasks.rollout(world, scene, "tangram")
    assert report["mode"] == "physics" and report["recipe"] == "test"
    assert len(report["attempts"]) == 3 and all(p["success"] for p in report["attempts"])
    assert not report["final_seats"]["green"]["seated"]
    assert not report["success"]


def test_demonstration_replays_public_actions_tick_for_tick(layout, monkeypatch):
    from alohamini_embodichain import demonstrations
    from alohamini_embodichain.manipulation import grip_offset

    world, scene, feedback = layout
    for module in (agent, demonstrations):
        monkeypatch.setattr(module, "make_scene", lambda *_: scene)
        monkeypatch.setattr(module, "open_world", lambda *a, **kw: nullcontext(world))
    ticks = []
    tcp = np.zeros(3)
    world.tcp_xyz = lambda side: tcp
    world.command = lambda target: ticks.append(target.copy())
    world.joints = lambda: ticks[-1].copy()

    def solve(self, side, tip, rotation):
        # Model a no-slip grasp. The fixture places each handle in its own Y lane.
        tcp[:] = tip
        if self.target[1] > 0:
            piece = min(scene.pieces, key=lambda p: abs(p.initial_xy[1] - tip[1]))
            center = tip + rotation @ grip_offset(piece.width)
            feedback(piece.uid, z=center[2] - piece.handle[2] - TABLE_Z, offset=center[0])
        return [0], np.array([tip[0]])

    monkeypatch.setattr(Manipulation, "_solve", solve)
    cells = demonstrations.demonstration("tangram", 7)
    assert len(cells) == len(scene.pieces) + 1
    assert not any(piece.uid in cell for piece in scene.pieces for cell in cells)
    expected = np.stack(ticks)
    ticks.clear()
    for piece in scene.pieces:
        feedback(piece.uid, z=0, offset=piece.initial_xy[0])
    with agent.Backend("tangram", seed=7) as backend:
        for cell in cells:
            exec(cell, {"robot": backend, "__builtins__": {"dict": dict}})
        assert backend.verdict()["success"]
    np.testing.assert_array_equal(ticks, expected)


def test_failed_teacher_never_returns_partial_cells(layout, monkeypatch):
    from alohamini_embodichain import demonstrations

    world, scene, _ = layout
    monkeypatch.setattr(demonstrations, "make_scene", lambda *_: scene)
    monkeypatch.setattr(demonstrations, "open_world", lambda *_: nullcontext(world))
    with pytest.raises(ValueError, match="No demonstration"):
        demonstrations.demonstration("../push", 9)
    monkeypatch.setattr(Manipulation, "_solve", Mock(side_effect=ValueError("IK")))
    with pytest.raises(demonstrations.DemonstrationFailed, match="seed 9: IK"):
        demonstrations.demonstration("tangram", 9)
    monkeypatch.setattr(Manipulation, "_solve", lambda *_: ([0], np.array([0.1])))
    with pytest.raises(demonstrations.DemonstrationFailed, match="task check for seed 9"):
        demonstrations.demonstration("tangram", 9)

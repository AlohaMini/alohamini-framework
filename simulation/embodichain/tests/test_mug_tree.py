"""Tests for the active lift-axis mug-tree task in BlackStudioBooth."""

import json
import shutil
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch
import trimesh
from alohamini_embodichain import TASKS, agent, cli, collection, mug_tree
from alohamini_embodichain.cameras import MOUNTS
from alohamini_embodichain.coordinates import HostCoordinates
from alohamini_embodichain.print_assets import load_kit, prepare_assets
from alohamini_embodichain.runtime import MODEL, SETTLING_FRAMES, World


def test_bundled_mug_tree_assets_have_expected_dimensions_and_open_handle():
    assets = Path(mug_tree.__file__).with_name("assets") / "mug_tree"
    assert (assets / "README.md").is_file()
    tree = trimesh.load_mesh(assets / "mug_tree.obj", process=False)
    mug = trimesh.load_mesh(assets / "mug.obj", process=False)
    np.testing.assert_allclose(tree.extents, [0.150, 0.149934, 0.312], atol=0.001)
    np.testing.assert_allclose(tree.bounds[0, 2], 0.0, atol=1e-5)
    np.testing.assert_allclose(mug.extents, [0.12215, 0.082, 0.0955], atol=0.001)
    np.testing.assert_allclose(mug.bounds[0, 2], 0.0, atol=1e-5)

    parts = sorted((assets / "mug_collision").glob("part_*.obj"))
    assert len(parts) == 24
    # PhysX computes a convex hull per collision part; verify both cavities stay unobstructed.
    hulls = [trimesh.load_mesh(p, process=False).convex_hull for p in parts]
    for pt in ([0.056, 0.0, 0.046], [0.0, 0.0, 0.050]):
        assert not any(h.contains([pt])[0] for h in hulls)


def test_mug_tree_scene_uses_low_desk_active_lift_and_seeded_layout(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    assert "mug-tree" in TASKS
    scene = mug_tree.make_scene(None, seed=0, ordinal=0)
    desc = scene.description()
    assert desc["recipe"] == "alohamini_printed_mug_tree_v2"
    assert desc["table_z_m"] == mug_tree.MUG_TABLE_Z == 0.53
    assert desc["start_lift_m"] == mug_tree.START_LIFT_M == 0.30
    assert desc["initial_joint_positions"]["vertical_move"] == pytest.approx(0.30)
    assert desc["tree_yaw_deg"] == -90.0
    assert desc["environment"]["name"] == "BlackStudioBooth"
    assert len(desc["pegs_xyz_m"]) == 6
    assert len(desc["peg_segments_m"]) == 6
    assert len(desc["mugs"]) == 1
    assert desc["mugs"][0]["uid"] == "red_mug" and desc["mugs"][0]["color"] == "red"
    uids = {entity.uid for entity in scene.entities}
    assert {"table", "mug_tree", "red_mug"} <= uids
    tree_xy = np.asarray(desc["tree_xy_m"])
    mug_xy = np.asarray(desc["mugs"][0]["start_xy_m"])
    assert np.linalg.norm(mug_xy - tree_xy) > mug_tree.TREE_BASE_RADIUS + mug_tree.MUG_BODY_RADIUS

    assert cli.main(["generate", "mug-tree", "--seed", "7", "--episodes", "2"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert cli.main(["generate", "mug-tree", "--seed", "7", "--episodes", "2"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert first == second and len(first) == 2 and first[0]["mugs"] != first[1]["mugs"]

    backend = agent.Backend("mug-tree", seed=7)
    assert backend.table == mug_tree.MUG_TABLE_Z
    assert f"Table z={mug_tree.MUG_TABLE_Z} m" in backend.describe()
    assert backend.scene.description() == first[0]
    backend.enable_step_budget()
    assert backend.step_limit == 180 * 30


def test_mug_tree_kit_validation_requires_collision_hulls_and_dimensions(tmp_path):
    kit_dir = tmp_path / "mug-tree"
    kit_dir.mkdir()
    assets = Path(mug_tree.__file__).with_name("assets") / "mug_tree"
    shutil.copyfile(assets / "mug_tree.obj", kit_dir / "mug_tree.obj")
    shutil.copyfile(assets / "mug.obj", kit_dir / "mug.obj")
    (kit_dir / "kit.json").write_text(
        json.dumps(
            {
                "format": "alohamini-print-kit-v1",
                "task": "mug-tree",
                "source_sha256": {"mug_tree": "a", "mug": "b"},
            }
        )
    )
    # Missing CoACD collision hulls must fail fast rather than falling back to a solid convex hull.
    with pytest.raises(FileNotFoundError, match="mug_collision"):
        load_kit(tmp_path, "mug-tree")
    shutil.copytree(assets / "mug_collision", kit_dir / "mug_collision")
    assert load_kit(tmp_path, "mug-tree").directory == kit_dir

    with pytest.raises(ValueError, match="Supply both --mug-tree and --mug"):
        prepare_assets(tmp_path, mug_tree=tmp_path / "tree.3mf")


def _mock_mug_world(monkeypatch, scene):
    poses = {}
    actors = {}
    for idx, mug in enumerate(scene.mugs):
        actors[mug.uid] = np.array([[idx]])
        mat = np.eye(4)
        mat[:3, 3] = [*mug.initial_xy, scene.table_z]
        poses[mug.uid] = mat
    contacts = SimpleNamespace(held_ids={"left": set(), "right": set()}, update=lambda world: None)
    contacts.sensor = SimpleNamespace(get_actor_ids=actors.__getitem__)
    monkeypatch.setattr(mug_tree, "JawContacts", lambda world: contacts)
    monkeypatch.setattr(mug_tree, "_pose", lambda world, uid: poses[uid].copy())
    return contacts, poses


def _threaded_pose(peg):
    """Place a mug so `peg` (pointing along +-Y) passes cleanly through the handle loop."""
    mid = 0.5 * (peg.root_xyz + peg.tip_xyz)
    mat = np.eye(4)
    mat[:3, 3] = mid - mug_tree.MUG_HANDLE_LOCAL
    return mat


def test_mug_tree_score_blocks_impalement_shared_peg_unreleased_unsettled_and_teleport(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    scene = mug_tree.make_scene(None, seed=0, ordinal=0)
    mug = scene.mugs[0]
    peg = scene.pegs[mug_tree.TOP_LEFT_PEG_INDEX]
    contacts, poses = _mock_mug_world(monkeypatch, scene)
    score = mug_tree.MugTreeScore(None, scene)

    # 1. Resting on table fails.
    for _ in range(SETTLING_FRAMES):
        score.observe()
    assert not score.report({"reached": True})["success"]

    # 2. Teleported directly onto the peg without being carried fails.
    poses[mug.uid] = _threaded_pose(peg)
    for _ in range(SETTLING_FRAMES):
        score.observe()
    assert not score.report({"reached": True})["success"]
    assert not score.report({"reached": True})["mugs"][mug.uid]["carried"]

    # 3. Cup impaled onto peg through the hollow cup interior (x=0) fails even if carried.
    contacts.held_ids["left"] = {score.ids[mug.uid]}
    impaled = np.eye(4)
    impaled[:3, 3] = 0.5 * (peg.root_xyz + peg.tip_xyz) - np.array([0.0, 0.0, 0.05])
    poses[mug.uid] = impaled
    for _ in range(mug_tree._MIN_CARRY_FRAMES):
        score.observe()
    contacts.held_ids["left"].clear()
    for _ in range(SETTLING_FRAMES):
        score.observe()
    rep_impaled = score.report({"reached": True})
    assert rep_impaled["mugs"][mug.uid]["carried"]
    assert rep_impaled["mugs"][mug.uid]["peg_index"] is None
    assert not rep_impaled["success"]

    # 4. Threaded on peg while still held by gripper fails.
    contacts.held_ids["left"] = {score.ids[mug.uid]}
    poses[mug.uid] = _threaded_pose(peg)
    for _ in range(SETTLING_FRAMES):
        score.observe()
    assert not score.report({"reached": True})["mugs"][mug.uid]["released"]
    assert not score.report({"reached": True})["success"]

    # 5. Released and threaded, but swinging (>2 mm displacement) fails.
    contacts.held_ids["left"].clear()
    base_hang = _threaded_pose(peg)
    for i in range(SETTLING_FRAMES):
        shifted = base_hang.copy()
        shifted[0, 3] += 0.004 * (i % 2)
        poses[mug.uid] = shifted
        score.observe()
    assert not score.report({"reached": True})["mugs"][mug.uid]["settled"]
    assert not score.report({"reached": True})["success"]

    # 6. Released, threaded, settled, and returned home passes; failing return fails.
    poses[mug.uid] = base_hang
    for _ in range(SETTLING_FRAMES):
        score.observe()
    rep_ok = score.report({"reached": True})
    assert rep_ok["success"] and rep_ok["mugs"][mug.uid]["peg_index"] == mug_tree.TOP_LEFT_PEG_INDEX
    assert not score.report({"reached": False})["success"]

    # 7. Multi-mug distinct-peg enforcement: two mugs on the same peg fail; distinct pegs pass.
    second_mug = replace(mug, uid="blue_mug", color_name="blue", target_peg=4)
    dual_scene = replace(scene, mugs=(mug, second_mug))
    d_contacts, d_poses = _mock_mug_world(monkeypatch, dual_scene)
    d_score = mug_tree.MugTreeScore(None, dual_scene)
    d_contacts.held_ids["left"] = {d_score.ids[mug.uid]}
    d_contacts.held_ids["right"] = {d_score.ids[second_mug.uid]}
    d_poses[mug.uid] = _threaded_pose(peg)
    d_poses[second_mug.uid] = _threaded_pose(peg)
    for _ in range(mug_tree._MIN_CARRY_FRAMES):
        d_score.observe()
    d_contacts.held_ids["left"].clear()
    d_contacts.held_ids["right"].clear()
    for _ in range(SETTLING_FRAMES):
        d_score.observe()
    rep_same = d_score.report({"reached": True})
    assert not rep_same["distinct_pegs"] and not rep_same["success"]

    d_poses[second_mug.uid] = _threaded_pose(dual_scene.pegs[4])
    for _ in range(SETTLING_FRAMES):
        d_score.observe()
    rep_distinct = d_score.report({"reached": True})
    assert rep_distinct["distinct_pegs"] and rep_distinct["success"]


def test_dynamic_lift_host_coordinates_and_four_camera_collect_round_trip(tmp_path, monkeypatch):
    from alohamini.calibration.joint_space import StandardJointSpace
    from alohamini.datasets.tools import check_dataset
    from alohamini.learning.lerobot import LeRobotSource

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "ws"))
    space = StandardJointSpace.from_model(MODEL)
    names = list(space.joints)
    host = HostCoordinates(MODEL, names, height_m=None)
    assert "lift_axis.height_mm" not in host.description["fixed_targets"]
    assert host.description["lift_limits_mm"] == [0.0, 600.0]

    scene = mug_tree.make_scene(None, seed=3, ordinal=0)
    q_low = np.array([scene.initial[n] for n in names], dtype=np.float32)
    q_high = q_low.copy()
    q_high[names.index("vertical_move")] = 0.45
    frame_high = host.frame(q_low, q_high)
    assert frame_high["observation.state"][-1] == pytest.approx(300.0)
    assert frame_high["action"][-1] == pytest.approx(450.0)
    for bad_lift in (-0.01, 0.65):
        bad = q_low.copy()
        bad[names.index("vertical_move")] = bad_lift
        with pytest.raises(ValueError, match="Lift target"):
            host.frame(q_low, bad)

    # Full collect -> LeRobot v3 -> --from-dataset round trip for mug-tree.
    root = tmp_path / "sim_mug_tree"
    ticks = []

    def sensor(config):
        k = list(MOUNTS).index(config.uid)

        def update(*, fetch_only):
            assert fetch_only

        def data():
            return {"color": torch.full((1, 480, 640, 4), 40 + 25 * k, dtype=torch.uint8)}

        return SimpleNamespace(is_attached=True, group_ids=[k], update=update, get_data=data)

    world = SimpleNamespace(
        sim=SimpleNamespace(add_sensor=sensor, render_camera_group=ticks.append)
    )

    def fake_rollout(world, sc, task, *, capture):
        assert task == "mug-tree" and list(world.rgb_cameras) == list(MOUNTS)
        for h in (0.30, 0.38, 0.45, 0.30):
            q = q_low.copy()
            q[names.index("vertical_move")] = h
            capture(q, q, World.rgb(world))
        return {**sc.description(), "task": "mug-tree", "success": True, "frames": 4}

    monkeypatch.setattr(collection, "open_world", lambda *a, **kw: nullcontext(world))
    monkeypatch.setattr(collection, "rollout", fake_rollout)
    assert cli.main(["collect", "mug-tree", "--seed", "3", "--output", str(root)]) == 0
    assert check_dataset(root, decode_images=True)["valid"]
    meta = json.loads((root / "meta/simulation.json").read_text())
    assert meta["coordinate_system"] == "host_reference"
    assert "lift_axis.height_mm" not in meta["host"]["fixed_targets"]

    info = json.loads((root / "meta/info.json").read_text())
    source = LeRobotSource(root, info, allow_unannotated=True)
    assert source.cameras == list(MOUNTS)
    rows, _, _ = source.read_episode(0, ["action", "observation.state"])
    assert [round(float(r["action"][-1]), 1) for r in rows] == [300.0, 380.0, 450.0, 300.0]

    assert cli._load_episode_spec(root, 0) == ("mug-tree", 3, 0, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native renderer uses CUDA")
def test_native_mug_tree_rollout_raises_lift_and_hangs_mug_on_peg(monkeypatch, tmp_path):
    from alohamini_embodichain.runtime import open_world
    from alohamini_embodichain.tasks import rollout

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    scene = mug_tree.make_scene(None, seed=0, ordinal=0)
    lifts = []
    with open_world(scene) as world:
        world.rgb = lambda: None
        lift_idx = world.names.index("vertical_move")
        result = rollout(
            world, scene, "mug-tree", capture=lambda q, t, _: lifts.append(float(q[lift_idx]))
        )
    assert result["success"]
    assert max(lifts) >= 0.44 and lifts[0] == pytest.approx(0.30, abs=0.005)
    assert result["return_to_start"]["reached"]
    assert result["return_to_start"]["lift_error_m"] <= 0.005
    mug_res = result["mugs"]["red_mug"]
    assert mug_res["hung"] and mug_res["peg_index"] == mug_tree.TOP_LEFT_PEG_INDEX
    assert mug_res["min_table_clearance_m"] > 0.10


def test_wheel_ships_bundled_mug_tree_assets(tmp_path):
    package = Path(__file__).resolve().parents[1]
    source = tmp_path / "source"
    shutil.copytree(
        package / "alohamini_embodichain",
        source / "alohamini_embodichain",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copyfile(package / "pyproject.toml", source / "pyproject.toml")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-index",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(tmp_path),
            str(source),
        ],
        check=True,
    )
    with ZipFile(next(tmp_path.glob("*.whl"))) as wheel:
        names = set(wheel.namelist())
        assert "alohamini_embodichain/assets/mug_tree/README.md" in names
        assert "alohamini_embodichain/assets/mug_tree/mug_tree.obj" in names
        assert "alohamini_embodichain/assets/mug_tree/mug.obj" in names
        assert "alohamini_embodichain/assets/mug_tree/mug_collision/part_00.obj" in names

"""Tests for the bundled mug-tree tabletop scene in BlackStudioBooth."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch
import trimesh
from alohamini_embodichain import TASKS, agent, cli, mug_tree
from alohamini_embodichain.runtime import SETTLING_FRAMES
from alohamini_embodichain.scene import TABLE_Z


def test_bundled_mug_tree_assets_have_expected_dimensions_and_open_handle():
    assets = Path(mug_tree.__file__).with_name("assets") / "mug_tree"
    tree = trimesh.load_mesh(assets / "mug_tree.obj", process=False)
    mug = trimesh.load_mesh(assets / "mug.obj", process=False)
    np.testing.assert_allclose(tree.extents, [0.150, 0.149934, 0.312], atol=0.001)
    np.testing.assert_allclose(tree.bounds[0, 2], 0.0, atol=1e-5)
    np.testing.assert_allclose(mug.extents, [0.12215, 0.082, 0.0955], atol=0.001)
    np.testing.assert_allclose(mug.bounds[0, 2], 0.0, atol=1e-5)

    parts = sorted((assets / "mug_collision").glob("part_*.obj"))
    assert len(parts) == 24
    hulls = [trimesh.load_mesh(p, process=False) for p in parts]
    # Both the handle loop and hollow cup interior stay unobstructed in physics collision.
    for pt in ([0.056, 0.0, 0.046], [0.0, 0.0, 0.050]):
        assert not any(h.contains([pt])[0] for h in hulls)


def test_mug_tree_scene_replaces_tangram_with_two_distinct_mugs(monkeypatch, tmp_path):
    # Force bundled-asset resolution regardless of local workspace kits.
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    assert "mug-tree" in TASKS
    scene = mug_tree.make_scene(None, seed=0, ordinal=0)
    desc = scene.description()
    assert desc["recipe"] == "alohamini_printed_mug_tree_v1"
    assert desc["table_z_m"] == TABLE_Z
    assert desc["environment"]["name"] == "BlackStudioBooth"
    assert len(desc["pegs_xyz_m"]) == 6
    assert len(desc["mugs"]) == 2
    assert {m["color"] for m in desc["mugs"]} == {"red", "blue"}
    uids = {entity.uid for entity in scene.entities}
    assert {"table", "mug_tree", "left_mug", "right_mug"}.issubset(uids)
    tree_xy = np.asarray(desc["tree_xy_m"])
    mug_xy = [np.asarray(m["start_xy_m"]) for m in desc["mugs"]]
    for xy in mug_xy:
        assert np.linalg.norm(xy - tree_xy) > mug_tree.TREE_BASE_RADIUS + mug_tree.MUG_BODY_RADIUS
    assert np.linalg.norm(mug_xy[0] - mug_xy[1]) > 2 * mug_tree.MUG_BODY_RADIUS


def test_mug_tree_cli_generate_and_agent_registration(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    assert cli.main(["generate", "mug-tree", "--seed", "7", "--episodes", "2"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert cli.main(["generate", "mug-tree", "--seed", "7", "--episodes", "2"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert first == second
    assert len(first) == 2
    assert first[0]["mugs"] != first[1]["mugs"]
    backend = agent.Backend("mug-tree", seed=7)
    assert backend.scene.description() == first[0]
    backend.enable_step_budget()
    assert backend.step_limit > 0


def test_mug_tree_score_requires_both_mugs_elevated_near_pegs(monkeypatch, tmp_path):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    scene = mug_tree.make_scene(None, seed=0, ordinal=0)
    poses = {}

    def make_body(uid):
        return SimpleNamespace(
            get_local_pose=lambda to_matrix=True: torch.as_tensor(
                poses[uid][None], dtype=torch.float32
            )
        )

    world = SimpleNamespace(objects={m.uid: make_body(m.uid) for m in scene.mugs})
    score = mug_tree.MugTreeScore(world, scene)

    # Resting on the table fails.
    for mug in scene.mugs:
        mat = np.eye(4)
        mat[:3, 3] = [*mug.initial_xy, TABLE_Z]
        poses[mug.uid] = mat
    for _ in range(SETTLING_FRAMES):
        score.observe()
    assert not score.report({"reached": True})["success"]

    # Hanging each mug handle at a tree peg passes after settling.
    for idx, mug in enumerate(scene.mugs):
        mat = np.eye(4)
        mat[:3, 3] = scene.pegs_xyz[idx] - mug_tree.MUG_HANDLE_LOCAL
        poses[mug.uid] = mat
    for _ in range(SETTLING_FRAMES):
        score.observe()
    report = score.report({"reached": True})
    assert report["success"]
    assert all(m["hung"] for m in report["mugs"].values())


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
        assert "alohamini_embodichain/assets/mug_tree/mug_tree.obj" in names
        assert "alohamini_embodichain/assets/mug_tree/mug.obj" in names
        assert "alohamini_embodichain/assets/mug_tree/mug_collision/part_00.obj" in names

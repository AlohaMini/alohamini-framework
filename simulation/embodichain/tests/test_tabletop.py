import csv
import json
from contextlib import nullcontext
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import torch
from alohamini_embodichain.collection import collect
from alohamini_embodichain.runtime import MODEL, _import_urdf
from alohamini_embodichain.scene import tabletop
from alohamini_embodichain.validation import read_trace

from alohamini.learning.lerobot import LeRobotSource
from alohamini.model import get_robot_model
from alohamini.model.joint_spec import ModelJointSpecification


def test_gensim_workers_can_load_the_sdk_without_changing_the_parent_env(monkeypatch, capfd):
    import os

    from alohamini_embodichain.cli import main

    monkeypatch.delenv("PYTHONPATH", raising=False)
    assert main(["gensim", "scene", "generate", "--help"]) == 0
    assert "--image" in capfd.readouterr().out
    assert "PYTHONPATH" not in os.environ


def test_native_import_resolves_every_original_visual_and_collision_mesh(tmp_path):
    model = get_robot_model(MODEL)
    path, joints = _import_urdf(model, tmp_path)
    source = model.description_source_path("collision")
    original = model.description_tree("collision")
    imported = ET.parse(path).getroot()
    for before, after in zip(original.iter("mesh"), imported.iter("mesh"), strict=True):
        new_path = after.attrib["filename"]
        assert not new_path.startswith(("/", ".."))
        assert (path.parent / new_path).samefile(source.parent / before.attrib["filename"])
        after.set("filename", before.attrib["filename"])
    assert ET.tostring(original) == ET.tostring(imported)
    assert "right_gripper" in joints


def test_robot_finishes_cover_each_visual_link_of_the_imported_model_once():
    from alohamini_embodichain.appearance import apply_robot_finishes

    finishes = {}

    def bind(material, *, link_names, shared, update_default):
        assert shared and update_default
        for name in link_names:
            assert name not in finishes
            finishes[name] = material.base_color

    apply_robot_finishes(
        SimpleNamespace(create_visual_material=lambda cfg: cfg),
        SimpleNamespace(set_visual_material=bind),
    )
    root = get_robot_model(MODEL).description_tree("collision")
    assert set(finishes) == {n.attrib["name"] for n in root.findall("link") if n.findall("visual")}
    assert finishes["left_Upper_Arm"] == finishes["right_Upper_Arm"]
    assert max(finishes["left_Upper_Arm"][:3]) < min(finishes["base_cad_link"][:3])


def test_generated_layout_replays_by_seed_and_ordinal():
    scene = tabletop(42, 1)
    assert scene.description() == tabletop(42, 1).description()
    assert scene.block_xy != tabletop(42, 0).block_xy
    table = next(c for c in scene.entities if c.uid == "table")
    block = next(c for c in scene.entities if c.uid == "block")
    top = table.init_pos[2] + table.shape.size[2] / 2
    assert top == pytest.approx(scene.description()["table_z_m"])
    assert block.init_pos[2] - block.shape.size[2] / 2 == pytest.approx(top)
    np.testing.assert_allclose(block.init_pos[:2], scene.block_xy)
    np.testing.assert_allclose(np.subtract(scene.goal_xy, scene.block_xy), [0.0, -0.10])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native RGB capture uses CUDA")
@pytest.mark.parametrize("task", ["reach", "push"])
def test_collection_reads_back_the_task_actions(tmp_path, task):
    root = tmp_path / task
    collect(root, task, 42, 0, 1)
    meta = json.loads((root / "meta/simulation.json").read_text())
    episode = meta["episodes"][0]
    assert episode["success"]
    assert meta["frame"] == "pre_action"
    info = json.loads((root / "meta/info.json").read_text())
    source = LeRobotSource(root, info, allow_unannotated=True)
    rows, _, _ = source.read_episode(0, ["observation.state", "action", "timestamp", "task"])
    assert len(rows) == episode["frames"] == (63 if task == "reach" else 162)
    names = info["features"]["action"]["names"]
    assert names == info["features"]["observation.state"]["names"]
    for name, angle in ModelJointSpecification.from_model(MODEL).capture_positions.items():
        assert rows[0]["action"][names.index(name)] == pytest.approx(angle)
    gripper = names.index("right_gripper")
    commands = np.array([r["action"][gripper] for r in rows])
    if task == "reach":
        assert commands[0] == pytest.approx(rows[0]["observation.state"][gripper], abs=1e-4)
        np.testing.assert_array_equal(commands, commands[0])
        assert episode["max_block_displacement_m"] <= 0.006
    else:
        assert commands[-1] == pytest.approx(-0.15)
        assert episode["block_travel_xy_m"] >= 0.07
    lift = names.index("vertical_move")
    assert info["features"]["action"]["units"][lift] == "m"
    assert rows[0]["action"][lift] == pytest.approx(0.54)
    np.testing.assert_allclose([r["timestamp"] for r in rows], np.arange(len(rows)) / meta["fps"])
    camera = "observation.images.workspace"
    first = source.image(rows[0][camera], "workspace")
    middle = source.image(rows[len(rows) // 2][camera], "workspace")
    assert first.shape == (240, 320, 3) and first.dtype == np.uint8
    assert np.mean(np.abs(first.astype(float) - middle)) > 1
    with pytest.raises(FileExistsError):
        collect(root, task, 42, 0, 1)


def test_reach_rejects_a_block_lifted_then_returned_to_its_start(monkeypatch):
    from alohamini_embodichain import tasks

    goal = np.array([0.30, -0.18, 0.88])
    start = np.array([0.30, -0.18, 0.78])
    tick = 0

    def command(target):
        nonlocal tick
        tick += 1

    world = SimpleNamespace(
        command=command,
        sim=SimpleNamespace(update=lambda **kwargs: None, is_viewer_open=False),
        tcp_xyz=lambda: goal,
        block_xyz=lambda: start + [0, 0, 0.02 if tick == 3 else 0],
    )
    monkeypatch.setattr(tasks, "_trajectory", lambda *args: ([0.0], np.zeros((1, 1)), goal))
    report = tasks.rollout(world, SimpleNamespace(description=dict), "reach")
    assert report["block_end_m"] == report["block_start_m"]
    assert report["max_block_displacement_m"] == pytest.approx(0.02)
    assert not report["success"]
    with pytest.raises(RuntimeError, match="Viewer closed"):
        tasks.rollout(world, SimpleNamespace(description=dict), "reach", viewer=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native RGB-D capture uses CUDA")
def test_interactive_reach_uses_optical_depth_and_measured_motion():
    from alohamini_embodichain.agent import Backend

    from alohamini.agents.vision import Vision

    with Backend("reach", seed=42) as backend:
        before = backend.state()
        assert backend.action_contract() == {
            "robot_model": "alohamini2pro",
            "frame": "world",
            "control_fps": 30,
            "physics_hz": 300,
            "gripper_closed_rad": 0.32,
            "gripper_open_rad": -0.75,
            "home_moves_gripper": True,
        }
        assert set(before) == {"left", "right", "step"}
        for arm in ("left", "right"):
            tcp = backend.world.link_pose(f"{arm}_tcp")
            np.testing.assert_allclose(before[arm]["rotation"], tcp[:3, :3])
            np.testing.assert_allclose(before[arm]["xyz"], backend.world.tcp_xyz(arm))
        assert not backend.verdict()["success"]
        views = backend.cameras()
        view = views["head"]
        assert view.rgb.shape == (240, 320, 3) and view.depth.shape == (240, 320)

        # A point on the top face must project to a blue pixel at the same optical depth.
        vision = Vision()
        vision.set_views(views)
        top = backend.world.block_xyz() + [0, 0, 0.03]
        pixel = np.rint(vision.to_pixel(top)).astype(int)
        red, green, blue = view.rgb[pixel[1], pixel[0]].astype(float)
        assert blue > 1.3 * max(red, green)
        measured = np.array(vision.to_world("head", pixel)["xyz"])
        np.testing.assert_allclose(measured, top, atol=0.005)
        target = measured + [0, 0, 0.07]
        pose = dict(xyz=target, pitch=0, yaw=-90, roll=180)
        assert backend.goto("right", **pose, dry_run=True)["executed"] is False
        refusal = backend.goto("right", target, pitch=90, yaw=0, roll=0, dry_run=True)
        assert not refusal["reachable"] and not refusal["executed"]
        assert backend.goto(**refusal["reachable_alternative"], dry_run=True)["reachable"]
        with pytest.raises(ValueError, match="finite"):
            backend.move_arms({"right": pose, "left": {"xyz": [0.1, 0.2, np.nan]}})
        with pytest.raises(ValueError, match="opening"):
            backend.set_grippers({"left": 1.0, "right": -1})
        assert backend.state() == before
        backend.goto("right", **pose)
        backend.wait(8)
        assert backend.verdict()["success"]
        backend.home("right")
        assert not backend.verdict()["success"]
        feedback = backend.gripper("right", 1)
        assert feedback["opening"] > before["right"]["opening"]
        assert feedback["gripper_rad"] == pytest.approx(
            backend.world.joints()[backend.world.names.index("right_gripper")]
        )
        assert backend.home("right")["reached"]
        assert backend.state()["right"]["gripper_rad"] == pytest.approx(
            before["right"]["gripper_rad"], abs=np.deg2rad(2)
        )


def test_trace_rejects_discontinuous_or_faulted_feedback(tmp_path):
    path = tmp_path / "trace.csv"

    def write(rows):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "phase",
                    "elapsed_s",
                    "frame_fault",
                    "right_wrist_roll.target_rad",
                    "right_wrist_roll.actual_rad",
                ]
            )
            writer.writerows(rows)

    start = ["sweep", 3, 0, 0.1, 0.08]
    end = ["sweep", 3.02, 0, 0.24, 0.11]
    write([start, end])
    trace = read_trace(path, "sweep")
    np.testing.assert_allclose(trace.time, [0, 0.02])
    np.testing.assert_allclose(trace.target[:, 0], [0.1, 0.24])
    write([start, ["rest", 3.01, 0, 0, 0], end])
    with pytest.raises(ValueError, match="multiple intervals"):
        read_trace(path, "sweep")
    write([start, ["sweep", 3.02, 1, 0.24, 0.11]])
    with pytest.raises(ValueError, match="Faulted feedback"):
        read_trace(path, "sweep")


def test_collect_preserves_pre_action_rgb_and_episode_boundaries(tmp_path, monkeypatch):
    from alohamini_embodichain import cli, collection

    from alohamini.calibration.joint_space import StandardJointSpace
    from alohamini.datasets import lerobot_images
    from alohamini.datasets.tools import check_dataset

    root = tmp_path / "reach"
    space = StandardJointSpace.from_model(MODEL)
    states = np.arange(len(space.joints), dtype=np.float32) / 100
    camera = "observation.images.workspace"
    indices = iter(range(2))

    def frame(episode, i):
        state = states + episode / 2 + i / 10
        rgb = np.full((240, 320, 3), [255, episode, i], dtype=np.uint8)
        rgb[17:30, 23:30] = [1, 52, 163]
        return state, state + 0.025, rgb

    def rollout(world, scene, task, *, capture):
        assert not root.exists()
        for i in range(world + 2):
            capture(*frame(world, i))
        return {"success": True, "frames": world + 2}

    monkeypatch.setattr(collection, "open_world", lambda *a, **kw: nullcontext(next(indices)))
    monkeypatch.setattr(collection, "rollout", rollout)
    monkeypatch.setattr(lerobot_images, "DATA_FILE_BYTES", 1)
    assert cli.main(["collect", "reach", "--output", str(root), "--episodes", "2"]) == 0
    assert check_dataset(root, decode_images=True)["valid"]
    assert not (root / "meta/alohamini.json").exists()
    info = json.loads((root / "meta/info.json").read_text())
    metadata = json.loads((root / "meta/simulation.json").read_text())
    assert metadata["frame"] == "pre_action"
    assert [episode["frames"] for episode in metadata["episodes"]] == [2, 3]
    assert (info["total_frames"], info["total_episodes"], info["fps"]) == (5, 2, 30)
    assert (metadata["fps"], metadata["physics_hz"]) == (30, 300)
    assert info["features"]["action"] == info["features"]["observation.state"]
    assert info["features"]["action"]["names"] == list(space.joints)
    assert info["features"]["action"]["units"] == [j.unit for j in space.joints.values()]
    stats = json.loads((root / "meta/stats.json").read_text())
    assert stats[camera]["count"] == [5]
    source = LeRobotSource(root, info, allow_unannotated=True)
    assert stats["action"]["q50"] == source.episodes[0]["stats/action/q50"]
    assert stats["action"]["q99"] == source.episodes[1]["stats/action/q99"]
    for episode in range(2):
        assert source.episodes[episode]["data/file_index"] == episode
        rows, _, _ = source.read_episode(
            episode, ["observation.state", "action", "timestamp", "task", "index"]
        )
        assert len(rows) == episode + 2
        for i, row in enumerate(rows):
            state, target, rgb = frame(episode, i)
            assert row["index"] == episode * 2 + i
            assert row["timestamp"] == pytest.approx(i / collection.FPS)
            assert row["task"] == collection.TASKS["reach"]
            np.testing.assert_array_equal(row["observation.state"], state)
            np.testing.assert_array_equal(row["action"], target)
            np.testing.assert_array_equal(source.image(row[camera], "workspace"), rgb)
    with pytest.raises(FileExistsError):
        collect(root, "reach", 0, 0, 1)


@pytest.mark.parametrize("failure", ["task", "nonfinite", "rgb", "frames"])
def test_failed_episode_is_not_published(tmp_path, monkeypatch, failure):
    from alohamini_embodichain import collection

    from alohamini.calibration.joint_space import StandardJointSpace

    episodes = iter(range(2))

    def rollout(world, scene, task, *, capture):
        state = np.zeros(len(StandardJointSpace.from_model(MODEL).joints), dtype=np.float32)
        target = state.copy()
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        if world and failure == "nonfinite":
            target[0] = np.nan
        if world and failure == "rgb":
            rgb = rgb[:-1]
        capture(state, target, rgb)
        return {
            "success": not (world and failure == "task"),
            "frames": 2 if world and failure == "frames" else 1,
        }

    monkeypatch.setattr(collection, "open_world", lambda *a, **kw: nullcontext(next(episodes)))
    monkeypatch.setattr(collection, "rollout", rollout)
    root = tmp_path / "failed"
    error, message = {
        "task": (RuntimeError, "Episode 1 failed its task check"),
        "nonfinite": (ValueError, "Nonfinite values in action"),
        "rgb": (ValueError, "observation.images.workspace"),
        "frames": (ValueError, "Expected 2 frames, captured 1"),
    }[failure]
    with pytest.raises(error, match=message):
        collect(root, "push", 0, 0, 2)
    assert list(tmp_path.iterdir()) == []


def test_trace_does_not_apply_a_later_target_before_its_timestamp(tmp_path, monkeypatch):
    from alohamini_embodichain import validation

    from alohamini.calibration.joint_space import StandardJointSpace

    path = tmp_path / "pulse.csv"
    path.write_text(
        "phase,elapsed_s,frame_fault,right_wrist_roll.target_rad,right_wrist_roll.actual_rad\n"
        "pulse,0.000,0,0,0\npulse,0.007,0,0.5,0\npulse,0.020,0,0.5,0.5\n"
    )

    # A perfect position drive changes at the end of a physics tick. At 7 ms
    # the new target has just arrived and cannot have affected feedback yet.
    class Drive:
        names = ("right_wrist_roll",)
        space = StandardJointSpace.from_model(MODEL)

        def __init__(self):
            self.position = np.zeros(1)
            self.sim = SimpleNamespace(update=self.update)

        def joints(self):
            return self.position.copy()

        def command(self, target):
            self.target = target.copy()

        def update(self, **kwargs):
            self.position = self.target

    monkeypatch.setattr(validation, "open_world", lambda **kwargs: nullcontext(Drive()))
    report = validation.compare_trace(path, "pulse")
    assert report["physics_hz"] == 300
    assert report["joints"]["right_wrist_roll"]["max_abs_deg"] == pytest.approx(0)

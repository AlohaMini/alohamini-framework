import csv
import json
from contextlib import nullcontext
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import torch
from alohamini_embodichain.collection import collect
from alohamini_embodichain.runtime import FPS, MODEL, _import_urdf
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
@pytest.mark.parametrize("task,coordinates", [("reach", None), ("push", None), ("push", "host")])
def test_collection_reads_back_the_task_actions(tmp_path, task, coordinates):
    root = tmp_path / task
    collect(root, task, 42, 0, 1, coordinates=coordinates)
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
    if coordinates == "host":
        # Raising the lift by 60 mm still has to keep the sweep in reach.
        assert len(names) == 18 and episode["block_travel_xy_m"] >= 0.07
        assert all(r["action"][names.index("lift_axis.height_mm")] == 600 for r in rows)
        assert episode["initial_joint_positions"]["vertical_move"] == 0.6
        return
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


def test_grasp_center_is_preserved_when_the_planner_suggests_a_new_pitch():
    from alohamini_embodichain.agent import Backend
    from alohamini_embodichain.manipulation import grip_offset

    from alohamini.agents.cells import NotExecuted
    from alohamini.agents.tools import RobotTools
    from alohamini.agents.types import tcp_rotation
    from alohamini.agents.vision import Vision

    backend = Backend("reach")
    backend.state = lambda: {"left": {}}
    tools = RobotTools(backend, Vision(), backend.instruction)
    center = [0.22, 0.11, 0.79]
    width = 0.018
    tips = []

    def plan(arm, tip, rotation, **kwargs):
        np.testing.assert_allclose(tip + rotation @ grip_offset(width), center)
        tips.append(tip)
        if not np.allclose(rotation, tcp_rotation(60, -90, 180)):
            raise ValueError("No solution")
        return "line", [0], [[0]]

    backend.motion = SimpleNamespace(plan_tcp=plan, frames=0)
    for invalid in (0, 0.1, float("nan"), True):
        assert not tools.goto("left", center, grasp_width_m=invalid, dry_run=True)["reachable"]
        with pytest.raises(NotExecuted):
            tools.goto("left", center, grasp_width_m=invalid)
        with pytest.raises(ValueError):
            tools.gripper("left", "close", grasp_width_m=invalid)
    with pytest.raises(ValueError, match="close"):
        tools.gripper("left", "open", grasp_width_m=width)
    with pytest.raises(ValueError, match="xyz"):
        tools.goto("left", by=[0, 0, 0.02], grasp_width_m=width)
    assert not tips
    refusal = tools.goto(
        "left",
        center,
        pitch=90,
        yaw=0,
        roll=0,
        grasp_width_m=width,
        require_holding=True,
        dry_run=True,
    )
    alternate = refusal["reachable_alternative"]
    assert alternate["xyz"] == center and alternate["grasp_width_m"] == width
    with pytest.raises(NotExecuted, match="holding"):
        tools.goto(**alternate)
    assert not np.allclose(tips[0], tips[-1])
    planned_tip = tips[-1]
    preview = tools.goto(**alternate, dry_run=True)
    assert preview["reachable"] and not preview["executed"]
    np.testing.assert_allclose(preview["target"], planned_tip)
    assert preview["grasp_center"] == center


@pytest.mark.parametrize("pitch,opening", [(75, 0.35), (90, 1.0)])
def test_alternative_pitch_preserves_the_requested_pad_midpoint(pitch, opening):
    from alohamini_embodichain.agent import Backend

    from alohamini.agents.tools import RobotTools
    from alohamini.agents.types import tcp_rotation

    backend = Backend("push")
    backend.state = lambda: {"left": {"opening": 0.0}}
    tools = RobotTools(backend, None, backend.instruction)
    center = np.array([0.342, 0.165, 0.88])
    offset = backend.grasp_offset("left", opening)
    tip = center - tcp_rotation(pitch, -90, 180) @ offset
    attempts = []

    def plan(arm, xyz, rotation, *, grip, **kwargs):
        assert grip == backend._gripper_target(opening)
        np.testing.assert_allclose(xyz + rotation @ offset, center, atol=1e-12, rtol=0)
        attempts.append(xyz)
        if any(np.allclose(rotation, tcp_rotation(p, -90, 180)) for p in (45, 60)):
            return "line", [0], [[0]]
        raise ValueError("No solution")

    backend.motion = SimpleNamespace(plan_tcp=plan)
    refusal = tools.goto(
        "left",
        tip,
        pitch=pitch,
        yaw=-90,
        roll=180,
        grip=opening,
        _pivot_offset=offset,
        dry_run=True,
    )
    alternative = refusal["reachable_alternative"]
    assert alternative["pitch"] == 60 and len(attempts) == 2
    np.testing.assert_array_equal(alternative["xyz"], attempts[-1])
    assert tools.goto(**alternative, dry_run=True)["reachable"]
    np.testing.assert_array_equal(attempts[-1], attempts[-2])
    with pytest.raises(ValueError, match="grasp_width_m"):
        backend.goto("left", tip, grasp_width_m=0.018, _pivot_offset=offset)
    assert len(attempts) == 3


def test_jaw_contact_requires_opposing_pressure_and_ignores_invalid_rows():
    from alohamini_embodichain.agent import _JawContacts

    # Reversing the contact order reverses its normal. Only the left arm is loaded.
    data = dict(
        user_ids=torch.tensor([[[1, 9], [9, 2], [3, 4], [9, 4]]]),
        normal=torch.tensor([[[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]]]),
        is_valid=torch.tensor([[True, True, True, False]]),
        impulse_valid=torch.ones(1, 4, dtype=torch.bool),
        impulse=torch.ones(1, 4),
    )
    sensor = SimpleNamespace(
        get_actor_ids=lambda uid, links: torch.tensor([[1, 2, 3, 4]]),
        update=lambda: None,
        get_data=lambda: data,
    )
    world = SimpleNamespace(
        sim=SimpleNamespace(add_sensor=lambda cfg: sensor),
        robot=SimpleNamespace(uid="robot"),
        link_pose=lambda link: np.eye(4),
    )
    contacts = _JawContacts(world)
    for _ in range(3):
        contacts.update(world)
    assert contacts.ticks == {"left": 3, "right": 0}
    assert contacts.held_ids == {"left": {9}, "right": set()}
    data["user_ids"][0, 1, 0] = 10
    contacts.update(world)
    assert not contacts.held_ids["left"]  # Pressure on two different objects is not a grasp.
    assert contacts.ticks["left"] == 0
    data["user_ids"][0, 0, 1] = 10
    contacts.update(world)
    assert contacts.ticks["left"] == 1
    data["user_ids"][0, 0, 1] = 9
    data["user_ids"][0, 1, 0] = 9
    contacts.update(world)
    assert contacts.ticks["left"] == 1
    data["impulse"][0, 1] = 0
    contacts.update(world)
    assert contacts.ticks["left"] == 0
    data["impulse"][0, 1] = 1
    data["normal"][0, 1, 1] = -1
    contacts.update(world)
    assert contacts.ticks["left"] == 0


def test_contact_limits_survive_carry_and_repeated_close_until_release(monkeypatch):
    from alohamini_embodichain import agent

    from alohamini.agents.structured import grip
    from alohamini.agents.tools import RobotTools
    from alohamini.agents.vision import Vision

    # Simulate one object between the left pads and an unloaded right jaw.
    measured = np.full(2, -0.75)
    contacts = SimpleNamespace(
        ticks={"left": 0, "right": 0}, held_ids={"left": set(), "right": set()}
    )
    sent = []

    def command(target):
        sent.append(target.copy())
        measured[:] = target
        measured[0] = min(measured[0], -0.25)

    def update(world):
        loaded = measured[0] == -0.25
        contacts.held_ids["left"] = {12} if loaded else set()
        contacts.ticks["left"] = contacts.ticks["left"] + 1 if loaded else 0

    contacts.update = update
    world = SimpleNamespace(
        names=["left_gripper", "right_gripper"],
        indices=[0, 1],
        drive=torch.tensor(measured[None]),
        joints=measured.copy,
        robot=SimpleNamespace(
            cfg=SimpleNamespace(control_parts={"left_arm": [], "right_arm": []}),
            get_qvel=lambda name: np.zeros(1),
        ),
        command=command,
        sim=SimpleNamespace(update=lambda **kw: None),
        link_pose=lambda link: np.eye(4),
    )
    monkeypatch.setattr(agent, "open_world", lambda *a, **kw: nullcontext(world))
    monkeypatch.setattr(agent, "_JawContacts", lambda world: contacts)
    monkeypatch.setattr(agent, "TabletopScore", lambda *a: SimpleNamespace(observe=lambda: None))
    with agent.Backend("reach") as backend:
        tools = RobotTools(backend, Vision(), "Pick")
        result = grip(tools, {"left": "close", "right": "close"})
        assert result["left"]["holding"] and not result["right"]["holding"]
        assert result["left"]["goal"] == 0 and result["left"]["opening"] > 0.5
        limit = sent[-1][0]
        assert -0.25 < limit < -0.18
        assert sent[-1][1] == pytest.approx(0.32)
        start = len(sent)
        backend.gripper("left", 0)
        monkeypatch.setattr(
            backend.motion, "plan_tcp", lambda *a, **kw: ("line", [0], [[0.32]] * 4)
        )
        backend.goto("left", [0, 0, 0], pitch=0, yaw=-90, grip=1, dry_run=True)
        backend.goto("left", [0, 0, 0], pitch=0, yaw=-90, grip=0)
        assert all(q[0] == limit for q in sent[start:])
        assert backend.gripper("left", 1)["holding"] is False
        assert sent[-1][0] == pytest.approx(-0.75)


def test_carry_reports_a_lost_grasp_even_when_the_close_command_is_repeated():
    from alohamini_embodichain.agent import Backend

    from alohamini.agents.cells import Dropped
    from alohamini.agents.types import tcp_rotation

    robot = Backend("reach")
    robot.motion = SimpleNamespace(
        plan_tcp=lambda *a, **kw: ("line", [0], [[0]]), follow_tcp=lambda *a: None
    )
    target = [0.2, 0.1, 0.8]

    def carry(grip, contact=False):
        final = dict(holding=False, xyz=target, rotation=tcp_rotation(90, 0, 0), goal=grip)
        states = iter([dict(step=1, left=dict(holding=True)), dict(step=2, left=final)])
        robot.state = lambda: next(states)
        return robot.goto("left", target, grip=grip, contact=contact)

    for close in (None, 0, 0.02):
        with pytest.raises(Dropped):
            carry(close)
    failed = carry(None, contact=True)
    assert failed["dropped"] and not failed["ok"]
    assert not carry(1.0)["dropped"]


@pytest.mark.parametrize("reachable_pitch", [45, 60, 90, None])
def test_goto_suggests_a_planned_pose_without_moving(reachable_pitch):
    from alohamini_embodichain.agent import Backend

    from alohamini.agents.cells import NotExecuted
    from alohamini.agents.tools import RobotTools
    from alohamini.agents.types import tcp_rotation
    from alohamini.agents.vision import Vision

    backend = Backend("reach")
    backend.state = lambda: {"left": {}}
    tools = RobotTools(backend, Vision(), backend.instruction)
    target = [0.194, 0.164, 0.845]
    requested = dict(arm="left", xyz=target, pitch=0, yaw=-90, roll=-180)
    options = dict(path="line", gentle=True, grip=0.5)
    attempts = []

    def plan(arm, tip, rotation, *, path, gentle, grip):
        assert arm == "left" and path == "line" and gentle
        assert grip == backend._gripper_target(0.5)
        np.testing.assert_array_equal(tip, target)
        assert not any(np.allclose(rotation, previous) for previous in attempts)
        attempts.append(rotation)
        if reachable_pitch and np.allclose(rotation, tcp_rotation(reachable_pitch, -90, -180)):
            return "line", [0], [[0]]
        raise ValueError("original refusal" if len(attempts) == 1 else "line unavailable")

    backend.motion = SimpleNamespace(plan_tcp=plan)
    refusal = tools.goto(**requested, **options, dry_run=True)
    assert refusal["reason"] == "original refusal" and not refusal["executed"]
    attempts.clear()
    if reachable_pitch is None:
        assert "reachable_alternative" not in refusal
    else:
        alternative = refusal["reachable_alternative"]
        assert alternative["pitch"] == reachable_pitch
        assert alternative["gentle"] and alternative["grip"] == 0.5
        assert tools.goto(**alternative, dry_run=True)["reachable"]
        attempts.clear()
    with pytest.raises(NotExecuted, match="original refusal"):
        tools.goto(**requested, **options)
    assert not tools.angles


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native RGB-D capture uses CUDA")
def test_interactive_reach_uses_optical_depth_and_measured_motion():
    from alohamini_embodichain.agent import Backend

    from alohamini.agents.vision import Vision
    from alohamini.simulation.description import Description

    with Backend("reach", seed=42, cameras=("head", "left_wrist", "right_wrist")) as backend:
        before = backend.state()
        description = Description(get_robot_model(MODEL), inertial_only=True)
        robot = backend.world.robot
        for side in ("left", "right"):
            name = side + "_gripper"
            effort = robot.get_joint_drive(joint_ids=[robot.joint_names.index(name)])[2].item()
            assert effort == pytest.approx(description.joints[name].effort)
        assert backend.action_contract() == {
            "robot_model": "alohamini2pro",
            "frame": "world",
            "control_fps": 30,
            "physics_hz": 300,
            "gripper_closed_rad": 0.32,
            "gripper_open_rad": -0.75,
            "home_moves_gripper": False,
        }
        assert set(before) == {"left", "right", "step"}
        for arm in ("left", "right"):
            tcp = backend.world.link_pose(f"{arm}_tcp")
            np.testing.assert_allclose(before[arm]["rotation"], tcp[:3, :3])
            np.testing.assert_allclose(before[arm]["xyz"], backend.world.tcp_xyz(arm))
        assert not backend.verdict()["success"]
        views = backend.cameras()
        assert tuple(views) == ("head", "left_wrist", "right_wrist")
        assert backend.state() == before

        def check_mounts(frames):
            for arm in ("left", "right"):
                mounted = frames[arm + "_wrist"]
                assert mounted.rgb.shape == (240, 320, 3)
                assert mounted.depth.shape == (240, 320)
                assert np.any(np.isfinite(mounted.depth) & (mounted.depth > 0))
                native = backend.wrists[arm + "_wrist"].get_data()["mask"][0].cpu().numpy()
                jaw_id = backend.world.robot.get_user_ids(arm + "_Fixed_Jaw").item()
                jaw = native == jaw_id
                assert jaw.any() and mounted.robot_mask[jaw].all()
                np.testing.assert_allclose(mounted.K[:2, 2], [159.5, 119.5])
                expected = backend.world.link_pose(arm + "_camera")
                expected[:3, 3] += 0.020 * expected[:3, 2]
                np.testing.assert_allclose(mounted.world_from_camera, expected, atol=1e-5)

        check_mounts(views)
        view = views["head"]
        assert view.rgb.shape == (240, 320, 3) and view.depth.shape == (240, 320)
        assert view.robot_mask.dtype == bool and view.robot_mask.any()
        labels = backend.world.camera.get_data()["mask"][0].cpu().numpy()
        for obj in (backend.world.block, backend.world.objects["table"]):
            visible = np.isin(labels, obj.get_render_ids()[0].cpu().numpy())
            assert visible.any() and not view.robot_mask[visible].any()

        # A point on the top face must project to a blue pixel at the same optical depth.
        vision = Vision()
        vision.set_views(views)
        top = backend.world.block_xyz() + [0, 0, 0.03]
        # Check against the rendered geometry, independently of projection round trips.
        native = backend.world.camera.get_intrinsics()[0].cpu().numpy()
        np.testing.assert_allclose(view.K[:2, 2], native[:2, 2] - 0.5)
        observed = vision.measure("blue", cams="head")
        np.testing.assert_allclose(observed["center"][:2], top[:2], atol=0.001)
        assert observed["top"] == pytest.approx(top[2], abs=0.0005)
        pixel = np.rint(vision.to_pixel(top)).astype(int)
        assert not view.robot_mask[pixel[1], pixel[0]]
        red, green, blue = view.rgb[pixel[1], pixel[0]].astype(float)
        assert blue > 1.3 * max(red, green)
        measured = np.array(vision.to_world("head", pixel)["xyz"])
        np.testing.assert_allclose(measured, top, atol=0.005)
        target = measured + [0, 0, 0.07]
        pose = dict(xyz=target, pitch=0, yaw=-90, roll=180)
        preview = backend.goto("right", **pose, dry_run=True)
        assert preview["executed"] is False
        refusal = backend.goto("right", target, pitch=90, yaw=0, roll=0, dry_run=True)
        assert not refusal["reachable"] and not refusal["executed"]
        assert backend.goto(**refusal["reachable_alternative"], dry_run=True)["reachable"]
        with pytest.raises(ValueError, match="finite"):
            backend.move_arms({"right": pose, "left": {"xyz": [0.1, 0.2, np.nan]}})
        with pytest.raises(ValueError, match="opening"):
            backend.set_grippers({"left": 1.0, "right": -1})
        assert backend.state() == before
        result = backend.goto("right", **pose)
        assert result["ok"] and result["reached"] and not result["blocked"]
        assert preview["steps"] == result["steps"] == backend.state()["step"] - before["step"]
        assert result["at"] == result["xyz"]
        backend.wait(8)
        after = backend.cameras()
        check_mounts(after)
        assert not np.array_equal(view.robot_mask, after["head"].robot_mask)
        np.testing.assert_allclose(after["head"].world_from_camera, view.world_from_camera)
        assert not np.allclose(
            views["right_wrist"].world_from_camera, after["right_wrist"].world_from_camera
        )
        assert not np.array_equal(views["right_wrist"].rgb, after["right_wrist"].rgb)
        assert backend.verdict()["success"]
        from alohamini.agents.tools import RobotTools

        tools = RobotTools(backend, vision, backend.instruction)
        up = dict(path="line", by=[0, 0, 0.015], grip="open", gentle=True)
        current = backend.state()
        plan = tools.dispatch("goto", ["right"], dict(up, dry_run=True))
        assert plan["reachable"] and not plan["executed"] and plan["path"] == "line"
        assert backend.state() == current
        move = tools.dispatch("goto", ["right"], up)
        assert move["steps"] == plan["steps"] == backend.state()["step"] - current["step"]
        assert move["ok"] and move["path"] == "line" and move["opening"] > 0.95
        assert move["at"] == pytest.approx(plan["target"], abs=0.003)
        step = backend.state()["step"]
        closing = tools.dispatch("gripper", ["right", "close"], {})
        stroke = int(np.ceil(FPS * 1.07 / 2))
        assert closing["steps"] == backend.state()["step"] - step
        assert stroke < closing["steps"] <= stroke + round(0.30 * FPS)
        assert closing["holding"] is False and closing["opening"] < 0.05
        settled = tools.dispatch("wait", [5], {})
        assert settled["step"] == step + closing["steps"] + 5
        assert settled["right"]["holding"] is False
        from alohamini.agents.cells import NotExecuted

        tools.gripper("right", "open")
        measured = tools.gripper("right", "close", grasp_width_m=0.025)
        assert 0 < measured["goal"] < 1 and measured["holding"] is False
        assert tools.wait(16)["right"]["holding"] is False
        with pytest.raises(NotExecuted, match="holding"):
            tools.goto("right", by=[0, 0, 0.02], require_holding=True)
        restored = backend.move_arms({"right": pose})
        assert restored["right"]["at"] == pytest.approx(target, abs=0.003)
        backend.home("right")
        assert not backend.verdict()["success"]
        feedback = backend.gripper("right", 1)
        assert feedback["goal"] == pytest.approx(1) and feedback["holding"] is False
        assert feedback["width_m"] > before["right"]["width_m"]
        assert feedback["gripper_rad"] == pytest.approx(
            backend.world.joints()[backend.world.names.index("right_gripper")]
        )
        opened = backend.wait(5)["right"]
        assert opened["opening"] > 0.95
        assert backend.home("right")["reached"]
        assert backend.state()["right"]["gripper_rad"] == pytest.approx(
            opened["gripper_rad"], abs=np.deg2rad(2)
        )
        step = backend.state()["step"]
        both = tools.dispatch("set_grippers", [{"left": 1, "right": 0}, 1.0], {})
        assert both["step"] == backend.state()["step"]
        assert FPS < both["step"] - step <= FPS + round(0.30 * FPS)
        assert both["left"]["opening"] > 0.95 and both["right"]["opening"] < 0.05
        from alohamini.agents.types import ControlStepLimit

        backend.enable_step_budget()
        assert backend.state()["step_limit"] == 80 * FPS
        backend.step_limit = both["step"] + stroke + 1
        with pytest.raises(ControlStepLimit):
            backend.gripper("left", 0)
        assert backend.state()["step"] == backend.step_limit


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

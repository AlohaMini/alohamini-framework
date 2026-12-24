import json
from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
from alohamini_embodichain import agent, cli, color_sort
from alohamini_embodichain.color_sort import layout
from alohamini_embodichain.color_sort import score as scoring
from alohamini_embodichain.scene import TABLE_Z, make_scene
from alohamini_embodichain.tangram import TangramScene


@pytest.fixture
def prints(monkeypatch, tmp_path):
    def wedge(x, y, z):
        triangle = [
            (u, v, w) for v in (-y / 2, y / 2) for u, w in [(-x / 2, 0), (x / 2, 0), (-x / 2, z)]
        ]
        return trimesh.convex.convex_hull(np.asarray(triangle))

    shapes = {
        "short_block": trimesh.creation.cylinder(radius=0.0225, height=0.045),
        "long_block": trimesh.creation.box([0.09, 0.045, 0.045]),
        "cube": trimesh.creation.box([0.045, 0.045, 0.045]),
        "wedge": wedge(0.0855, 0.045, 0.0585),
        "small_wedge": wedge(0.056745, 0.030, 0.050214),
        "disc": trimesh.creation.cylinder(radius=0.0225, height=0.0225),
        "tile": trimesh.creation.box([0.045, 0.045, 0.0225]),
    }
    for mesh in shapes.values():
        mesh.apply_translation([0, 0, -mesh.bounds[0, 2]])
    kit = SimpleNamespace(
        mesh=shapes.__getitem__, path=lambda n: tmp_path / f"{n}.obj", source_hashes={}
    )
    monkeypatch.setattr(layout, "load_kit", lambda *args, **kwargs: kit)
    return kit


def test_color_sort_builds_one_example_and_a_nearby_pickup_for_each_arm(prints, capsys):
    scene = agent.Backend("color-sort", seed=42).scene
    assert scene.studio is TangramScene.studio
    description = scene.description()
    assert description["recipe"] == "alohamini_printed_color_sort_v5"
    assert description["environment"] == TangramScene.studio.description()
    assert description["base_xyz_m"] == layout.BASE_XYZ
    assert (
        cli.main(
            [
                "generate",
                "color-sort",
                "--regime",
                "same_side_pair",
                "--prefill",
                "single",
                "--seed",
                "42",
                "--episodes",
                "2",
            ]
        )
        == 0
    )
    first, second = json.loads(capsys.readouterr().out)
    assert first == json.loads(json.dumps(description))
    assert first["blocks"] != second["blocks"]
    bodies = {b.uid: b for b in scene.entities}
    assert {obj.uid for obj in scene.studio.furniture()} <= bodies.keys()
    assert len(scene.blocks) == 4
    for side, color in (("left", "green"), ("right", "blue")):
        wrist = description["initial_joint_positions"][f"{side}_wrist_flex"]
        assert np.rad2deg(wrist) == pytest.approx(72.7)
        basket = bodies[f"{side}_basket"]
        assert basket.shape.collision.approximation == "triangle_mesh"
        assert basket.body_type == "static"
        pair = sorted((b for b in scene.blocks if b.color == color), key=lambda b: b.preloaded)
        loose, example = pair
        for block in pair:
            assert block.side == side
            assert np.sign(block.drop_xy[1]) == np.sign(basket.init_pos[1])
            assert bodies[block.uid].body_type == "dynamic"
            assert bodies[block.uid].shape.collision.approximation == "convex_hull"
        assert not loose.preloaded and example.preloaded
        assert 0.335 <= loose.start_xy[0] - layout.BASE_XYZ[0] <= 0.352
        assert 0 < abs(loose.start_xy[1]) < abs(basket.init_pos[1])
        assert loose.start_xy[0] + loose.hull[:, 0].max() < basket.init_pos[0] - 0.115
        assert (
            loose.drop_xy[0] + loose.hull[:, 0].max()
            < example.start_xy[0] + example.hull[:, 0].min()
        )
        assert bodies[example.uid].init_pos[2] > bodies[loose.uid].init_pos[2]


def test_color_sort_checks_entire_print_against_the_assigned_basket_over_time():
    hull = np.array(list(product([-0.045, 0.045], [-0.0225, 0.0225], [0.0, 0.045])))
    basket = np.eye(4)
    basket[:3, 3] = [0.25, 0.22, 0.75]
    pose = basket.copy()
    pose[2, 3] += 0.003806

    def check(*poses):
        return scoring.basket_result(poses, basket, hull)

    at_rest = check(pose, pose)
    assert at_rest["inside"] and at_rest["on_basket_floor"] and at_rest["settled"]
    edge = pose.copy()
    edge[0, 3] += 0.085
    assert not check(edge)["inside"]  # Centre is inside, the long block overhangs the rim.
    wrong_basket = pose.copy()
    wrong_basket[1, 3] *= -1
    assert not check(wrong_basket)["inside"]
    assert not check(basket)["on_basket_floor"]  # Bottom on the table below the mesh floor.
    moved = pose.copy()
    moved[0, 3] += 0.005
    assert not check(pose, moved, pose)["settled"]


def test_mix_is_balanced_reproducible_and_uses_the_basket_colors(prints, capsys):
    args = [
        "generate",
        "color-sort",
        "--episodes",
        "7",
        "--prefill",
        "mixed",
        "--basket-order",
        "swapped",
        "--vary-handover",
        "--seed",
        "42",
    ]
    cli.main(args)
    scenes = json.loads(capsys.readouterr().out)
    cli.main(args)
    assert scenes == json.loads(capsys.readouterr().out)
    assert {s["regime"] for s in scenes} == set(layout.REGIMES)
    for scene in scenes:
        colors = scene["basket_colors"]
        assert colors == {"left": "blue", "right": "green"}
        blocks = list(scene["blocks"].values())
        for side in layout.SIDES:
            samples = [b for b in blocks if b["preloaded"] and b["basket"] == side]
            assert 2 <= len(samples) <= 4
            assert len({b["source_part"] for b in samples}) == len(samples)
        loose = [b for b in blocks if not b["preloaded"]]
        assert scene["block_count"] == len(loose)
        assert scene["shapes"] == [b["source_part"] for b in loose]
        assert all(b["color"] == colors[b["basket"]] for b in blocks)
        assert all((b["start_xy_m"][1] > 0) == (b["source_arm"] == "left") for b in loose)
        regime = scene["regime"]
        assert 1 <= len(loose) <= 4
        if regime == "multi_round":
            assert len(loose) in (3, 4)
        if regime == "single_side":
            assert len({b["source_arm"] for b in loose}) == 1
        if regime == "single_cross":
            assert len(loose) == 1 and scene["handover_dir"] in {"l2r", "r2l"}
        if regime == "crossed_swap":
            assert scene["handover_dir"] == "l2r+r2l"
        if regime.startswith("handover_"):
            assert scene["handover_dir"] == regime[-3:]
            assert len(loose) == 3
        baseline = make_scene("color-sort", 42, scene["ordinal"], None, layout.SortOptions(regime))
        assert np.max(abs(np.subtract(baseline.handover, scene["handover_xy_m"]))) <= 0.02
        assert baseline.handover != tuple(scene["handover_xy_m"])
        assert [list(b.start_xy) for b in baseline.loose] == [b["start_xy_m"] for b in loose]
    cli.main([*args, "--handover-blocks", "2"])
    for scene in json.loads(capsys.readouterr().out):
        if scene["regime"].startswith("handover_"):
            loose = [b for b in scene["blocks"].values() if not b["preloaded"]]
            assert scene["shapes"] == ["long_block", "wedge"]
            assert len({b["source_arm"] for b in loose}) == 1
            assert {b["basket"] for b in loose} == set(layout.SIDES)
    for args in (
        ["demo", "color-sort", "--replay"],
        ["generate", "push"],
        ["collect", "tangram", "--output", "unused"],
    ):
        with pytest.raises(SystemExit):
            cli.main([*args, "--regime", "mix"])


def _measurements(monkeypatch, scene):
    poses = {}
    for side, (x, y) in scene.baskets.items():
        poses[side + "_basket"] = np.eye(4)
        poses[side + "_basket"][:3, 3] = [x, y, TABLE_Z]
    actors = {}
    for i, b in enumerate(scene.blocks):
        actors[b.uid] = np.array([[i]])
        poses[b.uid] = np.eye(4)
        if b.yaw == 90:
            poses[b.uid][:2, :2] = [[0, -1], [1, 0]]
        poses[b.uid][:3, 3] = [*b.start_xy, TABLE_Z + (layout.FLOOR if b.preloaded else 0)]
    contacts = SimpleNamespace(held_ids={"left": set(), "right": set()}, update=lambda world: None)
    contacts.sensor = SimpleNamespace(get_actor_ids=actors.__getitem__)
    monkeypatch.setattr(scoring, "JawContacts", lambda world: contacts)
    monkeypatch.setattr(scoring, "pose", lambda world, uid: poses[uid].copy())
    return contacts, poses


def _observe(score, frames):
    for _ in range(frames):
        score.observe()


def _lift(score, blocks, poses, frames):
    for b in blocks:
        score.contacts.held_ids[b.side] = {score.ids[b.uid]}
        x, y = score.scene.baskets[b.side]
        poses[b.uid][:3, 3] = [x - 0.11, y, TABLE_Z + 0.12]
    _observe(score, frames - 1)
    for b in blocks:
        poses[b.uid][:2, 3] = b.drop_xy
    score.observe()


def _release(score, blocks, poses):
    for b in blocks:
        poses[b.uid][:3, 3] = [*b.drop_xy, TABLE_Z + layout.FLOOR]
    score.contacts.held_ids = {"left": set(), "right": set()}


@pytest.mark.parametrize("raised", [4, 5])
def test_sort_requires_full_lift_and_settling_times(prints, monkeypatch, raised):
    scene = make_scene("color-sort", 42, 0, sort=layout.SortOptions("same_side_pair", "single"))
    contacts, poses = _measurements(monkeypatch, scene)
    score = color_sort.SortScore(None, scene)
    _lift(score, scene.loose, poses, raised)
    _release(score, scene.loose, poses)
    _observe(score, 10)
    assert not score.report({"reached": True})["success"]
    score.observe()
    assert score.report({"reached": True})["success"] == (raised == 5)
    poses["blue_example"][0, 3] += 0.004
    score.observe()
    poses["blue_example"][0, 3] -= 0.004
    _observe(score, 11)
    assert not score.report({"reached": True})["placements"]["blue_example"]["valid"]


def test_handover_requires_synchronized_bars_and_two_distinct_wedge_grasps(prints, monkeypatch):
    with pytest.raises(ValueError, match="Sorting options"):
        agent.Backend("push", sort=layout.SortOptions())
    backend = agent.Backend(
        "color-sort", seed=42, sort=layout.SortOptions("handover_r2l", prefill="single")
    )
    backend.enable_step_budget()
    assert backend.step_limit == 240 * 30
    scene = backend.scene
    assert "centre" in backend.instruction
    assert scene.description()["blocks"]["green_wedge"]["source_part"] == "wedge"
    contacts, poses = _measurements(monkeypatch, scene)
    world = SimpleNamespace(
        drive=torch.zeros(1, 1),
        indices=[0],
        command=lambda target: None,
        joints=lambda: np.zeros(1),
        sim=SimpleNamespace(update=lambda **kw: None),
    )
    monkeypatch.setattr(agent, "open_world", lambda *args, **kw: nullcontext(world))
    with backend:
        assert backend.contacts is contacts
        assert "at least 11 ticks" in backend.describe()
        score = backend.score
    bars, wedge = scene.loose[:2], scene.loose[-1]
    _lift(score, bars, poses, 5)
    _release(score, bars, poses)
    _observe(score, 11)
    assert not score.report({"reached": True})["success"]
    uid = wedge.uid
    contacts.held_ids["right"] = {score.ids[uid]}
    poses[uid][:3, 3] = [*scene.handover, TABLE_Z + 0.12]
    _observe(score, 5)
    contacts.held_ids["right"].clear()
    poses[uid][2, 3] = TABLE_Z
    _observe(score, 10)
    assert not score.staged
    score.observe()
    assert score.staged == {uid}
    _release(score, [wedge], poses)
    _observe(score, 11)
    assert not score.report({"reached": True})["success"]
    _lift(score, [wedge], poses, 5)
    _release(score, [wedge], poses)
    _observe(score, 11)
    assert score.report({"reached": True})["success"]
    assert not score.report({"reached": False})["success"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native renderer uses CUDA")
def test_native_relay_uses_two_grasps_and_returns_home(prints):
    from alohamini_embodichain.runtime import FPS, host_drive_limits, open_world
    from alohamini_embodichain.tasks import rollout

    def box(size, centre):
        return trimesh.creation.box(size).apply_translation(centre)

    # A closed floor and four actual walls, with no dependency on the user's print kit.
    f = layout.FLOOR
    tray = [box([0.23, 0.15, f], [0, 0, f / 2])]
    for sign in (-1, 1):
        tray.append(box([0.004, 0.15, 0.085], [0.113 * sign, 0, 0.0425]))
        tray.append(box([0.222, 0.004, 0.085], [0, 0.073 * sign, 0.0425]))
    trimesh.util.concatenate(tray).export(prints.path("basket"))
    for part in ("long_block", "small_wedge"):
        prints.mesh(part).export(prints.path(part))
    options = layout.SortOptions("single_cross", prefill="single")
    scene = make_scene("color-sort", 42, 0, sort=options)
    samples = []
    with open_world(scene) as world:
        assert set(world.robot.joint_names) == set(world.names)
        assert {"wheel1", "wheel2", "wheel3"} <= set(world.robot.link_names)
        limits = host_drive_limits()
        np.testing.assert_allclose(
            world.robot.get_qvel_limits()[0, world.indices].cpu(),
            [limits["velocity"][n] for n in world.names],
        )
        assert limits["velocity"]["right_shoulder_lift"] == 2.48
        assert limits["effort"]["right_gripper"] == 1.57
        world.rgb = lambda: None
        result = rollout(world, scene, "color-sort", capture=lambda q, t, _: samples.append((q, t)))
        measured, applied = np.asarray(samples).transpose(1, 0, 2)
        np.testing.assert_allclose(measured[:, world.names.index("vertical_move")], 0.6, atol=0.001)
        assert (np.abs(np.diff(applied, axis=0)) * FPS <= world.velocity_limits + 1e-4).all()
        for side in ("left", "right"):
            i = world.names.index(f"{side}_gripper")
            closed = np.float32(scene.initial[world.names[i]])
            assert np.count_nonzero((applied[:, i] == closed) & (measured[:, i] < 0.1)) >= 5
    assert result["success"] and result["table_handover"] and result["return_to_start"]["reached"]
    assert [m["arms"] for m in result["moves"]] == [
        {"left": "blue_small_wedge"},
        {"right": "blue_small_wedge"},
    ]


def test_host_fields_round_trip_the_named_encoders_and_keep_the_measured_height():
    from alohamini_embodichain.coordinates import HostCoordinates
    from alohamini_embodichain.runtime import (
        FPS,
        MODEL,
        SUBSTEPS,
        control_step,
        host_initial_positions,
    )

    from alohamini.calibration.encoder import EncoderCalibration, HostPositionUnits
    from alohamini.datasets.record import state_names
    from alohamini.model.joint_spec import ModelJointSpecification

    spec = ModelJointSpecification.from_model(MODEL)
    pose = host_initial_positions()
    order = list(reversed(pose))
    host = HostCoordinates(MODEL, order, pose["vertical_move"])
    assert host.feature["names"] == state_names(MODEL)
    for side in ("left", "right"):
        assert np.degrees(pose[f"{side}_shoulder_lift"]) == pytest.approx(-2)
        assert np.degrees(pose[f"{side}_elbow_flex"]) == pytest.approx(2)
    pose.update(left_shoulder_pan=0.41, right_gripper=-0.55, right_wrist_yaw_joint=-0.22)
    targets = np.array([pose[name] for name in order], dtype=np.float32)
    state = targets.copy()
    state[order.index("vertical_move")] = 0.5993
    saved, sent, updates = [], [], []
    previous = targets.copy()
    previous[order.index("left_shoulder_pan")] -= 0.04
    world = SimpleNamespace(
        host_coordinates=host,
        drive=torch.tensor(previous[None]),
        indices=list(range(len(previous))),
        joints=lambda: state,
        rgb=lambda: None,
        command=sent.append,
        sim=SimpleNamespace(
            update=lambda step, render_final_step: updates.append((step, render_final_step))
        ),
    )
    control_step(
        world, targets, capture=lambda q, t, _: saved.append(host.frame(q, t)), viewer=True
    )
    assert len(saved) == 1
    assert updates == [(1, False)] * (SUBSTEPS - 1) + [(1, True)]
    frame = saved[0]
    np.testing.assert_array_equal(sent[-1], frame["simulation.target"])
    np.testing.assert_allclose(sent, np.linspace(previous, sent[-1], SUBSTEPS + 1)[1:], atol=1e-7)
    assert not np.array_equal(targets, sent[-1])
    step = 2 * np.pi / 4096
    shoulder = order.index("left_shoulder_lift")
    limits = host.velocity_limits(np.full(len(order), 2.48), FPS)
    assert limits[shoulder] / (FPS * step) == pytest.approx(53)
    names = state_names(MODEL)
    wire = dict(zip(names, frame["action"], strict=True))
    assert set(wire) == set(spec_row.host_field for spec_row in spec.joints.values()) | {
        "x.vel",
        "y.vel",
        "theta.vel",
    }
    np.testing.assert_array_equal(frame["action"][-4:], [0, 0, 0, 600])
    assert frame["observation.state"][-1] == pytest.approx(599.3)
    assert wire["arm_left_shoulder_lift.pos"] < 0 < wire["arm_right_elbow_flex.pos"]
    assert wire["arm_left_gripper.pos"] == 0 < wire["arm_right_gripper.pos"] < 100
    for field, profile in host.description["arms"].items():
        units = HostPositionUnits(**profile["units"])
        encoder = EncoderCalibration(**profile["encoder"])
        recovered = encoder.position_from_tick(units.to_tick(float(wire[field])))
        assert np.float32(recovered) == sent[-1][order.index(profile["joint"])]
        assert recovered == pytest.approx(pose[profile["joint"]], abs=np.pi / 4096)
    for edge in (0, 1):
        end = targets.copy()
        for i, name in enumerate(order):
            if name != "vertical_move":
                end[i] = spec.joints[name].command_limits[edge]
        drive = host.drive_target(end)
        np.testing.assert_array_equal(host.drive_target(drive), drive)
        for i, name in enumerate(order):
            if name != "vertical_move":
                lo, hi = spec.joints[name].command_limits
                assert np.float32(lo) <= drive[i] <= np.float32(hi)
    for name in ("vertical_move", "right_elbow_flex", "left_shoulder_lift"):
        bad = targets.copy()
        bad[order.index(name)] = 0
        with pytest.raises(ValueError, match="lift|command"):
            host.frame(state, bad)


def test_four_camera_collect_retries_same_regime_and_reads_back_video(
    prints, tmp_path, monkeypatch
):
    from alohamini_embodichain import collection
    from alohamini_embodichain.cameras import MOUNTS
    from alohamini_embodichain.manipulation import UnreachablePose
    from alohamini_embodichain.runtime import MODEL, World

    from alohamini.calibration.joint_space import StandardJointSpace
    from alohamini.datasets.record import state_names
    from alohamini.datasets.tools import check_dataset
    from alohamini.learning.lerobot import LeRobotSource

    root = tmp_path / "color"
    names = list(StandardJointSpace.from_model(MODEL).joints)
    attempts = []
    ticks = []

    def sensor(config):
        k = list(MOUNTS).index(config.uid)

        def update(*, fetch_only):
            assert fetch_only and ticks[-1] == [0, 1, 2, 3]

        def data():
            shade = 20 * len(attempts) + 30 * k + (len(ticks) - 1) % 3 * 6
            return {"color": torch.full((1, 480, 640, 4), shade, dtype=torch.uint8)}

        return SimpleNamespace(is_attached=True, group_ids=[k], update=update, get_data=data)

    world = SimpleNamespace(
        sim=SimpleNamespace(add_sensor=sensor, render_camera_group=ticks.append)
    )

    def rollout(world, scene, task, *, capture):
        attempts.append(scene)
        assert list(world.rgb_cameras) == list(MOUNTS)
        q = np.array([scene.initial[name] for name in names], dtype=np.float32)
        for _ in range(3):
            capture(q, q, World.rgb(world))
        if len(attempts) == 1:
            raise UnreachablePose("unreachable pickup")
        return {**scene.description(), "success": True, "frames": 3}

    monkeypatch.setattr(collection, "open_world", lambda *a, **kw: nullcontext(world))
    monkeypatch.setattr(collection, "rollout", rollout)
    assert (
        cli.main(
            [
                "collect",
                "color-sort",
                "--seed",
                "36",
                "--episodes",
                "2",
                "--max-attempts",
                "2",
                "--output",
                str(root),
            ]
        )
        == 0
    )
    first, retry, second = attempts
    assert len(ticks) == 9
    assert first.regime == retry.regime != second.regime
    assert [b.uid for b in first.blocks] == [b.uid for b in retry.blocks]
    assert first.loose[0].start_xy != retry.loose[0].start_xy
    assert check_dataset(root, decode_images=True)["valid"]
    meta = json.loads((root / "meta/simulation.json").read_text())
    assert meta["coordinate_system"] == "host_reference"
    assert meta["host"]["fixed_targets"]["lift_axis.height_mm"] == 600
    assert all(e["initial_joint_positions"] == first.initial for e in meta["episodes"])
    assert [s["ordinal"] for s in meta["episodes"]] == [0, 1]
    assert [s["options"]["variation"] for s in meta["episodes"]] == [1, 0]
    assert meta["rejected_attempts"][0]["ordinal"] == 0
    assert meta["rejected_attempts"][0]["reason"] == "unreachable pickup"
    info = json.loads((root / "meta/info.json").read_text())
    assert info["total_frames"] == 6 and info["fps"] == 30
    assert info["features"]["action"]["names"] == state_names(MODEL)
    assert info["features"]["simulation.qpos"]["names"] == names
    source = LeRobotSource(root, info, allow_unannotated=True)
    assert source.cameras == list(MOUNTS)
    assert len(list(root.rglob("*.mp4"))) == 8
    for n in (0, 1):
        rows, _, _ = source.read_episode(n, ["action", "observation.state", "simulation.target"])
        for i, row in enumerate(rows):
            assert row["action"][-1] == 600
            assert row["simulation.target"][names.index("vertical_move")] == pytest.approx(0.60)
            for k, camera in enumerate(MOUNTS):
                image = source.image(row[f"observation.images.{camera}"], camera)
                assert image.shape == (480, 640, 3)
                assert image.mean() == pytest.approx(20 * (n + 2) + 30 * k + i * 6, abs=3)


def test_optical_camera_rig_requires_the_correct_mount_and_distorts_fisheye(tmp_path):
    from alohamini_embodichain.cameras import MOUNTS, RobotCameras

    bundled = RobotCameras()
    assert set(bundled.distorted) == set(MOUNTS)
    for name in MOUNTS:
        assert bundled.definitions[name]["intrinsics"]["status"] == "accepted_model_default"
        assert bundled.definitions[name]["T_body_camera_optical"][2][3] == pytest.approx(0.015)
        assert bundled.configs[name]["extrinsics"].eye[2] >= 0.020

    path = tmp_path / "rig.json"
    definitions = {
        name: {
            **spec,
            "intrinsics": {**spec["intrinsics"], "D": [0.0] * 5, "distortion_model": "plumb_bob"},
        }
        for name, spec in bundled.definitions.items()
    }
    front = definitions["forward"]
    front["intrinsics"].update(distortion_model="equidistant", D=[0] * 4)
    path.write_text(json.dumps({"cameras": list(definitions.values())}))
    rig = RobotCameras(path)
    assert set(rig.distorted) == {"forward"}
    frames = {name: np.zeros((480, 640, 3), dtype=np.uint8) for name in MOUNTS}
    frames["forward"][50:110] = 255
    warped = rig.images(frames)
    assert not np.array_equal(warped["forward"], frames["forward"])
    assert warped["wrist_left"] is frames["wrist_left"]
    front["body"] = "right_camera"
    path.write_text(json.dumps({"cameras": list(definitions.values())}))
    with pytest.raises(ValueError, match="front_camera"):
        RobotCameras(path)


def test_camera_rig_supports_workspace_default_and_calibration_directory(tmp_path, monkeypatch):
    import shutil

    import yaml
    from alohamini_embodichain.cameras import MOUNTS, RobotCameras

    from alohamini.calibration.camera_info import (
        bundled_camera_calibration_dir,
        load_camera_info_document,
    )

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    bundled_dir = bundled_camera_calibration_dir("alohamini2pro")
    assert bundled_dir is not None

    # Empty workspace falls back cleanly to bundled defaults.
    default_rig = RobotCameras("default")
    dir_rig = RobotCameras(bundled_dir)
    assert default_rig.definitions == dir_rig.definitions

    # Local workspace pair overrides only that camera, including 4-coeff plumb_bob.
    ws_cam = tmp_path / "calibration" / "cameras"
    (ws_cam / "intrinsics").mkdir(parents=True)
    (ws_cam / "extrinsics").mkdir(parents=True)
    local_intr = load_camera_info_document(bundled_dir / "intrinsics" / "forward.yaml")
    local_intr["status"] = "accepted_local_override"
    local_intr["camera_matrix"]["data"][0] = 399.0
    local_intr["camera_matrix"]["data"][4] = 399.0
    local_intr["distortion_coefficients"]["data"] = [-0.25, 0.05, 0.0, 0.0]
    (ws_cam / "intrinsics" / "forward.yaml").write_text(yaml.safe_dump(local_intr))
    shutil.copyfile(
        bundled_dir / "extrinsics" / "forward.yaml", ws_cam / "extrinsics" / "forward.yaml"
    )
    overridden = RobotCameras("default")
    assert overridden.definitions["forward"]["intrinsics"]["K"][0][0] == pytest.approx(399.0)
    assert len(overridden.definitions["forward"]["intrinsics"]["D"]) == 4
    assert overridden.definitions["chest"] == default_rig.definitions["chest"]

    # Incomplete local pair must fail fast rather than mixing local and bundled files.
    (ws_cam / "extrinsics" / "forward.yaml").unlink()
    with pytest.raises(ValueError, match="incomplete local calibration"):
        RobotCameras("default")

    # Explicit directory rejects non-accepted candidate intrinsics.
    custom = tmp_path / "custom_cal"
    shutil.copytree(bundled_dir, custom)
    cand = load_camera_info_document(custom / "intrinsics" / "chest.yaml")
    cand["status"] = "candidate_intrinsics_requires_review"
    (custom / "intrinsics" / "chest.yaml").write_text(yaml.safe_dump(cand))
    with pytest.raises(ValueError, match="non-accepted"):
        RobotCameras(custom)
    assert set(MOUNTS) == set(overridden.definitions)


def test_sort_score_optional_flags_allow_policy_order_while_requiring_physical_handover(
    prints, monkeypatch
):
    scene = make_scene("color-sort", 42, 0, sort=layout.SortOptions("handover_r2l", "single"))
    contacts, poses = _measurements(monkeypatch, scene)
    score = color_sort.SortScore(None, scene, strict_order=False, require_sync=False)
    bars, wedge = scene.loose[:2], scene.loose[-1]
    # Perform wedge handover first, then sort the two bars sequentially.
    contacts.held_ids["right"] = {score.ids[wedge.uid]}
    poses[wedge.uid][:3, 3] = [*scene.handover, TABLE_Z + 0.12]
    _observe(score, 5)
    contacts.held_ids["right"].clear()
    poses[wedge.uid][2, 3] = TABLE_Z
    _observe(score, 11)
    assert score.staged == {wedge.uid}
    for block in (wedge, bars[0], bars[1]):
        _lift(score, [block], poses, 5)
        _release(score, [block], poses)
        _observe(score, 11)
    assert score.report({"reached": True})["success"]


def test_collection_recipe_reserves_retries_and_publishes_complete_splits(tmp_path, monkeypatch):
    from alohamini_embodichain import recipe

    real = tmp_path / "source"
    (real / "meta").mkdir(parents=True)
    (real / "meta/info.json").write_text('{"total_episodes": 5}')
    source = dict(name="real", path="source", episode_range=[1, 4], weight=0.7)
    train = dict(
        name="train",
        task="color-sort",
        seed=3,
        episodes=5,
        weight=0.3,
        regimes={"multi_round": 2, "handover_r2l": 1},
        handover_blocks=2,
        prefill="mixed",
    )
    validation = dict(
        name="cross",
        task="color-sort",
        split="validation",
        seed=3,
        episodes=1,
        ordinal=4,
        regimes={"handover_r2l": 1},
    )
    data = dict(
        schema_version=1,
        max_attempts=2,
        jobs=[train, validation],
        cameras="alohamini4",
        camera_rig="default",
        coordinates="host",
        real_sources=[source],
    )
    path, output = tmp_path / "jobs.json", tmp_path / "batch"
    args = ["collect", "--recipe", str(path), "--output", str(output)]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Overlapping"):
        cli.main(args)
    retry_overlap = {
        "schema_version": 1,
        "max_attempts": 2,
        "jobs": [
            {"name": "p1", "task": "push", "seed": 1, "episodes": 2, "ordinal": 0},
            {"name": "p2", "task": "push", "seed": 1, "episodes": 1, "ordinal": 3},
        ],
    }
    path.write_text(json.dumps(retry_overlap))
    with pytest.raises(ValueError, match="Overlapping"):
        cli.main(args)
    with pytest.raises(SystemExit):
        cli.main([*args, "--seed", "0"])
    validation["ordinal"] = 5
    path.write_text(json.dumps(data))
    fail = True

    def fake_collect(root, **options):
        assert not output.exists()
        assert (
            options["cameras"] == "alohamini4"
            and options["camera_rig"] == "default"
            and options["coordinates"] == "host"
        )
        root.mkdir()
        if root.name == "train":
            assert options["sort"].prefill == "mixed"
            assert options["regimes"].count("multi_round") == 3
            assert options["regimes"].count("handover_r2l") == 2
            assert options["sort"].handover_blocks == 2
        elif fail:
            raise RuntimeError("bad trial")
        return {"dataset": str(root), "episodes": options["episodes"]}

    monkeypatch.setattr(recipe, "collect", fake_collect)
    with pytest.raises(RuntimeError, match="bad trial"):
        cli.main(args)
    assert not output.exists()
    fail = False
    assert cli.main(args) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["real_sources"] == [{**source, "split": "train", "path": str(real)}]
    assert [entry["dataset"] for entry in manifest["simulation"]] == ["train", "cross"]
    assert manifest["simulation"][1]["split"] == "validation"
    assert manifest["simulation"][0]["weight"] == 0.3


def test_demo_from_dataset_reproduces_exact_recorded_episode(prints, tmp_path, monkeypatch, capsys):
    from alohamini_embodichain import runtime, scene, tasks

    meta_dir = tmp_path / "sim_color" / "meta"
    meta_dir.mkdir(parents=True)
    metadata = {
        "format": "alohamini-embodichain-v1",
        "episodes": [
            {
                "episode_index": 0,
                "task": "push",
                "seed": 7,
                "ordinal": 2,
            },
            {
                "episode_index": 1,
                "task": "color-sort",
                "seed": 42,
                "ordinal": 3,
                "options": {
                    "regime": "handover_r2l",
                    "prefill": "mixed",
                    "basket_order": "swapped",
                    "handover_blocks": 2,
                    "vary_handover": True,
                    "variation": 2,
                },
            },
        ],
    }
    meta_path = meta_dir / "simulation.json"
    meta_path.write_text(json.dumps(metadata))

    captured = []
    monkeypatch.setattr(runtime, "open_world", lambda *a, **kw: nullcontext(object()))

    def fake_make_scene(task, seed, ordinal, asset_dir=None, sort=None):
        captured.append((task, seed, ordinal, sort))
        return SimpleNamespace(description=dict)

    monkeypatch.setattr(scene, "make_scene", fake_make_scene)
    monkeypatch.setattr(tasks, "rollout", lambda *a, **kw: {"success": True})

    # Accepts dataset directory and reproduces full SortOptions including variation.
    assert (
        cli.main(
            [
                "demo",
                "--from-dataset",
                str(tmp_path / "sim_color"),
                "--episode",
                "1",
                "--headless",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == {"success": True}
    assert captured[-1] == (
        "color-sort",
        42,
        3,
        layout.SortOptions(
            regime="handover_r2l",
            prefill="mixed",
            basket_order="swapped",
            handover_blocks=2,
            vary_handover=True,
            variation=2,
        ),
    )

    # Accepts direct meta/simulation.json path and defaults to episode 0.
    assert cli.main(["demo", "--from-dataset", str(meta_path), "--headless"]) == 0
    capsys.readouterr()
    assert captured[-1] == ("push", 7, 2, None)

    # Rejects missing episode and conflicting manual layout flags.
    with pytest.raises(ValueError, match="Episode 9 not found"):
        cli.main(["demo", "--from-dataset", str(meta_path), "--episode", "9", "--headless"])
    for bad in (
        ["demo", "--headless"],
        ["demo", "color-sort", "--episode", "0", "--headless"],
        ["demo", "color-sort", "--from-dataset", str(meta_path), "--headless"],
        ["demo", "--from-dataset", str(meta_path), "--seed", "1", "--headless"],
        ["demo", "--from-dataset", str(meta_path), "--regime", "mix", "--headless"],
    ):
        with pytest.raises(SystemExit):
            cli.main(bad)

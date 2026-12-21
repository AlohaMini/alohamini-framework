import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from alohamini_embodichain.replay import ObjectTrack, replay_episode


class Robot:
    joint_names = ["right_wrist_roll", "vertical_move", "left_shoulder_lift"]

    def __init__(self):
        self.writes = []

    def get_qpos_limits(self, *, joint_ids):
        return torch.tensor([[[-np.pi, np.pi], [0.0, 0.6], [-3.5, 0.02]]])[:, joint_ids]

    def set_qpos(self, pose, *, joint_ids, target):
        assert not target
        self.writes.append((joint_ids, pose[0].tolist()))


class Prop:
    def __init__(self):
        self.pose = None
        self.visible = None

    def set_local_pose(self, pose):
        self.pose = pose[0].tolist()

    def set_visible(self, visible):
        self.visible = visible


@pytest.fixture
def world():
    robot = Robot()
    units = ["rad", "m", "rad"]
    joints = {n: SimpleNamespace(unit=u) for n, u in zip(robot.joint_names, units, strict=True)}
    prop = Prop()
    sim = SimpleNamespace(render_frame=nullcontext, get_visual_object={"piece": prop}.get)
    return SimpleNamespace(robot=robot, space=SimpleNamespace(joints=joints), objects={}, sim=sim)


def test_closed_viewer_interrupts_replay_before_the_first_write(world):
    world.sim.sleep = lambda _: None
    world.sim.is_viewer_open = False
    with pytest.raises(RuntimeError, match="Viewer closed"):
        replay_episode(
            world,
            timestamps_s=[0.0],
            joint_names=world.robot.joint_names,
            qpos=[[0, 0, 0]],
            viewer=True,
        )
    assert not world.robot.writes


def test_source_clock_and_encoder_branch_are_shared_with_visible_objects(world):
    # The shoulder has travel below -pi. Its encoder crossed the representation seam.
    names = ["left_shoulder_lift", "right_wrist_roll", "vertical_move"]
    positions = [[-3.12, -2.0, 0.1], [3.13, -0.2, 0.12], [3.08, 1.8, 0.15]]
    track = [[1, 2, 3, 0, 0, 0, 1], [np.nan] * 7, [3, 4, 5, 0, 1, 0, 0]]
    prop = world.sim.get_visual_object("piece")
    events = []

    def capture(i, t):
        events.append((i, t, world.robot.writes[-1][1], prop.visible, prop.pose[:3]))

    report = replay_episode(
        world,
        timestamps_s=[10, 10.12, 10.28],
        joint_names=names,
        qpos=positions,
        objects={"piece": ObjectTrack(track, [True, False, True])},
        on_frame=capture,
    )
    assert [e[:2] for e in events] == [(0, 10), (1, 10.12), (2, 10.28)]
    assert world.robot.writes[0][0] == [2, 0, 1]
    assert [e[2][0] for e in events] == pytest.approx([-3.12, 3.13 - np.pi * 2, 3.08 - np.pi * 2])
    assert [e[3] for e in events] == [True, False, True]
    assert events[-1][4] == [3, 4, 5]
    assert report["observed_wrist_excursions"]["right_wrist_roll"]["span_rad"] == pytest.approx(3.8)
    assert report["mode"] == "kinematic_replay" and "success" not in report


@pytest.mark.parametrize(
    ("times", "positions", "message"),
    [
        ([0, 0.03], [[3.12, 0, -1], [-3.12, 0, -1]], "continuous branch"),
        ([0, 0.03], [[0.1, 0, -1], [0.2, 0.601, -1]], "vertical_move"),
        ([0, 0.03], [[0.1, 0, -1], [0.2, 0, np.nan]], "non-finite"),
        ([0, 0], [[0.1, 0, -1], [0.2, 0, -1]], "strictly increasing"),
    ],
)
def test_invalid_episode_fails_before_first_motion(world, times, positions, message):
    with pytest.raises(ValueError, match=message):
        replay_episode(
            world, timestamps_s=times, joint_names=world.robot.joint_names, qpos=positions
        )
    assert not world.robot.writes


def test_resampling_preserves_endpoint_and_does_not_bridge_occlusion(world):
    prop = world.sim.get_visual_object("piece")
    q = [0, 0, 0, 1]
    source = [[0, 0, 0, *q], [2, 0, 0, 0, 0, 0, -1], [np.nan] * 7]
    events = []
    replay_episode(
        world,
        timestamps_s=[0, 1, 1.7],
        joint_names=world.robot.joint_names,
        qpos=[[0, 0, -1], [1, 0.1, -2], [2, 0.2, -3]],
        objects={"piece": ObjectTrack(source, [True, True, False])},
        fps=2,
        on_frame=lambda i, t: events.append(
            (t, prop.visible, prop.pose.copy(), world.robot.writes[-1][1])
        ),
    )
    assert [e[0] for e in events] == [0, 0.5, 1, 1.5, 1.7]
    assert [e[1] for e in events] == [True, True, True, False, False]
    assert events[1][2] == [1, 0, 0, *q]
    assert events[1][3] == pytest.approx([0.5, 0.05, -1.5])


@pytest.fixture
def replay_bundle(tmp_path):
    from alohamini_embodichain.runtime import MODEL

    from alohamini.model import get_robot_model
    from alohamini.simulation.assets.provenance import file_sha256

    revision = get_robot_model(MODEL).asset_revision
    bundle = tmp_path / "color-sort" / "recording"
    bundle.mkdir(parents=True)
    for name in ["table.glb", "piece.glb"]:
        (bundle / name).write_bytes(name.encode())
    motion = dict(
        robot_model=MODEL,
        model_asset_revision=revision,
        table_height_m=0.718,
        dataset="example",
        episode=7,
        timestamps_s=[0, 0.1],
        joint_names=Robot.joint_names,
        qpos=[[0, 0.293, -1], [0, 0.294, -1]],
        object_names=["piece"],
        object_poses=np.tile([0, 0, 0.718, 0, 0, 0, 1], (2, 1, 1)),
        object_visible=[[True], [True]],
    )
    np.savez(bundle / "motion.npz", **motion)
    table = np.eye(4)
    table[2, 3] = motion["table_height_m"]
    spec = dict(
        format="alohamini-tabletop-replay-v2",
        robot_model=MODEL,
        model_asset_revision=revision,
        task="color-sort",
        dataset="example",
        episode=7,
        frame_count=2,
        environment="table.glb",
        motion="motion.npz",
        objects={"piece": "piece.glb"},
        T_base_from_table=table.tolist(),
        cameras={
            "forward": dict(
                T_camera_from_table=np.eye(4).tolist(),
                size=[640, 480],
                intrinsics=[370, 370, 320, 240],
            )
        },
        sha256={p.name: file_sha256(p) for p in bundle.iterdir()},
    )
    manifest = bundle / "recording.json"
    manifest.write_text(json.dumps(spec))
    return bundle, spec, motion


def test_printed_demo_loads_one_episode_and_rejects_a_mixed_bundle(
    replay_bundle, world, monkeypatch, capsys
):
    from alohamini_embodichain import runtime
    from alohamini_embodichain.cli import main
    from alohamini_embodichain.recorded_scene import RecordedScene

    bundle, spec, motion = replay_bundle
    manifest = bundle / "recording.json"
    monkeypatch.setattr(runtime, "open_world", lambda **kwargs: nullcontext(world))
    command = [
        "demo",
        "color-sort",
        "--replay",
        "--asset-dir",
        str(bundle.parents[1]),
        "--headless",
    ]
    assert main(command) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["episode"] == 7 and result["frames"] == 2
    assert world.sim.get_visual_object("piece").visible
    # A low lift position is valid in both revisions. Never infer the zero from qpos.
    np.testing.assert_allclose([pose for _, pose in world.robot.writes], motion["qpos"])
    manifest.write_text(json.dumps(dict(spec, episode=9)))
    with pytest.raises(ValueError, match="different episodes"):
        main(command)
    assert len(world.robot.writes) == 2
    manifest.write_text(json.dumps(spec))
    (bundle / "table.glb").write_bytes(b"another layout")
    with pytest.raises(ValueError, match="does not match this episode"):
        RecordedScene.load("color-sort", bundle)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (dict(format="alohamini-tabletop-replay-v1"), "replay v2"),
        (dict(model_asset_revision=None), "model_asset_revision"),
        (dict(robot_model="another-model"), "robot_model"),
        (dict(T_base_from_table=np.eye(4).tolist()), "table height"),
        (dict(model_asset_revision=7), "model_asset_revision"),
    ],
)
def test_replay_rejects_inconsistent_manifest(replay_bundle, changes, message):
    from alohamini_embodichain.recorded_scene import RecordedScene

    bundle, spec, _ = replay_bundle
    (bundle / "recording.json").write_text(json.dumps(dict(spec, **changes)))
    with pytest.raises(ValueError, match=message):
        RecordedScene.load("color-sort", bundle)


@pytest.mark.parametrize("legacy", [True, False])
def test_relabeling_old_motion_cannot_shift_lift_silently(replay_bundle, legacy):
    from alohamini_embodichain.cli import main

    from alohamini.simulation.assets.provenance import file_sha256

    bundle, spec, motion = replay_bundle
    if legacy:
        del motion["model_asset_revision"]
    else:
        motion["model_asset_revision"] -= 1
    np.savez(bundle / "motion.npz", **motion)
    spec["sha256"]["motion.npz"] = file_sha256(bundle / "motion.npz")
    (bundle / "recording.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="asset.revision"):
        main(["demo", "color-sort", "--recording", str(bundle), "--headless"])


@pytest.mark.parametrize("replay", [False, True])
def test_demo_waits_for_window_close_after_the_final_frame(monkeypatch, capsys, replay):
    from alohamini_embodichain import recorded_scene, runtime, scene, tasks
    from alohamini_embodichain.cli import main

    sim = SimpleNamespace(is_viewer_open=True, sim_config=SimpleNamespace(web=True))
    sim.sleep = lambda _: setattr(sim, "is_viewer_open", False)
    world = SimpleNamespace(sim=sim)
    monkeypatch.setattr(runtime, "open_world", lambda *args, **kw: nullcontext(world))
    if replay:
        recording = SimpleNamespace(play=lambda world, viewer: {"frames": 1})
        monkeypatch.setattr(recorded_scene.RecordedScene, "load", lambda *_: recording)
        assert main(["demo", "color-sort", "--replay"]) == 0
        assert json.loads(capsys.readouterr().out)["frames"] == 1
    else:
        monkeypatch.setattr(scene, "make_scene", lambda *_: object())
        monkeypatch.setattr(tasks, "rollout", lambda *args, **kw: {"success": True})
        assert main(["demo", "color-sort"]) == 0
        assert json.loads(capsys.readouterr().out)["success"]
    assert not sim.is_viewer_open


def test_printed_demo_defaults_to_physics_and_reports_failed_grasps(monkeypatch, capsys):
    from alohamini_embodichain import runtime, scene, tasks
    from alohamini_embodichain.cli import main

    layout = object()
    world = object()
    monkeypatch.setattr(scene, "make_scene", lambda *args: layout)
    monkeypatch.setattr(runtime, "open_world", lambda layout, **kwargs: nullcontext(world))

    def missed_grasp(actual_world, actual_layout, task, *, viewer):
        assert (actual_world, actual_layout, task, viewer) == (world, layout, "color-sort", False)
        return {"mode": "physics", "success": False}

    monkeypatch.setattr(tasks, "rollout", missed_grasp)
    assert main(["demo", "color-sort", "--headless"]) == 1
    assert not json.loads(capsys.readouterr().out)["success"]

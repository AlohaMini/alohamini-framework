import json
import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from alohamini_embodichain.manipulation import Manipulation
from alohamini_embodichain.runtime import FPS
from alohamini_embodichain.viewer import open_task_viewer, wait_for_viewer_close


@pytest.fixture
def sim():
    window = Mock()
    world = SimpleNamespace(get_windows=Mock(return_value=window))
    return SimpleNamespace(
        viewer=window,
        get_world=lambda: world,
        sim_config=SimpleNamespace(web=False),
        is_viewer_open=True,
        open_viewer=lambda: True,
        update=Mock(),
        sleep=Mock(),
    )


def test_headless_simulation_selects_sdl_only_for_the_world_lifetime(monkeypatch):
    from alohamini_embodichain import runtime

    for name in ("DISPLAY", "WAYLAND_DISPLAY", "SDL_VIDEODRIVER"):
        monkeypatch.delenv(name, raising=False)

    def initialize(*args):
        assert os.environ["SDL_VIDEODRIVER"] == "dummy"
        raise RuntimeError("test initialization")

    monkeypatch.setattr(runtime, "SimulationManager", initialize)
    with (
        pytest.raises(ValueError, match="Physics-only"),
        runtime.open_world(camera=True, physics_only=True),
    ):
        pass
    with pytest.raises(RuntimeError, match="test initialization"), runtime.open_world(camera=True):
        pytest.fail("simulation should not start")
    assert "SDL_VIDEODRIVER" not in os.environ
    with pytest.raises(RuntimeError, match="desktop display"), runtime.open_world(viewer=True):
        pytest.fail("the viewer requires a display")
    monkeypatch.setenv("DISPLAY", ":1")
    with runtime.display_backend(viewer=True):
        assert "SDL_VIDEODRIVER" not in os.environ
    monkeypatch.setenv("SDL_VIDEODRIVER", "offscreen")
    with runtime.display_backend(viewer=False):
        assert os.environ["SDL_VIDEODRIVER"] == "offscreen"


def test_demo_recording_views_preserve_the_manifest_and_workspace_optics():
    from alohamini_embodichain import black_studio, runtime
    from alohamini_embodichain.video import demo_camera

    for name in ("front_oblique_3p", "behind_3p"):
        camera = demo_camera(None, name)
        spec = black_studio.recommended_camera(name)
        assert camera.size == (1920, 1080)
        np.testing.assert_allclose(camera.eye_m, spec["eye"])
        np.testing.assert_allclose(camera.look_at_m, spec["target"])
        fov = 2 * np.arctan(camera.size[1] / (2 * camera.focal_px))
        assert np.rad2deg(fov) == pytest.approx(spec["fovy_deg"])
    for scene in (None, SimpleNamespace(studio=black_studio)):
        source = runtime.workspace_camera(scene)
        head = demo_camera(scene, "head")
        assert head.size == (1280, 960)
        assert head.eye_m == source.eye_m and head.look_at_m == source.look_at_m
        assert head.focal_px / head.size[1] == pytest.approx(source.focal_px / source.size[1])


def test_studio_cameras_frame_tangram_and_color_sort_workspaces():
    from alohamini_embodichain import black_studio
    from alohamini_embodichain.color_sort.layout import OUTER_HALF_XY, RIM
    from alohamini_embodichain.runtime import BASE_XYZ
    from alohamini_embodichain.scene import TABLE_Z
    from alohamini_embodichain.tangram import BOARD_XY
    from alohamini_embodichain.video import demo_camera

    studio = SimpleNamespace(studio=black_studio)
    basket_x = BASE_XYZ[0] + 0.535
    baskets = np.array(
        [
            [basket_x + dx, by + dy, TABLE_Z + dz]
            for by in (0.168, -0.168)
            for dx in (-OUTER_HALF_XY[0], OUTER_HALF_XY[0])
            for dy in (-OUTER_HALF_XY[1], OUTER_HALF_XY[1])
            for dz in (0.0, RIM)
        ]
    )
    tangram_board = np.array(
        [
            [BOARD_XY[0] + dx, BOARD_XY[1] + dy, TABLE_Z + dz]
            for dx in (-0.045, 0.045)
            for dy in (-0.1175, 0.1175)
            for dz in (0.0, 0.057)
        ]
    )
    points = np.vstack([baskets, tangram_board])
    up = np.array([0.0, 0.0, 1.0])
    for name in ("front_oblique_3p", "behind_3p", "head"):
        cam = demo_camera(studio, name)
        eye, target = np.asarray(cam.eye_m), np.asarray(cam.look_at_m)
        fwd = target - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        rel = points - eye
        depth = rel @ fwd
        assert (depth > 0).all()
        u = cam.focal_px * (rel @ right) / depth + (cam.size[0] - 1) / 2
        v = cam.focal_px * (rel @ down) / depth + (cam.size[1] - 1) / 2
        assert (u >= 0).all() and (u <= cam.size[0] - 1).all(), f"{name} clips horizontally"
        assert (v >= 0).all() and (v <= cam.size[1] - 1).all(), f"{name} clips vertically"


@pytest.mark.parametrize("task", ["reach", "color-sort"])
def test_headless_demo_records_pre_action_rgb_at_the_control_rate(
    task, tmp_path, monkeypatch, capsys, sim
):
    import av
    from alohamini_embodichain import cli, color_sort, runtime, scene, tasks

    from alohamini.datasets.video import inspect_video

    path = tmp_path / "nested" / "demo.mp4"
    goal = np.array([0.30, -0.18, 0.88])
    command = Mock()
    world = SimpleNamespace(
        sim=sim,
        camera=SimpleNamespace(cfg=SimpleNamespace(width=32, height=24)),
        drive=torch.zeros(1, 1),
        indices=[0],
        joints=lambda: np.zeros(1),
        rgb=lambda: np.full((24, 32, 3), [200, 0, command.call_count * 10], np.uint8),
        command=command,
        block_xyz=lambda: np.array([0.30, -0.18, 0.78]),
        tcp_xyz=lambda: goal,
    )
    opened = Mock(return_value=nullcontext(world))
    monkeypatch.setattr(runtime, "open_world", opened)
    monkeypatch.setattr(scene, "make_scene", lambda *_: SimpleNamespace(description=dict))
    monkeypatch.setattr(tasks, "_trajectory", lambda *_: (np.zeros(1), np.zeros((1, 1)), goal))

    def failed_grasp(world, scene, *, capture, viewer):
        motion = Manipulation(world, capture=capture, viewer=viewer)
        motion.hold(3 / FPS)
        return {"frames": motion.frames, "success": False}

    monkeypatch.setattr(color_sort, "rollout", failed_grasp)
    args = ["demo", task, "--headless", "--record", str(path)]
    camera, frames = "front_oblique_3p", round(0.6 * FPS)
    if task == "color-sort":
        camera, frames = "left_wrist", 3
        args.extend(["--camera", camera])
    assert cli.main(args, standalone=True) == (0 if task == "reach" else 1)
    assert not opened.call_args.kwargs["viewer"]
    assert not opened.call_args.kwargs["physics_only"]
    selected = opened.call_args.kwargs["camera"]
    if task == "reach":
        assert selected.size == (1920, 1080)
    else:
        assert selected == camera
    result = json.loads(capsys.readouterr().out)
    assert command.call_count == result["frames"] == frames
    assert result["video"] == {
        "path": str(path),
        "camera": camera,
        **inspect_video(path, decode=True),
    }
    assert result["video"]["fps"] == FPS and result["video"]["frames"] == frames
    with av.open(str(path)) as container:
        colors = [f.to_ndarray(format="rgb24")[0, 0] for f in container.decode(video=0)]
    np.testing.assert_allclose(colors, [[200, 0, i * 10] for i in range(frames)], atol=5)


@pytest.mark.parametrize("standalone", [True, False])
def test_only_a_standalone_headless_demo_can_disable_the_process_renderer(monkeypatch, standalone):
    from alohamini_embodichain import cli, runtime, scene

    monkeypatch.setattr(scene, "make_scene", lambda *args: object())

    def check_selected_renderer(*args, **kwargs):
        assert kwargs["physics_only"] is standalone
        raise RuntimeError("renderer checked")

    monkeypatch.setattr(runtime, "open_world", check_selected_renderer)
    with pytest.raises(RuntimeError, match="renderer checked"):
        cli.main(["demo", "color-sort", "--headless"], standalone=standalone)


def test_demo_video_rejects_invalid_combinations_and_discards_partial_output(tmp_path, monkeypatch):
    from alohamini_embodichain import cli, runtime, tasks

    existing = tmp_path / "existing.mp4"
    existing.write_bytes(b"old video")
    path = tmp_path / "demo.mp4"
    for args in (
        ["--record", str(existing)],
        ["--record", "file.avi"],
        ["--camera", "head"],
        ["--record", str(path), "--replay"],
        ["--record", str(path), "--recording", "source"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(["demo", "tangram", "--headless", *args])
        assert exc.value.code == 2
    assert existing.read_bytes() == b"old video"

    def wrong_size(*args, capture, viewer):
        capture(None, None, np.zeros((24, 32, 3), np.uint8))
        capture(None, None, np.zeros((16, 32, 3), np.uint8))

    world = SimpleNamespace(camera=SimpleNamespace(cfg=SimpleNamespace(width=32, height=24)))
    monkeypatch.setattr(runtime, "open_world", lambda *a, **kw: nullcontext(world))
    monkeypatch.setattr(tasks, "rollout", wrong_size)
    with pytest.raises(ValueError, match="size changed"):
        cli.main(["demo", "push", "--headless", "--record", str(path), "--camera", "right_wrist"])
    assert list(tmp_path.iterdir()) == [existing]


def test_window_closed_during_a_decision_prevents_the_next_motion(sim):
    world = SimpleNamespace(sim=sim, drive=torch.zeros(1, 1), indices=[0], command=Mock())
    motion = Manipulation(world, viewer=True)
    motion.hold(1 / FPS)
    assert sim.update.call_args.kwargs == {"step": 10, "render_final_step": True}
    sim.is_viewer_open = False
    with pytest.raises(RuntimeError, match="Viewer closed"):
        motion.hold(1 / FPS)
    world.command.assert_called_once()
    sim.update.assert_called_once()


def test_window_replaced_during_an_update_interrupts_the_task(sim):
    world = SimpleNamespace(sim=sim, drive=torch.zeros(1, 1), indices=[0], command=Mock())
    sim.update.side_effect = lambda **_: setattr(
        sim.get_world().get_windows, "return_value", Mock()
    )
    with pytest.raises(RuntimeError, match="Viewer closed"):
        Manipulation(world, viewer=True).hold(0.1)
    sim.update.assert_called_once()
    wait_for_viewer_close(sim)
    sim.sleep.assert_not_called()


def test_interactive_agent_checks_window_before_reporting_success(sim, monkeypatch):
    from alohamini_embodichain import agent

    scene = SimpleNamespace(block_xy=(0.3, -0.1))
    world = SimpleNamespace(
        sim=sim,
        drive=torch.zeros(1, 1),
        indices=[0],
        command=Mock(),
        block_xyz=lambda: np.array([*scene.block_xy, 0.78]),
        tcp_xyz=lambda: agent.tabletop_goal(scene, "reach"),
    )
    opened = Mock(return_value=nullcontext(world))
    monkeypatch.setattr(agent, "make_scene", lambda *_: scene)
    monkeypatch.setattr(agent, "open_world", opened)
    monkeypatch.setattr(agent, "_JawContacts", Mock())
    with agent.Backend("reach", viewer=True) as backend:
        opened.assert_called_once_with(
            scene,
            camera=True,
            depth=True,
            robot_mask=True,
            viewer=True,
            limit_gripper_effort=True,
            show_goal=False,
        )
        assert backend.verdict()["success"]
        steps = sim.update.call_count
        sim.sleep.side_effect = lambda _: setattr(sim, "is_viewer_open", False)
        backend.wait_for_viewer_close()
        assert sim.update.call_count == steps
        with pytest.raises(RuntimeError, match="Viewer closed"):
            backend.verdict()


def test_final_inspection_keeps_the_user_view_without_advancing_the_scene(sim, capsys):
    window = sim.viewer
    sim.sleep = Mock(side_effect=lambda _: setattr(sim, "is_viewer_open", False))
    eye, target, up = (1, -2, 1), (0, 0, 0.8), (0, 0, 1)

    open_task_viewer(sim, eye=eye, target=target, up=up)
    window.enable_mouse_event.assert_called_once_with(True)
    window.set_camera_orbit_pan_enabled.assert_called_once_with(True)
    wait_for_viewer_close(sim)

    # Resetting the view in the inspection loop would cancel mouse navigation.
    window.set_look_at.assert_called_once()
    setting = window.set_look_at.call_args.kwargs
    for key, expected in (("eye", eye), ("look_at", target), ("up", up)):
        np.testing.assert_array_equal(setting[key], expected)
    sim.sleep.assert_called_once()
    assert "Close the viewer" in capsys.readouterr().err
    wait_for_viewer_close(sim)
    sim.sleep.assert_called_once()
    assert not capsys.readouterr().err


def test_scene_preview_uses_the_same_viewer_lifetime(sim, tmp_path, monkeypatch):
    from alohamini_embodichain import scene_view
    from alohamini_embodichain.runtime import World
    from PIL import Image

    sim.sync_render_state = Mock()
    sim.sleep.side_effect = lambda _: setattr(sim, "is_viewer_open", False)
    world = SimpleNamespace(sim=sim, imported=SimpleNamespace(resource_types={"table": "mesh"}))
    monkeypatch.setattr(scene_view, "open_world", lambda **_: nullcontext(world))
    asset = tmp_path / "scene.usd"
    asset.touch()
    scene_view.preview_scene(asset, (0, 0, 0), 0, None)
    sim.sleep.assert_called_once()
    rgb = torch.tensor([[[[16, 32, 64, 255]]]], dtype=torch.uint8)
    world.camera = SimpleNamespace(update=Mock(), get_data=lambda: {"color": rgb})
    world.rgb_cameras = {}
    world.rgb = lambda: World.rgb(world)
    path = tmp_path / "view.png"
    scene_view.preview_scene(asset, (0, 0, 0), 0, path)
    with Image.open(path) as image:
        assert image.getpixel((0, 0)) == (16, 32, 64)
    sim.sleep.assert_called_once()


@pytest.mark.parametrize(
    ("view_target", "expected_pivot"),
    [
        ((0.6, 0, 0.2), (0.3, 0, 0.6)),  # Sight line intersects the tabletop in front.
        ((1, 0, 1), (1, 0, 1)),  # Parallel to the tabletop.
        ((0, 0, 2), (0, 0, 2)),  # Looking away from it.
    ],
)
def test_recorded_sight_line_orbits_its_table_intersection(view_target, expected_pivot):
    window = Mock()
    sim = SimpleNamespace(open_viewer=lambda: True, viewer=window)
    table = np.eye(4)
    table[2, 3] = 0.6
    open_task_viewer(sim, eye=(0, 0, 1), target=view_target, up=(0, 1, 0), table_pose=table)
    np.testing.assert_allclose(window.set_look_at.call_args.kwargs["look_at"], expected_pivot)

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
            scene, camera=True, depth=True, robot_mask=True, viewer=True, show_goal=False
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

    sim.sync_render_state = Mock()
    sim.sleep.side_effect = lambda _: setattr(sim, "is_viewer_open", False)
    world = SimpleNamespace(sim=sim, imported=SimpleNamespace(resource_types={"table": "mesh"}))
    monkeypatch.setattr(scene_view, "open_world", lambda **_: nullcontext(world))
    asset = tmp_path / "scene.usd"
    asset.touch()
    scene_view.preview_scene(asset, (0, 0, 0), 0, None)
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

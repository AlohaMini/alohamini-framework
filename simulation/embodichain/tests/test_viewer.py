from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from alohamini_embodichain.viewer import open_task_viewer, wait_for_viewer_close


def test_final_inspection_keeps_the_user_view_without_advancing_the_scene(capsys):
    window = Mock()
    sim = SimpleNamespace(open_viewer=lambda: True, viewer=window, is_viewer_open=True)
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

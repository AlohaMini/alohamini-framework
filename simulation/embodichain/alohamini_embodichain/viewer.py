"""Interactive orbit view for the native EmbodiChain task window."""

import os
import sys
from contextlib import contextmanager

import numpy as np


@contextmanager
def display_backend(viewer):
    """DexSim initializes SDL even for offscreen cameras on a headless PC."""
    if any(os.environ.get(key) for key in ("DISPLAY", "WAYLAND_DISPLAY", "SDL_VIDEODRIVER")):
        yield
        return
    if viewer:
        raise RuntimeError("The EmbodiChain viewer needs a desktop display.")
    previous = os.environ.get("SDL_VIDEODRIVER")
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("SDL_VIDEODRIVER", None)
        else:
            os.environ["SDL_VIDEODRIVER"] = previous


def open_task_viewer(sim, *, eye, target, up, table_pose=None):
    """Use the recorded sight line's intersection with the table plane as the orbit pivot."""
    if not sim.open_viewer():
        raise RuntimeError("Unable to open the EmbodiChain viewer. Check the desktop display.")
    eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
    if table_pose is not None:
        table = np.asarray(table_pose)
        ray, normal = target - eye, table[:3, 2]
        incidence = ray @ normal
        if abs(incidence) > 1e-6 * np.linalg.norm(ray):
            depth = ((table[:3, 3] - eye) @ normal) / incidence
            if depth > 0:
                # Preserve the optical direction while orbiting the work surface.
                target = eye + depth * ray
    window = sim.viewer
    window.set_look_at(eye=eye, look_at=target, up=np.asarray(up))
    window.enable_mouse_event(True)
    window.set_camera_orbit_pan_enabled(True)
    window.set_window_title(
        "AlohaMini | Left/middle drag to orbit | Right drag to pan | Wheel to zoom"
    )


def task_viewer_open(sim):
    """A render in flight can replace a closed DexSim window with a new one."""
    if not sim.is_viewer_open:
        return False
    return sim.sim_config.web or sim.get_world().get_windows() is sim.viewer


def wait_for_viewer_close(sim):
    """Keep the final scene available for inspection without advancing physics."""
    if task_viewer_open(sim):
        print("Close the viewer to finish.", file=sys.stderr, flush=True)
    while task_viewer_open(sim):
        sim.sleep(0.05)

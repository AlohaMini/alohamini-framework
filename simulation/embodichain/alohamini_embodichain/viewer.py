"""Interactive orbit view for the native EmbodiChain task window."""

import sys

import numpy as np


def open_task_viewer(sim, *, eye, target, up, table_pose=None):
    """Use the recorded sight line's intersection with the table plane as the orbit pivot."""
    if not sim.open_viewer():
        raise RuntimeError("Unable to open the EmbodiChain viewer. Use --headless for batch runs.")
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


def wait_for_viewer_close(sim):
    """Keep the final scene available for inspection without advancing physics."""
    if sim.is_viewer_open:
        print("Demo complete. Close the viewer to finish.", file=sys.stderr, flush=True)
    while sim.is_viewer_open:
        sim.sleep(0.05)

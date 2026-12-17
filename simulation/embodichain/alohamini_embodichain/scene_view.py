"""Inspect a scene in the same fixed robot frame used for the demonstration tasks."""

import numpy as np
from PIL import Image

from .runtime import open_world
from .viewer import wait_for_viewer_close


def preview_scene(asset, translation, yaw_deg, screenshot):
    asset = asset.expanduser().resolve(strict=True)
    if not np.isfinite([*translation, yaw_deg]).all():
        raise ValueError("Scene alignment must be finite")
    pose = np.eye(4)
    a = np.deg2rad(yaw_deg)
    pose[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    pose[:3, 3] = translation
    with open_world(
        scene_asset=asset, scene_pose=pose, viewer=screenshot is None, camera=screenshot is not None
    ) as world:
        assets = dict(world.imported.resource_types)
        if not assets:
            raise ValueError(f"No scene resources found in {asset}")
        if screenshot is None:
            world.sim.sync_render_state()
            wait_for_viewer_close(world.sim)
        else:
            image = Image.fromarray(world.rgb())
            with screenshot.open("xb") as stream:
                image.save(stream, format="PNG")
        return {"scene": str(asset), "scene_to_world": pose.tolist(), "resources": assets}

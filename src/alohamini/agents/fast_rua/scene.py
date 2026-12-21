"""Bind the Fast-RUA perception tools to the current platform observation."""

import numpy as np
from rua_harness.benches.armhost import ArmHost, camera_checker
from rua_harness.benches.robotwin.host import closing_yaw
from rua_harness.errors import Refused
from rua_harness.robot import results as R
from rua_harness.vision.cameras import Camera
from rua_harness.vision.rgbd import DepthScene, DepthView, spot

from .motion import WORLD_FROM_PLATFORM


class _Uncalibrated:
    """Allow image overlays on a raw RGB stream, but never project a world point."""

    def pixel(self, xyz):
        raise Refused("World projection requires calibrated camera intrinsics and pose")


def _frame(name, view, step, frame_id):
    height, width = view.rgb.shape[:2]
    camera = _Uncalibrated()
    if view.K is not None and view.world_from_camera is not None:
        view.require_calibration()
        camera = Camera.from_cv(
            name, view.K, WORLD_FROM_PLATFORM @ view.world_from_camera, width, height
        )
    mask = getattr(view, "robot_mask", None)
    if mask is None:
        mask = np.zeros((height, width), bool)
    elif mask.shape != (height, width) or mask.dtype != bool:
        raise ValueError("Expected an aligned boolean robot mask")
    return DepthView(name, view.rgb, view.depth, camera, mask, step=step, frame_id=frame_id)


class Scene:
    """Use the upstream RGB-D scene and camera tools without its arm controller."""

    _outlines = ArmHost._outlines
    _need_scene = ArmHost._need_scene
    _things = ArmHost._things

    def __init__(self, tools, motion, attach, *, sam3_url, log=None, step=0):
        self.tools = tools
        self.motion = motion
        self.attach = attach
        self.cams = tuple(tools.views)
        aliases = {
            name.removesuffix("_wrist"): name for name in self.cams if name.endswith("_wrist")
        }
        aliases.update({"cam_" + name: name for name in self.cams})
        self.check_cam = camera_checker(
            self.cams, {k: v for k, v in aliases.items() if k not in self.cams}
        )
        self.scene = None
        self._capture = 0
        self._refresh(step)
        if sam3_url:
            self._hands = motion.hands()
            self._holding = set()
            self.scene = DepthScene(
                sam3_url,
                cams=list(self.cams),
                check_cam=self.check_cam,
                closing_yaw=closing_yaw,
                log=log,
            )
            self.scene.bind(self.views, hands=self._hands)

    @property
    def perception(self):
        return self.scene is not None

    def close(self):
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    def _refresh(self, step):
        self._capture += 1
        self._views = {
            name: _frame(name, view, step, f"{name}:{self._capture}")
            for name, view in self.tools.views.items()
        }
        self.robot_mask_available = all(
            getattr(view, "robot_mask", None) is not None for view in self.tools.views.values()
        )
        if self.scene is not None:
            self.scene.masks.clear()

    def capture(self, step):
        self.tools.refresh()
        self._refresh(step)

    def views(self, cams=None):
        if cams is None:
            return self._views
        return {cam: self._views[cam] for cam in cams if cam in self._views}

    def _view(self, cam, *, calibrated=False):
        name = self.check_cam(cam)
        view = self._views.get(name)
        if view is None:
            raise Refused(f"No current {name} image")
        if calibrated and not isinstance(view.camera, Camera):
            raise Refused(f"{name} requires calibrated camera intrinsics and pose")
        return view

    def _find(self, cam="head", text=None, **prompt):
        return ArmHost._find(self, cam, text, **prompt)

    def _measure(self, target, *, cams="auto"):
        scene = self._need_scene()
        allowed = scene._cams(cams)
        names = [
            name
            for name in allowed
            if (view := self._views.get(name)) is not None
            and view.depth is not None
            and isinstance(view.camera, Camera)
        ]
        if not names or (cams not in ("all", "auto", None) and len(names) != len(allowed)):
            raise Refused("measure requires a calibrated RGB-D view")
        # A mask or click can name a different camera than the requested ones.
        items = target if isinstance(target, (list, tuple)) else [target]
        for item in items:
            if isinstance(item, R.Mask) and scene.known(item)[0].cam not in names:
                raise Refused("Measure a mask from a selected RGB-D view")
        if len(items) == 2 and isinstance(items[0], str) and self.check_cam(items[0]) not in names:
            raise Refused("Measure a pixel from a selected RGB-D view")
        return scene.measure(target, cams=names)

    def _to_world(self, cam, xy, *, z=None, pair=None):
        view = self._view(cam, calibrated=True)
        if pair is not None:
            if z is not None or not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise Refused("Expected pair=(other_camera, xy) without z")
            self._view(pair[0], calibrated=True)
        elif z is None and view.depth is None:
            raise Refused("No measured depth. Provide a known plane z= or a second view pair=")
        return spot(self.views(), view.cam, xy, z=z, pair=pair, check_cam=self.check_cam)

    def _to_pixel(self, xyz, cam="head"):
        self._view(cam, calibrated=True)
        return ArmHost._to_pixel(self, xyz, cam)

    def _camera(self, cam="head"):
        return self._view(cam, calibrated=True).camera.info()

    def _image(self, cam="head"):
        return self._view(cam).image.copy()

    def _look(self, cams="head", **kwargs):
        return ArmHost._look(self, cams, **kwargs)

    def dispatch(self, name, args, kwargs):
        if name not in (
            "image",
            "camera",
            "look",
            "find",
            "measure",
            "things",
            "to_world",
            "to_pixel",
        ):
            raise Refused(f"Unknown visual tool: {name}")
        return getattr(self, "_" + name)(*args, **kwargs)

    def after_motion(self, step):
        self._refresh(step)
        if self.scene is None:
            return
        status = self.motion.state()
        for arm, pose in self._hands.items():
            holding = status[arm].holding is True
            if holding and arm not in self._holding:
                self.scene.grasped(pose(), arm)
                self._holding.add(arm)
            elif not holding and arm in self._holding:
                self.scene.released(pose(), arm)
                self._holding.remove(arm)

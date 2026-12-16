"""The controller is the sole owner of the backend. Cells only see named tools."""

import time

import numpy as np

from alohamini._validation import finite_number
from alohamini.simulation.frames import vector


class RobotTools:
    def __init__(self, backend, vision, instruction, *, max_calls=200, skills=None, observe=None):
        self.backend = backend
        self.vision = vision
        self.instruction = instruction
        self.skills = skills
        self.observe = observe
        self.capture = None
        self.remaining = max_calls
        self.views = {}
        self.calls = []
        self.pictures = []
        self.measured = []
        self.angles = {}
        self.handlers = {
            "state": backend.state,
            "task": lambda: {"instruction": self.instruction},
            "camera": self.camera,
            "image": lambda cam="head": self.view(cam).rgb,
            "depth": self.depth,
            "look": self.look,
            "find": vision.find,
            "measure": self.measure,
            "things": lambda: self.measured,
            "to_world": vision.to_world,
            "to_pixel": vision.to_pixel,
            "goto": self.goto,
            "gripper": self.gripper,
            "wait": self.wait,
            "home": self.home,
        }
        if vision.estimator is not None:
            self.handlers["estimate_3d"] = vision.estimate_3d
        for name in ("move_arms", "set_grippers"):
            if hasattr(backend, name):
                self.handlers[name] = getattr(backend, name)
        if skills is not None:
            self.handlers["run_policy"] = skills.run

    def describe(self):
        views = ", ".join(
            f"{name} ({v.rgb.shape[1]}x{v.rgb.shape[0]}, "
            f"{'RGB-D' if v.depth is not None else 'RGB'})"
            for name, v in self.views.items()
        )
        text = (
            f"{self.backend.describe()}\n"
            f"Cameras: {views}. Coordinates in metres, angles in degrees. "
            "pitch=90 points down, yaw=0 closes along X. "
            "Use robot.state().right.xyz or .left.xyz. "
            "robot.look('head') shows a new picture. robot.image(cam) is RGB. "
            "robot.find('head',text='blue block') returns masks with .center in pixels. "
            "robot.measure(mask) or robot.measure('blue') returns .center [x,y,z], .top (Z), "
            ".size [x,y,z] in metres using aligned depth or calibrated views. "
            "robot.to_world(cam,[x,y],z=height).xyz projects onto a horizontal plane. "
            "Omit z to read aligned depth or use pair=(other_cam,[u,v]). "
            "robot.to_pixel(xyz,cam) projects a point. "
            "robot.goto(arm,xyz,pitch=90,yaw=0,roll=0,dry_run=False) moves one arm, "
            "by=[dx,dy,dz] for offsets. robot.gripper(arm,opening) uses 0 closed to 1 open. "
            "robot.home(arm='both'), robot.wait(n)."
        )
        if "estimate_3d" in self.handlers:
            text += (
                " robot.estimate_3d('head', xy=[x,y]) or robot.estimate_3d('head', target='blue') "
                "uses monocular RGB for approximate 3D only. Its scale can be inaccurate."
            )
        if "move_arms" in self.handlers:
            text += (
                " robot.move_arms({'left':{'xyz':[x,y,z],'pitch':90,'yaw':0,'roll':0},"
                "'right':{...}},seconds=1.0) moves both simultaneously. "
                "robot.set_grippers({'left':1,'right':1},seconds=0.45)."
            )
        if self.skills is not None:
            text += " " + self.skills.describe()
        return text

    def refresh(self):
        self.views = self.backend.cameras()
        if not self.views:
            raise RuntimeError("No camera frames available")
        self.vision.set_views(self.views)
        if self.observe:
            self.capture = self.observe(self.views)

    def view(self, cam):
        if cam not in self.views:
            raise ValueError(f"Unknown camera {cam!r}")
        return self.views[cam]

    def camera(self, cam="head"):
        view = self.view(cam)
        return {
            "K": view.K.tolist() if view.K is not None else None,
            "world_from_camera": view.world_from_camera.tolist()
            if view.world_from_camera is not None
            else None,
            "width": view.rgb.shape[1],
            "height": view.rgb.shape[0],
            "depth": view.depth is not None,
        }

    def depth(self, cam="head"):
        depth = self.view(cam).depth
        if depth is None:
            raise ValueError("No measured depth for this camera")
        return depth

    def look(
        self,
        cams="head",
        *,
        grid=False,
        marks=None,
        masks=None,
        crop=None,
        zoom=None,
        tile=False,
        note=None,
    ):
        from rua_harness.errors import Refused
        from rua_harness.vision.overlay import render, side_by_side

        if not masks or not self.views:
            self.refresh()
        names = list(self.views) if cams == "all" else ([cams] if isinstance(cams, str) else cams)
        if (
            not isinstance(names, list)
            or not 1 <= len(names) <= 8
            or (1 if tile else len(names)) + len(self.pictures) > 8
        ):
            raise ValueError("Expected one to eight pictures per turn")
        if masks is not None and not isinstance(masks, list):
            masks = [masks]
        pictures = []
        for name in names:
            view = self.view(name)
            outlines = self.vision.outlines(name, masks or [])
            try:
                image, notes = render(
                    view.rgb,
                    cam=name,
                    grid=grid,
                    marks=marks,
                    outlines=outlines,
                    crop=crop,
                    zoom=zoom,
                    project=lambda xyz, cam=name: self.vision.to_pixel(xyz, cam),
                )
            except Refused as exc:
                raise ValueError(str(exc)) from exc
            pictures.append((name, image, {"note": note, "overlays": notes, "crop": crop}))
        if tile:
            self.pictures.append(
                (
                    "tile",
                    side_by_side([pic[1] for pic in pictures]),
                    {"note": note, "cameras": names, "crop": crop},
                )
            )
        else:
            self.pictures.extend(pictures)
        return names

    def measure(self, target, *, cams="auto"):
        value = self.vision.measure(target, cams=cams)
        self.measured.append(value)
        return value

    @staticmethod
    def _arm(arm):
        if arm not in ("left", "right"):
            raise ValueError("Choose left or right")

    def goto(
        self,
        arm,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        dry_run=False,
        grip=None,
        path="auto",
        contact=False,
        gentle=False,
    ):
        self._arm(arm)
        if path != "auto" or contact or gentle or grip is not None:
            raise ValueError("Use path='auto' and a separate robot.gripper call")
        if type(dry_run) is not bool or (xyz is None and by is None):
            raise ValueError("Specify xyz or by and a boolean dry_run")
        if xyz is None:
            xyz = self.backend.state()[arm]["xyz"]
        target = vector(xyz, 3, "TCP target")
        if by is not None:
            target += vector(by, 3, "TCP offset")
        previous = self.angles.get(arm, (90.0, 0.0, 0.0))
        angles = [
            a if a is not None else b for a, b in zip((pitch, yaw, roll), previous, strict=True)
        ]
        for a in angles:
            finite_number(a, "TCP angle")
        try:
            result = self.backend.goto(
                arm,
                target.tolist(),
                pitch=angles[0],
                yaw=angles[1],
                roll=angles[2],
                dry_run=dry_run,
            )
        except ValueError as exc:
            if not dry_run:
                raise
            return {"reachable": False, "executed": False, "reason": str(exc)}
        if not dry_run:
            self.angles[arm] = angles
        return result

    def gripper(self, arm, opening):
        self._arm(arm)
        if isinstance(opening, str):
            opening = {"open": 1.0, "close": 0.0}.get(opening)
        finite_number(opening, "gripper opening")
        if not 0 <= opening <= 1:
            raise ValueError("Gripper opening must be in [0,1]")
        return self.backend.gripper(arm, opening)

    def home(self, arm="both"):
        if arm != "both":
            self._arm(arm)
            self.angles.pop(arm, None)
        else:
            self.angles.clear()
        return self.backend.home(arm)

    def wait(self, n):
        if type(n) is not int or not 1 <= n <= 200:
            raise ValueError("Wait requires 1 to 200 ticks")
        return self.backend.wait(n)

    def dispatch(self, name, args, kwargs):
        if self.remaining <= 0:
            raise ValueError("Episode tool budget exhausted")
        self.remaining -= 1
        event = {"name": name, "args": args, "kwargs": kwargs, "time_ns": time.time_ns()}
        self.calls.append(event)
        try:
            if name not in self.handlers:
                raise ValueError(f"Unavailable robot tool {name!r}")
            if not self.views and name in (
                "image",
                "camera",
                "depth",
                "find",
                "measure",
                "estimate_3d",
                "to_world",
                "to_pixel",
            ):
                self.refresh()
            result = self.handlers[name](*args, **kwargs)
            if isinstance(result, np.ndarray):
                event["result"] = {"shape": list(result.shape), "dtype": str(result.dtype)}
            else:
                event["result"] = result
            return result
        except Exception as exc:
            event["error"] = str(exc)
            raise
        finally:
            event["end_ns"] = time.time_ns()
            if self.capture is not None:
                event["capture"] = self.capture
            if name in (
                "goto",
                "home",
                "move_arms",
                "gripper",
                "set_grippers",
                "wait",
                "run_policy",
            ):
                if name != "goto" or not kwargs.get("dry_run"):
                    for _, _, info in self.pictures:
                        info["before_action"] = True
                    self.views = {}
                    if name in ("run_policy", "move_arms"):
                        self.angles.clear()

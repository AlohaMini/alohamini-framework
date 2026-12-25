"""The controller is the sole owner of the backend. Cells only see named tools."""

import time

import numpy as np

from alohamini._validation import finite_number
from alohamini.agents.cells import NotExecuted, RobotError
from alohamini.agents.types import tcp_angles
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
        self.angles = {}
        self.start = None
        self.handlers = {}
        if vision is None:
            return  # The agent supplies its own camera model and tool dispatch.
        self.handlers = {
            "state": self.state,
            "task": self.task,
            "camera": self.camera,
            "image": lambda cam="head": self.view(cam).rgb,
            "depth": self.depth,
            "look": self.look,
            "find": vision.find,
            "measure": self.measure,
            "things": vision.things,
            "to_world": vision.to_world,
            "to_pixel": vision.to_pixel,
            "goto": self.goto,
            "gripper": self.gripper,
            "wait": self.wait,
            "home": self.home,
        }
        if vision.estimator is not None:
            self.handlers["estimate_3d"] = vision.estimate_3d
        supports = getattr(backend, "supports_tool", None)
        for name in ("move_arms", "set_grippers", "set_lift", "move_base"):
            if hasattr(backend, name) and (supports is None or supports(name)):
                self.handlers[name] = getattr(backend, name)
        if skills is not None:
            self.handlers["run_policy"] = skills.run

    def state(self):
        state = self.backend.state()
        if self.start is None:
            self.start = {
                side: [state[side]["xyz"], state[side].get("angles")]
                for side in ("left", "right")
                if state.get(side, {}).get("xyz") is not None
            }
        return state

    def task(self):
        state = self.state()
        return dict(
            instruction=self.instruction,
            start=self.start,
            step=state.get("step"),
            step_limit=None,
            steps_left=None,
            point="TCP",
        )

    def describe(self):
        text = self.backend.describe()
        return text + " " + self.skills.describe() if self.skills else text

    def refresh(self):
        self.views = self.backend.cameras()
        if not self.views:
            raise RuntimeError("No camera frames available")
        if self.vision is not None:
            self.vision.set_views(self.views)
        if self.observe:
            self.capture = self.observe(self.views)

    def view(self, cam):
        return self.views[self.vision.camera_name(cam)]

    def camera(self, cam="head"):
        cam = self.vision.camera_name(cam)
        view = self.view(cam)
        pose = view.world_from_camera
        k = view.K
        return {
            "name": cam,
            "position": pose[:3, 3].tolist() if pose is not None else None,
            "rotation": (pose[:3, :3] * [1, -1, -1]).tolist() if pose is not None else None,
            "focal_px": float(k[0, 0]) if k is not None else None,
            "fy_px": float(k[1, 1]) if k is not None else None,
            "center_px": k[:2, 2].tolist() if k is not None else None,
            "k": k.tolist() if k is not None else None,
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
        from alohamini.perception.overlay import render, side_by_side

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
            name = self.vision.camera_name(name)
            view = self.view(name)
            outlines = self.vision.outlines(name, masks or [])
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
        return self.vision.measure(target, cams=cams)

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
        grasp_width_m=None,
        require_holding=False,
        _pivot_offset=None,
    ):
        self._arm(arm)
        if type(require_holding) is not bool or (require_holding and grip is not None):
            raise ValueError("require_holding must be boolean and cannot be combined with grip")
        if path not in ("auto", "line", "swing") or any(
            type(option) is not bool for option in (dry_run, contact, gentle)
        ):
            raise ValueError("Choose path auto, line or swing and boolean dry_run, contact, gentle")
        options = {}
        if path != "auto" or contact or gentle or grip is not None:
            if not getattr(self.backend, "supports_path_options", False):
                raise ValueError(
                    "Use path='auto' and a separate robot.gripper call on this backend"
                )
            options = dict(
                path=path,
                contact=contact,
                gentle=gentle,
                grip=self._opening(grip) if grip is not None else None,
            )
        if grasp_width_m is not None:
            if not getattr(self.backend, "supports_grasp_center", False):
                raise ValueError("grasp_width_m requires calibrated finger pad geometry")
            if xyz is None:
                raise ValueError("Specify an absolute xyz for the intended grasp center")
            options["grasp_width_m"] = grasp_width_m
        if _pivot_offset is not None:
            options["_pivot_offset"] = vector(_pivot_offset, 3, "TCP pivot offset").tolist()
        if xyz is None and by is None and all(a is None for a in (pitch, yaw, roll)):
            raise ValueError("Specify xyz, by or an orientation")
        previous = self.angles.get(arm)
        state = None
        if require_holding and not dry_run:
            state = self.backend.state().get(arm)
            held = state.get("holding") if state else None
            if held is not True:
                raise NotExecuted(
                    f"{arm} holding={held}. Wait for feedback or reopen and remeasure."
                )
        if xyz is None:
            if state is None:
                state = self.backend.state()[arm]
            xyz = state["xyz"]
        target = vector(xyz, 3, "TCP target").copy()
        if by is not None:
            target += vector(by, 3, "TCP offset")
        if previous is None:
            if state is None and any(a is None for a in (pitch, yaw, roll)):
                state = self.backend.state()[arm]
            previous = (
                tcp_angles(state["rotation"])
                if state and state.get("rotation") is not None
                else (90.0, 0.0, 0.0)
            )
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
                **options,
            )
        except RobotError:
            if not dry_run:
                self.angles.pop(arm, None)
            raise
        except ValueError as exc:
            if not dry_run:
                raise NotExecuted(str(exc)) from exc
            result = {"reachable": False, "executed": False, "reason": str(exc)}
        result = dict(result, arm=arm, target_angles=angles)
        result.setdefault("target", target.tolist())
        if "reachable_alternative" in result:
            alternative = result["reachable_alternative"]
            alternative.update(options)
            if require_holding:
                alternative["require_holding"] = True
        if dry_run:
            reachable = result.get("reachable", False)
            return dict(
                result,
                dry_run=True,
                executed=False,
                moved=False,
                ok=reachable,
                reached=reachable,
                blocked=False,
            )
        self.angles[arm] = angles
        return result

    @staticmethod
    def _opening(opening):
        if isinstance(opening, str):
            opening = {"open": 1.0, "close": 0.0}.get(opening)
        finite_number(opening, "gripper opening")
        if not 0 <= opening <= 1:
            raise ValueError("Gripper opening must be in [0,1]")
        return opening

    def gripper(self, arm, opening, *, grasp_width_m=None):
        self._arm(arm)
        value = self._opening(opening)
        options = {}
        if grasp_width_m is not None:
            if value != 0 or not getattr(self.backend, "supports_grasp_center", False):
                raise ValueError("grasp_width_m requires a calibrated gripper and 'close'")
            options["grasp_width_m"] = grasp_width_m
        result = self.backend.gripper(arm, value, **options)
        return dict(result, arm=arm) if isinstance(result, dict) else result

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
                "set_lift",
                "move_base",
                "wait",
                "run_policy",
            ):
                if name not in ("goto", "move_arms", "set_lift", "move_base") or not kwargs.get(
                    "dry_run"
                ):
                    for _, _, info in self.pictures:
                        info["before_action"] = True
                    self.views = {}
                    if name in ("run_policy", "move_arms", "set_lift", "move_base"):
                        self.angles.clear()

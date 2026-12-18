"""An interactive tabletop episode. Only the scorer reads object poses."""

from collections import deque
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from alohamini._validation import finite_number
from alohamini.agents.types import CameraView, tcp_rotation
from alohamini.simulation.frames import vector

from . import TASKS
from .color_sort import SETTLING_FRAMES as SORT_SETTLING_FRAMES
from .color_sort import SortScore
from .manipulation import Manipulation
from .runtime import FPS, PHYSICS_HZ, SETTLING_FRAMES, open_world
from .scene import TABLE_Z, make_scene
from .tangram import TangramScore
from .tasks import TabletopScore, tabletop_goal
from .viewer import wait_for_viewer_close

_ARMS = ("left", "right")
_CLOSED, _OPEN = 0.32, -0.75  # Joint angles used by the physical tabletop demonstrations.
_PLACEMENT_SCORES = {"color-sort": SortScore, "tangram": TangramScore}
_GOALS = {
    "reach": "Hold the right TCP 7 cm above the centre of the top face. Do not move the block.",
    "push": "Leave the whole block on the pad.",
    "color-sort": (
        "Carry both loose cylinders over the rims simultaneously, keep the samples in place, "
        "release, withdraw and return both arms home."
    ),
    "tangram": (
        "Use the left gripper to grasp each handle in order. Lift each piece at least 25 mm, "
        "carry it above its slot and seat it flat. Open fully, withdraw at least 40 mm and "
        f"allow {SETTLING_FRAMES} ticks to settle. Leave all seated and return both arms home."
    ),
}


def _validate_action(values, seconds):
    if not isinstance(values, dict) or not values or values.keys() - set(_ARMS):
        raise ValueError("Specify left, right or both as named arm commands")
    finite_number(seconds, "Motion duration")
    if not 0 < seconds <= 10:
        raise ValueError("Motion duration must be positive and at most 10 seconds")


def _pose(xyz, *, pitch=90.0, yaw=0.0, roll=0.0):
    for angle in (pitch, yaw, roll):
        finite_number(angle, "TCP angle")
    return vector(xyz, 3, "TCP target"), tcp_rotation(pitch, yaw, roll)


class Backend:
    def __init__(self, task: str, seed: int = 0, asset_dir: Path | None = None, *, viewer=False):
        if task not in _GOALS:
            raise ValueError(f"Choose an interactive task from {', '.join(_GOALS)}")
        self.task = task
        self.viewer = viewer
        self.instruction = f"{TASKS[task]} {_GOALS[task]}"
        self.scene = make_scene(task, seed, 0, asset_dir)

    def __enter__(self):
        with ExitStack() as stack:
            self.world = stack.enter_context(
                open_world(
                    self.scene,
                    camera=True,
                    depth=True,
                    viewer=self.viewer,
                    show_goal=self.task == "push",
                )
            )
            if self.task in _PLACEMENT_SCORES:
                self.score = _PLACEMENT_SCORES[self.task](self.world, self.scene)
            else:
                self.score = TabletopScore(
                    self.world, self.task, tabletop_goal(self.scene, self.task)
                )
            self.postures = deque(maxlen=SETTLING_FRAMES)
            self.motion = Manipulation(self.world, viewer=self.viewer, after_step=self._observe)
            self.motion.hold(0.55 if self.task == "color-sort" else 0.25)
            self.cleanup = stack.pop_all()
        return self

    def __exit__(self, *_):
        self.cleanup.close()

    def wait_for_viewer_close(self):
        wait_for_viewer_close(self.world.sim)

    def _observe(self):
        self.score.observe()
        if self.task in _PLACEMENT_SCORES:
            self.postures.append(self.world.joints())

    def action_contract(self):
        return {
            "robot_model": "alohamini2pro",
            "frame": "world",
            "control_fps": FPS,
            "physics_hz": PHYSICS_HZ,
            "gripper_closed_rad": _CLOSED,
            "gripper_open_rad": _OPEN,
            "home_moves_gripper": True,
        }

    def describe(self):
        settle = SORT_SETTLING_FRAMES if self.task == "color-sort" else SETTLING_FRAMES
        return (
            f"AlohaMini2 Pro, X forward, Y left, Z up. Table z={TABLE_Z} m. "
            f"One tick is {1 / FPS:g} s. The head camera provides RGB and optical depth. "
            "xyz is the URDF TCP. The fingers point forward at pitch=0, yaw=-90, roll=180. "
            f"Gripper control is limited to {_CLOSED} rad (0) to {_OPEN} rad (1). "
            "home resets each selected arm and its gripper. "
            "Use pitch=0, yaw=-90, roll=180 for horizontal reaches. "
            f"Let the pose settle for at least {settle} ticks after the move. "
            f"Goal: {self.instruction}"
        )

    def cameras(self):
        rgb = self.world.rgb()
        sensor = self.world.camera
        depth = sensor.get_data()["depth"][0].cpu().numpy().copy()
        intrinsics = sensor.get_intrinsics()[0].cpu().numpy().copy()
        pose = sensor.get_arena_pose(to_matrix=True)[0].cpu().numpy().copy()
        # EmbodiChain stores OpenGL axes. OpenCV points down and into the image.
        pose[:3, 1:3] *= -1
        return {"head": CameraView(rgb, intrinsics, pose, depth)}

    def state(self):
        joints = dict(zip(self.world.names, self.world.joints().tolist(), strict=True))
        result = {"step": self.motion.frames}
        for side in _ARMS:
            angle = joints[f"{side}_gripper"]
            names = self.world.robot.cfg.control_parts[f"{side}_arm"]
            tcp = self.world.link_pose(f"{side}_tcp")
            result[side] = {
                "xyz": tcp[:3, 3].tolist(),
                "rotation": tcp[:3, :3].tolist(),
                "joints": [joints[name] for name in names],
                "opening": float(np.clip((angle - _CLOSED) / (_OPEN - _CLOSED), 0, 1)),
                "gripper_rad": angle,
            }
        return result

    def goto(self, arm, xyz, *, pitch=90.0, yaw=0.0, roll=0.0, dry_run=False):
        pose = _pose(xyz, pitch=pitch, yaw=yaw, roll=roll)
        if arm not in _ARMS or type(dry_run) is not bool:
            raise ValueError("Expected left or right and a boolean dry_run")
        try:
            self.motion.move_arms({arm: pose}, 1.2, dry_run=dry_run)
        except ValueError as exc:
            if not dry_run:
                raise
            # Offer an independently checked approach at the same point. Only
            # an explicit subsequent action can change the requested orientation.
            refusal = {"reachable": False, "executed": False, "reason": str(exc)}
            horizontal = dict(pitch=0, yaw=-90, roll=180)
            try:
                self.motion.move_arms({arm: _pose(xyz, **horizontal)}, 1.2, dry_run=True)
            except ValueError:
                return refusal
            refusal["reachable_alternative"] = dict(arm=arm, xyz=pose[0].tolist(), **horizontal)
            return refusal
        if dry_run:
            return {"reachable": True, "executed": False}
        return self.state()[arm]

    def move_arms(self, poses, seconds=1.0):
        _validate_action(poses, seconds)
        targets = {arm: _pose(**spec) for arm, spec in poses.items()}
        self.motion.move_arms(targets, seconds)
        return self.state()

    def gripper(self, arm, opening):
        return self.set_grippers({arm: opening})[arm]

    def set_grippers(self, openings, seconds=0.45):
        _validate_action(openings, seconds)
        angles = {}
        for arm, opening in openings.items():
            finite_number(opening, "Gripper opening")
            if not 0 <= opening <= 1:
                raise ValueError("Gripper opening must be in [0,1]")
            angles[arm] = _CLOSED + opening * (_OPEN - _CLOSED)
        self.motion.set_grippers(angles, seconds)
        return self.state()

    def home(self, arm="both"):
        if arm not in (*_ARMS, "both"):
            raise ValueError("Choose left, right or both")
        sides = _ARMS if arm == "both" else (arm,)
        return self.motion.return_to_start(sides)

    def wait(self, n):
        if type(n) is not int or not 1 <= n <= 200:
            raise ValueError("Wait requires 1 to 200 ticks")
        self.motion.hold(n / FPS)
        return self.state()

    def verdict(self):
        self.motion.check_viewer()
        if self.task in _PLACEMENT_SCORES:
            report = self.score.report(self.motion.home_status(self.postures))
        else:
            report = self.score.report()
        return {"success": report["success"], "steps": self.motion.frames, "metrics": report}

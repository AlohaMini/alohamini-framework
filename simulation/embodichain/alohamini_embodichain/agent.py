"""An interactive tabletop episode. Only the scorer reads object poses."""

from collections import deque
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from alohamini._validation import finite_number
from alohamini.agents.cells import Blocked, Dropped, NotExecuted
from alohamini.agents.types import ControlStepLimit, arm_status, move_feedback, tcp_rotation
from alohamini.runtime.control_defaults import LIFT_SPEED_M_S
from alohamini.simulation.frames import vector

from . import TASKS
from .color_sort import SETTLING_FRAMES as SORT_SETTLING_FRAMES
from .color_sort import SortOptions, SortScore
from .jaw_contacts import JawContacts as _JawContacts
from .manipulation import Manipulation, closing_angle, gap_at_pad, grip_offset, pad_offset
from .mug_tree import MugTreeScore
from .runtime import FPS, PHYSICS_HZ, SETTLING_FRAMES, open_world
from .scene import TABLE_Z, make_scene
from .tangram import TangramScore
from .tasks import TabletopScore, tabletop_goal
from .viewer import wait_for_viewer_close

_ARMS = ("left", "right")
_CAMERAS = {"head": "workspace", **{f"{side}_wrist": f"{side}_camera" for side in _ARMS}}
_CLOSED, _OPEN = 0.32, -0.75  # Joint angles used by the physical tabletop demonstrations.
_GRIPPER_STILL_RAD_S = 0.1  # Less than 0.4 mm of pad travel per control tick.
_GRIPPER_SETTLE_TICKS = round(0.30 * FPS)
_CONTACT_PRELOAD_RAD = 0.05  # About 3.6 mm at the pads, under the URDF effort ceiling.
_CLOSE_THRESHOLD = 0.05
_PLACEMENT_SCORES = {
    "color-sort": SortScore,
    "mug-tree": MugTreeScore,
    "tangram": TangramScore,
}
_GOALS = {
    "reach": (
        "Hover the right TCP 7 cm vertically above the centre of the block's top face. "
        f"Stay there for at least {SETTLING_FRAMES} ticks. Do not grasp or move the block."
    ),
    "push": "Leave the whole block on the pad.",
    "color-sort": (
        "Carry both loose cylinders over the rims simultaneously, keep the samples in place, "
        "release, withdraw and return both arms home."
    ),
    "mug-tree": (
        "Grasp the mug wall with the left gripper, raise the lift axis as needed, thread the "
        f"handle onto a peg on the mug tree, release, withdraw, allow {SETTLING_FRAMES} ticks "
        "to settle, and return both arms and the lift axis home."
    ),
    "tangram": (
        "Use the left gripper to grasp each handle in order. Lift each piece at least 25 mm, "
        "carry it above its slot and seat it flat. Open fully, withdraw at least 40 mm and "
        f"allow {SETTLING_FRAMES} ticks to settle. Leave all seated and return both arms home."
    ),
}
_HANDOVER_GOAL = (
    "Lift same-side blocks above the rims together, set each cross-side block upright at the "
    "table centre before the second pickup, keep the examples in their baskets, release, "
    "withdraw and return both arms home."
)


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


def _alternative_orientations(rotation, pitch, yaw, roll):
    # Try the closest tilt without twisting the hand before other wrist orientations.
    tried = [rotation]
    candidates = (
        (45, yaw, roll),
        (60, yaw, roll),
        (90, yaw, roll),
        (60, -90, 180),
        (45, -90, 180),
        (0, -90, 180),
        (90, 0, 0),
    )

    def priority(angles):
        return angles[1:] != (yaw, roll), abs(angles[0] - pitch)

    for tilt, heading, twist in sorted(candidates, key=priority):
        candidate = tcp_rotation(tilt, heading, twist)
        if any(np.allclose(candidate, prior, atol=1e-9, rtol=0) for prior in tried):
            continue
        tried.append(candidate)
        yield candidate, dict(pitch=tilt, yaw=heading, roll=twist)


class Backend:
    supports_path_options = True
    supports_grasp_center = True
    table = TABLE_Z
    gap_limits_m = (gap_at_pad(_CLOSED), gap_at_pad(_OPEN))

    def __init__(
        self,
        task: str,
        seed: int = 0,
        asset_dir: Path | None = None,
        *,
        viewer=False,
        cameras=("head",),
        sort: SortOptions | None = None,
    ):
        if task not in _GOALS:
            raise ValueError(f"Choose an interactive task from {', '.join(_GOALS)}")
        self.task = task
        self.control_point = "tcp" if task == "reach" else "pad_midpoint"
        self.step_limit = None
        self._close_goals = {}
        self._grip_limits = {}
        if (
            "head" not in cameras
            or len(set(cameras)) != len(cameras)
            or set(cameras) - _CAMERAS.keys()
        ):
            raise ValueError("Expected head and optional left_wrist and right_wrist cameras")
        self.camera_sources = {role: link for role, link in _CAMERAS.items() if role in cameras}
        self.viewer = viewer
        # The interactive expert's two-colour perception task defaults to a same-side pair.
        preset = (
            sort
            if sort is not None
            else (SortOptions("same_side_pair", prefill="single") if task == "color-sort" else None)
        )
        self.scene = make_scene(task, seed, 0, asset_dir, preset)
        self.table = float(getattr(self.scene, "table_z", TABLE_Z))
        self._dynamic_lift = bool(getattr(self.scene, "dynamic_lift", False))
        goal = (
            _HANDOVER_GOAL
            if task == "color-sort" and any(b.cross for b in self.scene.loose)
            else _GOALS[task]
        )
        self.instruction = f"{TASKS[task]} {goal}"

    def __enter__(self):
        with ExitStack() as stack:
            self.world = stack.enter_context(
                open_world(
                    self.scene,
                    camera=True,
                    depth=True,
                    robot_mask=True,
                    viewer=self.viewer,
                    limit_gripper_effort=True,
                    show_goal=self.task == "push",
                )
            )
            self.wrists = {
                role: self.world.wrist_camera(role, link)
                for role, link in self.camera_sources.items()
                if role != "head"
            }
            if self.task in _PLACEMENT_SCORES:
                self.score = _PLACEMENT_SCORES[self.task](self.world, self.scene)
            else:
                self.score = TabletopScore(
                    self.world, self.task, tabletop_goal(self.scene, self.task)
                )
            self.contacts = getattr(self.score, "contacts", None) or _JawContacts(self.world)
            self.postures = deque(maxlen=SETTLING_FRAMES)
            self._close_goals.clear()
            self._grip_limits.clear()
            self.motion = Manipulation(
                self.world,
                viewer=self.viewer,
                after_step=self._observe,
                constrain_target=self._limit_grippers,
            )
            self.motion.hold(0.55 if self.task == "color-sort" else 0.25)
            self.cleanup = stack.pop_all()
        return self

    def __exit__(self, *_):
        self.cleanup.close()

    def wait_for_viewer_close(self):
        wait_for_viewer_close(self.world.sim)

    def enable_step_budget(self):
        # Single, double and multi-object / handover budgets in simulated seconds.
        if self.task == "color-sort" and (
            len(self.scene.loose) > 2 or any(b.cross for b in self.scene.loose)
        ):
            seconds = 240
        else:
            seconds = {
                "reach": 80,
                "push": 80,
                "color-sort": 160,
                "mug-tree": 180,
                "tangram": 240,
            }[self.task]
        self.step_limit = round(seconds * FPS)

    def _observe(self):
        self.contacts.update(self.world)
        self.score.observe()
        if self.task in _PLACEMENT_SCORES:
            self.postures.append(self.world.joints())
        if self.step_limit is not None and self.motion.frames >= self.step_limit:
            raise ControlStepLimit

    def supports_tool(self, name: str) -> bool:
        if name == "set_lift":
            return self._dynamic_lift
        return hasattr(self, name)

    def _lift_limits_m(self) -> list[float]:
        lo, hi = self.world.command_limits.get(
            "vertical_move", self.world.space.joints["vertical_move"].position_limits
        )
        return [float(lo), float(hi)]

    def action_contract(self):
        contract = {
            "robot_model": "alohamini2pro",
            "frame": "world",
            "control_fps": FPS,
            "physics_hz": PHYSICS_HZ,
            "gripper_closed_rad": _CLOSED,
            "gripper_open_rad": _OPEN,
            "home_moves_gripper": False,
        }
        if self._dynamic_lift:
            contract["dynamic_lift"] = True
            contract["home_moves_lift"] = True
        return contract

    def describe(self):
        settle = SORT_SETTLING_FRAMES if self.task == "color-sort" else SETTLING_FRAMES
        text = (
            f"AlohaMini2 Pro, X forward, Y left, Z up. Table z={self.table} m. "
            f"One tick is {1 / FPS:g} s. The head camera provides RGB and optical depth. "
            f"Gripper control is limited to {_CLOSED} rad (0) to {_OPEN} rad (1). "
            "Home restores the selected arm joints and preserves the gripper. "
            f"Let the pose settle for at least {settle} ticks after the move. "
        )
        if self._dynamic_lift:
            text += (
                "Use set_lift(height_m) to adjust the lift column height; "
                "home('both') also returns the lift axis to its starting height. "
            )
        return text

    def cameras(self):
        return self.world.camera_views(self.wrists)

    def state(self):
        joints = dict(zip(self.world.names, self.world.joints().tolist(), strict=True))
        result = {"step": self.motion.frames}
        if self.step_limit is not None:
            result["step_limit"] = self.step_limit
        if self._dynamic_lift:
            result["lift_m"] = float(joints["vertical_move"])
            result["lift_limits_m"] = self._lift_limits_m()
        for side in _ARMS:
            angle = joints[f"{side}_gripper"]
            names = self.world.robot.cfg.control_parts[f"{side}_arm"]
            tcp = self.world.link_pose(f"{side}_tcp")
            drive = self.motion.target[self.world.names.index(side + "_gripper")]
            goal_angle = self._close_goals.get(side, float(drive))
            opening = float(np.clip((angle - _CLOSED) / (_OPEN - _CLOSED), 0, 1))
            goal = float(np.clip((goal_angle - _CLOSED) / (_OPEN - _CLOSED), 0, 1))
            if goal >= 0.9 or opening < 0.05:
                holding = False
            elif self.contacts.ticks[side] >= 3 and opening >= goal - 0.01:
                holding = True
            elif self.contacts.ticks[side] or opening >= 0.95:
                holding = None
            else:
                speed = self.world.robot.get_qvel(name=f"{side}_eef").item()
                holding = False if abs(speed) <= _GRIPPER_STILL_RAD_S else None
            result[side] = arm_status(
                {
                    "xyz": tcp[:3, 3].tolist(),
                    "rotation": tcp[:3, :3].tolist(),
                    "joints": [joints[name] for name in names],
                    "opening": opening,
                    "gripper_rad": angle,
                },
                goal=goal,
                holding=holding,
                width_m=gap_at_pad(angle),
            )
        return result

    def goto(
        self,
        arm,
        xyz,
        *,
        pitch=90.0,
        yaw=0.0,
        roll=0.0,
        dry_run=False,
        grip=None,
        path="auto",
        contact=False,
        gentle=False,
        grasp_width_m=None,
        _pivot_offset=None,
    ):
        point, rotation = _pose(xyz, pitch=pitch, yaw=yaw, roll=roll)
        if (
            arm not in _ARMS
            or path not in ("line", "auto", "swing")
            or any(type(v) is not bool for v in (dry_run, contact, gentle))
        ):
            raise ValueError("Invalid arm, path or motion option")
        if grip is not None:
            grip = self._gripper_target(grip)
        # Scripts can request the grasp center directly. Adapters that already converted
        # it to a TCP target supply the local offset only for alternative orientations.
        tip, offset = point, None
        goal = {}
        if grasp_width_m is not None:
            if _pivot_offset is not None:
                raise ValueError("grasp_width_m already defines the grasp offset")
            offset = grip_offset(grasp_width_m)
            tip = point - rotation @ offset
            goal.update(grasp_center=point.tolist(), grasp_width_m=grasp_width_m)
        elif _pivot_offset is not None:
            offset = vector(_pivot_offset, 3, "TCP pivot offset")
        goal["target"] = tip.tolist()
        before = self.state()
        try:
            kind, indices, trajectory = self.motion.plan_tcp(
                arm, tip, rotation, path=path, gentle=gentle, grip=grip
            )
        except ValueError as exc:
            refusal = dict(
                ok=False,
                reachable=False,
                reached=False,
                moved=False,
                executed=False,
                dry_run=dry_run,
                reason=str(exc),
                steps=0,
                **goal,
            )
            for candidate, angles in _alternative_orientations(rotation, pitch, yaw, roll):
                trial = tip if offset is None else tip + (rotation - candidate) @ offset
                try:
                    self.motion.plan_tcp(arm, trial, candidate, path=path, gentle=gentle, grip=grip)
                except ValueError:
                    continue
                if grasp_width_m is not None:
                    angles["grasp_width_m"] = grasp_width_m
                alternative = point if grasp_width_m is not None else trial
                refusal["reachable_alternative"] = dict(arm=arm, xyz=alternative.tolist(), **angles)
                break
            if dry_run:
                return refusal
            raise NotExecuted(f"Move not executed: {refusal}") from exc
        if dry_run:
            return dict(
                before[arm],
                reachable=True,
                reached=True,
                ok=True,
                moved=False,
                executed=False,
                blocked=False,
                dry_run=True,
                path=kind,
                steps=len(trajectory),
                **goal,
            )
        if grip is not None:
            self._request_grip(arm, grip)
        self.motion.follow_tcp(indices, trajectory)
        state = self.state()
        actual = state[arm]
        dropped = (
            before[arm]["holding"] is True
            and actual["holding"] is False
            and (grip is None or actual["goal"] <= _CLOSE_THRESHOLD)
        )
        result = move_feedback(
            actual, tip, rotation, steps=state["step"] - before["step"], path=kind, dropped=dropped
        )
        result.update(goal)
        if not contact:
            if dropped:
                raise Dropped(f"{arm} gripper lost its hold at {actual['xyz']}")
            if result["lag_mm"] > 25:
                raise Blocked(
                    f"{arm} arm stopped {result['lag_mm']:.1f} mm short at {actual['xyz']}"
                )
        return result

    def move_arms(self, poses, seconds=1.0):
        _validate_action(poses, seconds)
        targets = {arm: _pose(**spec) for arm, spec in poses.items()}
        self.motion.move_arms(targets, seconds)
        return self.state()

    def gripper(self, arm, opening, *, grasp_width_m=None):
        initial = self.motion.frames
        if grasp_width_m is None:
            result = self.set_grippers({arm: opening})[arm]
        else:
            if arm not in _ARMS or opening != 0:
                raise ValueError("Specify an arm and close the gripper for a measured grasp")
            angle = closing_angle(grasp_width_m, overtravel_m=0.0015)
            self._request_grip(arm, angle)
            self.motion.set_grippers({arm: angle}, 0.55)
            self._settle_grippers([arm])
            result = dict(self.state()[arm], grasp_width_m=grasp_width_m)
        return dict(result, steps=self.motion.frames - initial)

    @staticmethod
    def _gripper_target(opening):
        finite_number(opening, "Gripper opening")
        if not 0 <= opening <= 1:
            raise ValueError("Gripper opening must be in [0,1]")
        return _CLOSED + opening * (_OPEN - _CLOSED)

    def grasp_offset(self, arm, opening):
        """Local TCP-to-pad midpoint for a measured or requested gripper opening."""
        if arm not in _ARMS:
            raise ValueError("Choose left or right")
        return pad_offset(gap_at_pad(self._gripper_target(opening)))

    def _request_grip(self, arm, angle):
        # Preserve the requested close for feedback even when the drive stops on contact.
        if angle >= self._gripper_target(_CLOSE_THRESHOLD):
            self._close_goals[arm] = angle
        else:
            self._close_goals.pop(arm, None)
            self._grip_limits.pop(arm, None)

    def _limit_grippers(self, target):
        for arm in self._close_goals:
            i = self.world.names.index(arm + "_gripper")
            if arm not in self._grip_limits and self.contacts.held_ids[arm]:
                # Latch once. Recomputing from every sample would keep squeezing on each tick.
                self._grip_limits[arm] = self.world.joints()[i] + _CONTACT_PRELOAD_RAD
            if arm in self._grip_limits:
                target[i] = min(target[i], self._grip_limits[arm])

    def _settle_grippers(self, arms):
        indices = [self.world.names.index(arm + "_gripper") for arm in arms]
        previous = self.world.joints()[indices]
        still = 0
        for _ in range(_GRIPPER_SETTLE_TICKS):
            self.motion.hold(1 / FPS)
            current = self.world.joints()[indices]
            speed = np.max(np.abs(current - previous)) * FPS
            still = still + 1 if speed <= _GRIPPER_STILL_RAD_S else 0
            if still >= 2 and all(self.contacts.ticks[s] not in (1, 2) for s in arms):
                break
            previous = current

    def set_grippers(self, openings, seconds=0.45):
        _validate_action(openings, seconds)
        angles = {arm: self._gripper_target(opening) for arm, opening in openings.items()}
        for arm, angle in angles.items():
            self._request_grip(arm, angle)
        self.motion.set_grippers(angles, seconds)
        if any(arm in self._close_goals for arm in angles):
            self._settle_grippers(angles)
        return self.state()

    def set_lift(self, height_m, *, seconds=None, dry_run=False):
        if type(dry_run) is not bool:
            raise ValueError("dry_run must be boolean")
        if not self._dynamic_lift:
            raise ValueError(f"Task {self.task!r} uses a fixed lift height")
        finite_number(height_m, "height_m")
        lo, hi = self._lift_limits_m()
        if not np.float32(lo) <= np.float32(height_m) <= np.float32(hi):
            raise ValueError(f"Lift height {float(height_m):.4f} m outside [{lo:.4f}, {hi:.4f}] m")
        current = float(self.world.joints()[self.world.names.index("vertical_move")])
        if seconds is not None:
            finite_number(seconds, "Motion duration")
            if not 0 < seconds <= 20:
                raise ValueError("Lift duration must be positive and at most 20 seconds")
            duration = float(seconds)
        else:
            duration = max(1 / FPS, abs(float(height_m) - current) / LIFT_SPEED_M_S)
        if dry_run:
            return {
                "reachable": True,
                "executed": False,
                "height_m": float(height_m),
                "duration_s": float(duration),
            }
        self.motion.set_lift(float(height_m), duration)
        return self.state()

    def home(self, arm="both"):
        if arm not in (*_ARMS, "both"):
            raise ValueError("Choose left, right or both")
        sides = _ARMS if arm == "both" else (arm,)
        initial = self.motion.frames
        result = self.motion.return_to_start(
            sides,
            preserve_grip=True,
            include_lift=arm == "both" and self._dynamic_lift,
        )
        return dict(result, steps=self.motion.frames - initial)

    def wait(self, n):
        if type(n) is not int or not 1 <= n <= 200:
            raise ValueError("Wait requires 1 to 200 ticks")
        self.motion.hold(n / FPS)
        return self.state()

    def verdict(self):
        self.motion.check_viewer()
        if self.task in _PLACEMENT_SCORES:
            report = self.score.report(
                self.motion.home_status(
                    self.postures,
                    preserve_grip=True,
                    include_lift=self._dynamic_lift,
                )
            )
        else:
            report = self.score.report()
        return {"success": report["success"], "steps": self.motion.frames, "metrics": report}

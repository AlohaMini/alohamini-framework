"""Joint targets for contact-based pick and place with the AlohaMini grippers."""

import time

import numpy as np
import torch

from alohamini._validation import finite_number

from .runtime import FPS, SETTLING_FRAMES, control_step
from .viewer import task_viewer_open

_DEFAULT_GRIP_TILT = np.deg2rad(42.0)


def _yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


def grip_rotation(yaw, tilt=_DEFAULT_GRIP_TILT):
    # The URDF TCP points along +X towards the fingertips. +Y crosses the jaw gap.
    width = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    horizontal = np.array([width[1], -width[0], 0.0])
    if horizontal[0] < 0:
        horizontal = -horizontal
    approach = np.sin(tilt) * horizontal + np.array([0.0, 0.0, -np.cos(tilt)])
    return np.column_stack([approach, width, np.cross(approach, width)])


def _validate_width(width):
    finite_number(width, "Grasp width")
    if not 0.012 <= width <= 0.060:
        raise ValueError("Object width outside the supported grasp range of 0.012–0.060 m")


def grip_offset(width):
    _validate_width(width)
    return pad_offset(width)


def pad_offset(width):
    """Midpoint of the finger pads in the TCP frame for a measured jaw gap."""
    # The fixed pad starts 7 mm off centre, measured 10 mm behind the URDF TCP.
    return np.array([-0.010, -0.007 + width / 2 + 0.001, -0.001])


def gap_at_pad(angle):
    """Approximate gap at the working depth of the AlohaMini2 Pro finger pads."""
    return max(0.0, 0.0275 - 0.073 * angle)


def closing_angle(width, *, overtravel_m=0.004):
    # At the working depth, one radian changes the gap by about 73 mm.
    _validate_width(width)
    return float(np.clip((0.0275 - width + overtravel_m) / 0.073, -0.60, 0.30))


class UnreachablePose(ValueError):
    """A sampled trajectory has no continuous IK solution within joint limits."""


class Manipulation:
    def __init__(
        self, world, capture=None, viewer=False, after_step=None, *, constrain_target=None
    ):
        self.world = world
        self.capture = capture
        self.viewer = viewer
        self.after_step = after_step
        self.constrain_target = constrain_target
        self.frames = 0
        self.target = world.drive[0, world.indices].cpu().numpy().copy()
        self.start = self.target.copy()
        self.deadline = time.monotonic()

    def check_viewer(self):
        if self.viewer and not task_viewer_open(self.world.sim):
            raise RuntimeError("Viewer closed before the task finished")

    def _tick(self):
        self.check_viewer()
        if self.constrain_target is not None:
            self.constrain_target(self.target)
        control_step(self.world, self.target, capture=self.capture, viewer=self.viewer)
        self.frames += 1
        if self.after_step is not None:
            self.after_step()
        if self.viewer:
            self.check_viewer()
            now = time.monotonic()
            self.deadline = max(self.deadline + 1 / FPS, now)
            self.world.sim.sleep(self.deadline - now)

    def hold(self, seconds):
        for _ in range(round(seconds * FPS)):
            self._tick()

    def _ramp(self, indices, goal, seconds, *, dry_run=False):
        start = self.target[indices].copy()
        if np.any(np.abs(goal - start) > np.pi):
            raise UnreachablePose(
                "Motion would change IK branch and rotate a joint more than half a turn"
            )
        if dry_run:
            return
        # Keep the nominal 2 rad/s mean rate. The peak slope of 3t² - 2t³
        # is 1.5, so slower joints can require a longer shared ramp.
        duration = np.max(abs(goal - start)) / 2
        if (limits := getattr(self.world, "velocity_limits", None)) is not None:
            duration = max(duration, np.max(1.5 * abs(goal - start) / limits[indices]))
        if (accel := getattr(self.world, "acceleration_limits", None)) is not None:
            # The cubic's peak acceleration occurs at its endpoints.
            duration = max(duration, np.max(np.sqrt(6 * abs(goal - start) / accel[indices])))
        steps = max(1, round(FPS * seconds), int(np.ceil(FPS * duration)))
        for i in range(1, steps + 1):
            t = i / steps
            # Assign the endpoint exactly. Subtract/add cancellation in
            # float32 can otherwise cross an inward command limit at Home.
            self.target[indices] = (
                goal if i == steps else start + (goal - start) * (t * t * (3.0 - 2.0 * t))
            )
            self._tick()

    def _solve(self, side, tip, rotation, *, initial=None):
        part = side + "_arm"
        robot = self.world.robot
        indices = [self.world.names.index(name) for name in robot.cfg.control_parts[part]]
        pose = torch.eye(4, dtype=torch.float32, device=robot.device)
        pose[:3, :3] = torch.as_tensor(rotation, dtype=pose.dtype, device=robot.device)
        pose[:3, 3] = torch.as_tensor(tip, dtype=pose.dtype, device=robot.device)
        seed = self.target[indices] if initial is None else initial
        seed = torch.as_tensor(seed[None], device=robot.device, dtype=pose.dtype)
        ok, goal = robot.compute_ik(pose[None], joint_seed=seed, name=part)
        if not ok.item():
            raise UnreachablePose(f"No {side}-arm IK solution at TCP {np.round(tip, 4).tolist()} m")
        goal = goal[0].detach().cpu().numpy()
        if not np.all(np.isfinite(goal)):
            raise ValueError("IK returned a nonfinite joint target")
        for i, q in zip(indices, goal, strict=True):
            joint = self.world.space.joints[self.world.names[i]]
            lo, hi = getattr(self.world, "command_limits", {}).get(
                joint.name, joint.position_limits
            )
            if not np.float32(lo) <= q <= np.float32(hi):
                raise UnreachablePose(f"IK target for {joint.name} exceeds the model limits")
        return indices, goal

    def plan_tcp(self, side, tip, rotation, *, path, gentle, grip):
        """Solve and validate the whole path before commanding either the arm or the jaw."""
        from scipy.spatial.transform import Rotation, Slerp

        indices, goal = self._solve(side, tip, rotation)
        start = self.target[indices]
        origin = self.world.link_pose(side + "_tcp")
        goals = [goal]
        kind = "swing"
        if path != "swing":
            rotations = Rotation.from_matrix([origin[:3, :3], rotation])
            distance = np.linalg.norm(origin[:3, 3] - tip)
            turn = (rotations[0].inv() * rotations[1]).magnitude()
            count = max(1, int(np.ceil(max(distance / 0.01, turn / np.deg2rad(6)))))
            if count > 200:
                raise ValueError("Requested TCP path exceeds the workspace")
            times = np.linspace(0, 1, count + 1)[1:]
            previous = start
            line = []
            try:
                for t, r in zip(times, Slerp([0, 1], rotations)(times).as_matrix(), strict=True):
                    position = origin[:3, 3] * (1 - t) + tip * t
                    _, q = self._solve(side, position, r, initial=previous)
                    if np.max(abs(q - previous)) > np.pi / 2:
                        raise ValueError("Line would switch IK branch")
                    line.append(q)
                    previous = q
            except ValueError:
                if path == "line":
                    raise
            else:
                goals, kind = line, "line"
        if kind == "swing" and np.max(abs(goal - start)) > np.pi:
            raise ValueError("Swing would change IK branch")
        if grip is not None:
            indices.append(self.world.names.index(side + "_gripper"))
        samples = []
        previous = start
        speed = 1.0 if gentle else 2.0
        # Round cumulative times so the number of IK waypoints cannot shorten the move.
        ticks = np.rint(np.linspace(0, 1.2 * FPS, len(goals) + 1)).astype(int)
        for q, duration in zip(goals, np.diff(ticks), strict=True):
            steps = max(
                1,
                duration,
                int(np.ceil(FPS * np.max(abs(q - previous)) / speed)),
            )
            t = np.arange(1, steps + 1)[:, None] / steps
            samples.append(previous + t * (q - previous))
            previous = q
        trajectory = np.concatenate(samples)
        if grip is not None:
            current = self.target[indices[-1]]
            amount = np.minimum(np.arange(1, len(trajectory) + 1) / (0.45 * FPS), 1)
            trajectory = np.column_stack((trajectory, current + (grip - current) * amount))
        return kind, indices, trajectory

    def follow_tcp(self, indices, trajectory):
        for target in trajectory:
            self.target[indices] = target
            self._tick()

    def _move(self, side, tip, rotation, seconds):
        indices, goal = self._solve(side, tip, rotation)
        self._ramp(indices, goal, seconds)

    def move_arms(self, poses, seconds, *, dry_run=False):
        """Solve both poses from the current targets, then advance one shared trajectory."""
        indices, goals = [], []
        for side, (tip, rotation) in poses.items():
            arm_indices, arm_goal = self._solve(side, tip, rotation)
            indices.extend(arm_indices)
            goals.extend(arm_goal)
        self._ramp(indices, np.asarray(goals), seconds, dry_run=dry_run)

    def set_grippers(self, angles, seconds):
        indices = [self.world.names.index(side + "_gripper") for side in angles]
        self._ramp(indices, np.array(list(angles.values())), seconds)

    def set_lift(self, height_m: float, seconds: float = 1.0):
        finite_number(height_m, "Lift height")
        index = self.world.names.index("vertical_move")
        lo, hi = self.world.command_limits.get(
            "vertical_move", self.world.space.joints["vertical_move"].position_limits
        )
        if not np.float32(lo) <= np.float32(height_m) <= np.float32(hi):
            raise ValueError(f"Lift target {height_m} m outside [{lo}, {hi}] m")
        self._ramp([index], np.array([height_m], dtype=float), seconds)

    def _home_joints(self, sides, *, preserve_grip):
        names = [
            name
            for side in sides
            for part in (("arm",) if preserve_grip else ("arm", "eef"))
            for name in self.world.robot.cfg.control_parts[f"{side}_{part}"]
        ]
        return names, [self.world.names.index(name) for name in names]

    def home_status(
        self, window, sides=("left", "right"), *, preserve_grip=False, include_lift=False
    ):
        names, indices = self._home_joints(sides, preserve_grip=preserve_grip)
        samples = np.stack(window)
        error = np.max(np.abs(samples[:, indices] - self.start[indices]), axis=0)
        worst = int(np.argmax(error))
        tolerance = float(np.deg2rad(2.0))
        reached = bool(error[worst] <= tolerance)
        status = {
            "reached": reached,
            "worst_joint": names[worst],
            "max_joint_error_rad": float(error[worst]),
            "tolerance_rad": tolerance,
        }
        if include_lift:
            lift_idx = self.world.names.index("vertical_move")
            lift_err = float(np.max(np.abs(samples[:, lift_idx] - self.start[lift_idx])))
            lift_tol = 0.005
            status["reached"] = bool(reached and lift_err <= lift_tol)
            status["lift_error_m"] = lift_err
            status["lift_tolerance_m"] = lift_tol
        return status

    def return_to_start(self, sides=("left", "right"), *, preserve_grip=False, include_lift=False):
        """Return selected joints to their initial targets and verify measured posture."""
        _, indices = self._home_joints(sides, preserve_grip=preserve_grip)
        self._ramp(indices, self.start[indices], 1.6)
        if include_lift:
            lift_idx = self.world.names.index("vertical_move")
            self._ramp([lift_idx], np.array([self.start[lift_idx]]), 1.0)
        self.hold(0.25)
        window = []
        for _ in range(SETTLING_FRAMES):
            self.hold(1 / FPS)
            window.append(self.world.joints())
        return self.home_status(
            window, sides, preserve_grip=preserve_grip, include_lift=include_lift
        )

    def _gripper(self, side, angle, seconds):
        index = self.world.names.index(side + "_gripper")
        self._ramp([index], np.array([angle]), seconds)

    def pick_place(
        self,
        side,
        uid,
        grasp_xyz,
        release_xyz,
        *,
        width_m,
        clearance_z,
        yaw=0.0,
        tilt=_DEFAULT_GRIP_TILT,
        placement_yaw=0.0,
    ):
        """Transport an object by jaw contact, with pose feedback during placement.

        Positions denote the midpoint of the contacts. Angles are in radians, distances
        in metres. The reported lift is measured after settling at the carry height.
        """
        grasp = np.asarray(grasp_xyz, dtype=float)
        release = np.asarray(release_xyz, dtype=float)
        offset = grip_offset(width_m)
        if clearance_z <= max(grasp[2], release[2]):
            raise ValueError("Clearance outside the supported grasp range")
        body = self.world.objects[uid]

        def measured():
            return body.get_local_pose(to_matrix=True)[0].detach().cpu().numpy().copy()

        initial = measured()
        turn = _yaw_matrix(placement_yaw)
        goal = release + turn @ (initial[:3, 3] - grasp)
        rotation = grip_rotation(yaw, tilt)

        def move(center, seconds):
            self._move(side, center - rotation @ offset, rotation, seconds)

        carry = grasp.copy()
        carry[2] = clearance_z
        self._gripper(side, -0.75, 0.30)
        move(carry, 1.0)
        move(grasp, 0.80)
        angle = closing_angle(width_m)
        self._gripper(side, angle, 0.55)
        self.hold(0.15)
        move(carry, 0.78)
        self.hold(0.20)
        lift_z = measured()[2, 3]
        lifted_m = float(lift_z - initial[2, 3])

        def release_failed_grasp():
            self._gripper(side, -0.75, 0.30)
            self.hold(0.30)
            return {
                "lifted_m": lifted_m,
                "carried": False,
                "release_error_xy_m": None,
                "end_xyz_m": measured()[:3, 3].tolist(),
            }

        if lifted_m < 0.018:
            return release_failed_grasp()
        rotation = turn @ rotation
        carry = release.copy()
        carry[2] = clearance_z
        move(carry, 1.0)
        self.hold(0.15)
        carried = measured()
        # Correct residual grip offsets only while the object follows the arm.
        if lift_z - carried[2, 3] > 0.025 or np.linalg.norm(goal[:2] - carried[:2, 3]) > 0.04:
            return release_failed_grasp()

        # Correct hand/object offsets while free of the fixture.
        for _ in range(2):
            obj = measured()
            delta = goal[:2] - obj[:2, 3]
            yaw_error = turn @ initial[:3, :3] @ obj[:3, :3].T
            twist = np.arctan2(yaw_error[1, 0], yaw_error[0, 0])
            if np.linalg.norm(delta) < 0.0005 and abs(twist) < 0.008:
                break
            rotation = _yaw_matrix(np.clip(twist, -0.12, 0.12)) @ rotation
            carry[:2] += np.clip(delta, -0.012, 0.012)
            move(carry, 0.22)
            self.hold(0.1)
        # Use two short vertical segments near the surface to limit lateral joint-space arcs.
        place = carry.copy()
        place[2] += goal[2] - measured()[2, 3]
        preplace = place.copy()
        preplace[2] += 0.018
        move(preplace, 0.60)
        self.hold(0.10)
        place[:2] += np.clip(goal[:2] - measured()[:2, 3], -0.006, 0.006)
        move(place, 0.45)
        self.hold(0.15)
        error = float(np.linalg.norm(goal[:2] - measured()[:2, 3]))
        self._gripper(side, -0.75, 0.42)
        move(carry, 0.55)
        self.hold(0.30)
        return {
            "lifted_m": lifted_m,
            "carried": True,
            "release_error_xy_m": error,
            "end_xyz_m": measured()[:3, 3].tolist(),
        }

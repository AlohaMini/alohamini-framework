"""Scripted demonstrations. Task acceptance uses measured poses after settling."""

import time
from collections import deque

import numpy as np
import torch

from alohamini.simulation.frames import rotation_rpy

from . import PRINTED_TASKS, TASKS, printed_task
from .runtime import FPS, SETTLING_FRAMES, SUBSTEPS, control_step, tabletop_initial_positions
from .scene import BLOCK_HALF, GOAL_HALF, TABLE_Z
from .viewer import task_viewer_open


def tabletop_goal(scene, task):
    if task == "reach":
        return np.array([*scene.block_xy, TABLE_Z + 2 * BLOCK_HALF + 0.07])
    return np.array([*scene.goal_xy, TABLE_Z + BLOCK_HALF])


class TabletopScore:
    """Score measured motion independently of the controller producing it."""

    def __init__(self, world, task, goal):
        self.world = world
        self.task = task
        self.goal = goal
        self.initial = world.block_xyz()
        self.tail = deque(maxlen=SETTLING_FRAMES)
        self.footprints = deque(maxlen=SETTLING_FRAMES)
        self.max_displacement = 0.0

    def observe(self):
        if self.task == "reach":
            travel = np.linalg.norm(self.world.block_xyz() - self.initial)
            self.max_displacement = max(self.max_displacement, float(travel))
            self.tail.append(self.world.tcp_xyz())
        else:
            pose = self.world.block.get_local_pose(to_matrix=True)[0].cpu().numpy()
            self.tail.append(pose[:3, 3].copy())
            self.footprints.append(BLOCK_HALF * np.abs(pose[:2, :3]).sum(axis=1))

    def report(self):
        if len(self.tail) < SETTLING_FRAMES:
            return {"success": False}
        tail = np.asarray(self.tail)
        error = float(np.linalg.norm(tail - self.goal, axis=1).max())
        block = self.world.block_xyz()
        displacement = float(np.linalg.norm(block[:2] - self.initial[:2]))
        if self.task == "reach":
            success = error <= 0.01 and self.max_displacement <= 0.006
        else:
            # The entire rotated footprint must fit throughout the settling window.
            success = (
                (np.abs(tail[:, :2] - self.goal[:2]) + self.footprints).max() <= GOAL_HALF
                and np.abs(tail[:, 2] - self.goal[2]).max() <= 0.005
                and displacement >= 0.07
            )
        report = {
            "success": bool(success),
            "goal_xyz_m": self.goal.tolist(),
            "terminal_max_error_m": error,
            "block_start_m": self.initial.tolist(),
            "block_end_m": block.tolist(),
            "block_travel_xy_m": displacement,
            "tcp_end_m": self.world.tcp_xyz().tolist(),
        }
        if self.task == "reach":
            report["max_block_displacement_m"] = self.max_displacement
        return report


def _trajectory(world, scene, task):
    x, y = scene.block_xy
    goal = tabletop_goal(scene, task)
    posture = world.drive[0, world.indices].cpu().numpy().copy()
    keys, times = [posture.copy()], [0.0]
    pitch = 0.0
    if task == "reach":
        waypoints = [(1.5, goal)]
    else:
        # The fixed jaw contacts the near side of the block during the lateral sweep.
        lift = posture[world.names.index("vertical_move")]
        dz = lift - np.float32(tabletop_initial_positions()["vertical_move"])
        if dz:
            # Keep the pitch axis at its original height relative to the
            # shoulder while the TCP follows the same sweep above the table.
            wrist = world.link_pose("right_Wrist_Pitch_Roll")
            offset = np.linalg.solve(world.link_pose("right_tcp"), wrist)[:3, 3]
            length, rise = -offset[0], -offset[2]
            pitch = np.arcsin((rise + dz) / np.hypot(length, rise)) - np.arctan2(rise, length)
        posture[world.names.index("right_gripper")] = -0.15
        start_y, end_y = y + 0.08, scene.goal_xy[1] + 0.070
        tip_x, push_z = x - 0.014, TABLE_Z + 0.029
        waypoints = [
            (1.25, (tip_x, start_y, 0.85)),
            (2.2, (tip_x, start_y, push_z)),
            (3.7, (tip_x, end_y, push_z)),
            (4.8, (tip_x, end_y, 0.88)),
        ]
    seed = world.robot.get_qpos(name="right_arm")
    indices = [world.names.index(n) for n in world.robot.cfg.control_parts["right_arm"]]
    rotation = rotation_rpy([0, pitch, 0]) @ np.diag([1.0, -1.0, -1.0])
    for t, xyz in waypoints:
        pose = torch.eye(4)
        pose[:3, :3] = torch.as_tensor(rotation)
        pose[:3, 3] = torch.tensor(xyz)
        ok, seed = world.robot.compute_ik(pose[None], joint_seed=seed, name="right_arm")
        if not ok.item():
            raise RuntimeError(f"Right-arm IK failed at {xyz} m")
        current = posture.copy()
        current[indices] = seed[0].detach().cpu().numpy()
        for joint, value in zip(world.space.joints.values(), current, strict=True):
            lo, hi = world.command_limits[joint.name]
            if not np.float32(lo) <= value <= np.float32(hi):
                raise ValueError(f"{joint.name} target {value} is outside [{lo}, {hi}]")
        keys.append(current)
        times.append(t)
    return np.array(times), np.stack(keys), goal


def rollout(world, scene, task, *, capture=None, viewer=False):
    """Frame k observes state and RGB before the command for [k/fps, (k+1)/fps)."""
    if task in PRINTED_TASKS:
        result = printed_task(task).rollout(world, scene, capture=capture, viewer=viewer)
        return {"mode": "physics", **result}
    if task not in TASKS:
        raise ValueError(f"Unknown tabletop task: {task}")
    world.sim.update(step=SUBSTEPS, render_final_step=False)
    times, keys, goal = _trajectory(world, scene, task)
    frames = round((times[-1] + 0.6) * FPS)
    score = TabletopScore(world, task, goal)
    deadline = time.monotonic()
    for k in range(frames):
        t = k / FPS
        target = np.array([np.interp(t, times, column) for column in keys.T], dtype=np.float32)
        control_step(world, target, capture=capture, viewer=viewer)
        score.observe()
        if viewer:
            if not task_viewer_open(world.sim):
                raise RuntimeError("Viewer closed before the task finished")
            deadline += 1 / FPS
            world.sim.sleep(max(0, deadline - time.monotonic()))
    return {
        **scene.description(),
        "mode": "physics",
        "task": task,
        "frames": frames,
        **score.report(),
    }

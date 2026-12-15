"""Scripted demonstrations. Task acceptance uses measured poses after settling."""

import time

import numpy as np
import torch

from . import PRINTED_TASKS, TASKS, printed_task
from .runtime import FPS, PHYSICS_HZ
from .scene import BLOCK_HALF, GOAL_HALF, TABLE_Z


def _trajectory(world, scene, task):
    x, y = scene.block_xy
    posture = world.drive[0, world.indices].cpu().numpy().copy()
    keys, times = [posture.copy()], [0.0]
    if task == "reach":
        goal = (x, y, TABLE_Z + 2 * BLOCK_HALF + 0.07)
        waypoints = [(1.5, goal)]
    else:
        # The fixed jaw contacts the near side of the block during the lateral sweep.
        posture[world.names.index("right_gripper")] = -0.15
        goal = (*scene.goal_xy, TABLE_Z + BLOCK_HALF)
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
    for t, xyz in waypoints:
        pose = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))
        pose[:3, 3] = torch.tensor(xyz)
        ok, seed = world.robot.compute_ik(pose[None], joint_seed=seed, name="right_arm")
        if not ok.item():
            raise RuntimeError(f"Right-arm IK failed at {xyz} m")
        current = posture.copy()
        current[indices] = seed[0].detach().cpu().numpy()
        for joint, value in zip(world.space.joints.values(), current, strict=True):
            lo, hi = joint.position_limits
            if not lo <= value <= hi:
                raise ValueError(f"{joint.name} target {value} is outside [{lo}, {hi}]")
        keys.append(current)
        times.append(t)
    return np.array(times), np.stack(keys), np.array(goal)


def rollout(world, scene, task, *, capture=None, viewer=False):
    """Frame k observes state and RGB before the command held on [k/fps, (k+1)/fps)."""
    if task in PRINTED_TASKS:
        result = printed_task(task).rollout(world, scene, capture=capture, viewer=viewer)
        return {"mode": "physics", **result}
    if task not in TASKS:
        raise ValueError(f"Unknown tabletop task: {task}")
    substeps = PHYSICS_HZ // FPS
    world.sim.update(step=substeps, render_final_step=False)
    initial = world.block_xyz()
    times, keys, goal = _trajectory(world, scene, task)
    frames = round((times[-1] + 0.6) * FPS)
    tail, footprints = [], []
    max_block_displacement = 0.0
    deadline = time.monotonic()
    for k in range(frames):
        t = k / FPS
        target = np.array([np.interp(t, times, column) for column in keys.T], dtype=np.float32)
        if capture is not None:
            capture(world.joints(), target.copy(), world.rgb())
        world.command(target)
        world.sim.update(step=substeps, render_final_step=viewer)
        if task == "reach":
            max_block_displacement = np.maximum(
                max_block_displacement, np.linalg.norm(world.block_xyz() - initial)
            )
            if k >= frames - 5:
                tail.append(world.tcp_xyz())
        elif k >= frames - 5:
            pose = world.block.get_local_pose(to_matrix=True)[0].cpu().numpy()
            tail.append(pose[:3, 3].copy())
            footprints.append(BLOCK_HALF * np.abs(pose[:2, :3]).sum(axis=1))
        if viewer:
            if not world.sim.is_viewer_open:
                raise RuntimeError("Viewer closed before the task finished")
            deadline += 1 / FPS
            world.sim.sleep(max(0, deadline - time.monotonic()))
    error = float(np.linalg.norm(np.asarray(tail) - goal, axis=1).max())
    block = world.block_xyz()
    displacement = float(np.linalg.norm(block[:2] - initial[:2]))
    if task == "reach":
        success = error <= 0.01 and max_block_displacement <= 0.006
    else:
        # Check the rotated block's entire XY footprint over the final five ticks.
        tail = np.asarray(tail)
        success = (
            (np.abs(tail[:, :2] - goal[:2]) + footprints).max() <= GOAL_HALF
            and np.abs(tail[:, 2] - goal[2]).max() <= 0.005
            and displacement >= 0.07
        )
    report = {
        **scene.description(),
        "mode": "physics",
        "task": task,
        "success": bool(success),
        "frames": frames,
        "goal_xyz_m": goal.tolist(),
        "terminal_max_error_m": error,
        "block_start_m": initial.tolist(),
        "block_end_m": block.tolist(),
        "block_travel_xy_m": displacement,
        "tcp_end_m": world.tcp_xyz().tolist(),
    }
    if task == "reach":
        report["max_block_displacement_m"] = float(max_block_displacement)
    return report

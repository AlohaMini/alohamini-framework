"""Acceptance checks for the low-speed chair-and-target course."""

import math
from collections import deque

import numpy as np

from alohamini.navigation.obstacles import occupied_contacts
from alohamini.navigation.state import Pose


def confirmed_target_odom(target, history, epoch, now_ns, target_id):
    """Use the pose at stamp_ns. observed_ns is the age of the underlying exposure."""
    if (
        history.epoch != epoch
        or target.get("source") != "measured_metric"
        or target.get("target_id") != target_id
        or target.get("target_confirmed") is not True
    ):
        return None
    stamp, observed = target.get("stamp_ns"), target.get("observed_ns")
    if not all(type(t) is int and 0 <= now_ns - t < 500_000_000 for t in (observed, stamp)):
        return None
    x, y = target.get("x_m"), target.get("y_m")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y)):
        return None
    pose = history.at(stamp * 1e-9)
    return pose.transform(Pose(x, y, 0.0)) if pose is not None else None


def occupancy_guard(initial, live, footprint, pose, margin, target, witnesses):
    """Witness keys belong to this exact map and identify target-only depth votes."""
    if initial is not None and occupied_contacts(initial, footprint, pose, margin):
        return "initial occupied_footprint"
    for i, j in occupied_contacts(live, footprint, pose, margin):
        cx = live.origin[0] + (i + 0.5) * live.resolution
        cy = live.origin[1] + (j + 0.5) * live.resolution
        if target is None or math.hypot(cx - target.x, cy - target.y) > 0.12:
            return "live occupied_footprint"
        if (i, j) not in witnesses:
            return "unattributed live occupied_footprint"
    return None


class ChairDetour:
    def __init__(self):
        self.recent = deque()
        self.initial_grid = None

    def observe(self, now, decision):
        self.recent.append((now, decision.get("reason"), decision["planned_velocity"]["y_m_s"]))
        while self.recent and self.recent[0][0] < now - 3:
            self.recent.popleft()

    def preflight(
        self, now, pose, maps, witnesses, epoch, target, distance, decision, lateral, result
    ):
        self.initial_grid = maps["grid"]
        if not any(
            k[0] == epoch
            and abs(k[1] - maps["stamp_ns"]) < 250_000_000
            and k[3] == self.initial_grid.resolution
            for k in witnesses
        ):
            raise RuntimeError("missing grid attribution stream")
        xy = maps["xy"] - np.array([pose.x, pose.y])
        ca, sa = math.cos(pose.yaw), math.sin(pose.yaw)
        bx, by = ca * xy[:, 0] + sa * xy[:, 1], -sa * xy[:, 0] + ca * xy[:, 1]
        points = maps["xy"][(bx > 0.45) & (bx < 1.25) & (abs(by) < 0.32)]
        right = sum(
            why == "detour_subgoal" and vy < -0.005 for t, why, vy in self.recent if now - t <= 3
        )
        result.update(chair_points=points.tolist(), right_samples=right, cap_m=2.0)
        return (
            distance is not None
            and 1.15 <= target.get("range_from_base_m", 0) <= 2.0
            and target.get("y_m", 0) < 0.02
            and decision["state"] == "TRACKING"
            and not decision.get("stop_source")
            and len(points) >= 3
            and right >= 30
            and lateral < -0.003
        )

    def check(
        self,
        elapsed,
        start,
        pose,
        maps,
        history,
        epoch,
        target,
        target_id,
        distance,
        witnesses_by_stamp,
        config,
        now_ns,
    ):
        live = maps["grid"]
        goal = (
            confirmed_target_odom(target, history, epoch, now_ns, target_id)
            if distance is not None
            else None
        )
        key = (epoch, maps["stamp_ns"], live.origin, live.resolution)
        witnesses = {
            (i, j)
            for i, j, x, y, t in witnesses_by_stamp.get(key, ())
            if goal is not None
            and 0 <= now_ns - t < 500_000_000
            and math.hypot(x - goal.x, y - goal.y) <= 0.12
        }
        hit = occupancy_guard(
            self.initial_grid,
            live,
            config["footprint_m"],
            pose,
            config["planner"]["margin_m"],
            goal,
            witnesses,
        )
        if hit:
            raise RuntimeError("occupancy guard: " + hit)
        ca, sa = math.cos(start.yaw), math.sin(start.yaw)
        dx, dy = pose.x - start.x, pose.y - start.y
        travel, side = ca * dx + sa * dy, -sa * dx + ca * dy
        if (
            distance is None
            or not -0.03 <= travel <= 2.0
            or not -1.05 <= side <= 0.10
            or abs(math.remainder(pose.yaw - start.yaw, math.tau)) > 1.25
            or elapsed > 65
            or (elapsed > 4 and math.hypot(travel, side) < 0.015)
        ):
            raise RuntimeError(f"chair approach envelope: travel={travel} side={side}")

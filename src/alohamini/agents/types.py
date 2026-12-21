"""Data shared by interactive simulators and the native Host."""

import math

import numpy as np

from alohamini.perception.projection import CameraView as CameraView
from alohamini.simulation.frames import rotation_rpy


class ControlStepLimit(Exception):
    """The simulator reached the final control tick of a bounded episode."""


def tcp_rotation(pitch, yaw, roll):
    """Platform TCP angles in degrees. At yaw zero, the fingers close along X."""
    return rotation_rpy(np.deg2rad([roll, pitch, 90.0 + yaw]))


def euler(rotation):
    """Inverse of Rz(yaw) Ry(pitch) Rx(roll). Fix roll at zero at gimbal lock."""
    if rotation is None:
        raise ValueError("Calibrated TCP orientation required")
    r = np.asarray(rotation, float)
    horizontal = math.hypot(r[0, 0], r[1, 0])
    pitch = math.atan2(-r[2, 0], horizontal)
    if horizontal < 1e-7:
        roll, yaw = 0.0, math.atan2(-r[0, 1], r[1, 1])
    else:
        roll, yaw = math.atan2(r[2, 1], r[2, 2]), math.atan2(r[1, 0], r[0, 0])
    return np.rad2deg([roll, pitch, yaw]).tolist()


def tcp_angles(rotation):
    roll, pitch, heading = euler(rotation)
    return [pitch, (heading + 90) % 360 - 180, roll]


def arm_status(arm, *, goal=None, holding=None, width_m=None):
    """Add the tool aliases without changing the measured TCP or joint units."""
    return dict(
        arm,
        at=arm["xyz"],
        angles=tcp_angles(arm["rotation"]) if arm["rotation"] is not None else None,
        gripper=arm["opening"],
        goal=goal,
        holding=holding,
        width_m=width_m,
    )


def move_feedback(arm, target, rotation, *, steps, path, dropped=False):
    """Compare measured and commanded TCP poses in the platform frame."""
    error = float(np.linalg.norm(np.asarray(arm["xyz"]) - target))
    delta = np.asarray(arm["rotation"]).T @ rotation
    degrees = float(np.rad2deg(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))))
    reached = error <= 0.01 and degrees <= 5
    blocked = error > 0.005
    return dict(
        arm,
        ok=reached and not blocked and not dropped,
        reached=reached,
        blocked=blocked,
        moved=True,
        executed=True,
        dry_run=False,
        dropped=dropped,
        steps=steps,
        path=path,
        target=list(target),
        err_mm=error * 1000,
        err_deg=degrees,
        lag_mm=error * 1000,
    )

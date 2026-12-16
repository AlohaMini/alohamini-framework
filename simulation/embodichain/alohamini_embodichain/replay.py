"""Kinematic replay of one calibrated episode in the simulator's world frame."""

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from .viewer import task_viewer_open


@dataclass(frozen=True)
class ObjectTrack:
    """One world-space pose per source frame, in metres and xyz + xyzw order."""

    poses_xyz_xyzw: np.ndarray
    visible: np.ndarray | None = None


def _joint_trajectory(world, names, positions, n):
    if len(names) != len(set(names)) or set(names) != set(world.space.joints):
        raise ValueError("Replay requires every named arm and lift joint exactly once")
    values = np.asarray(positions, dtype=np.float64)
    if values.shape != (n, len(names)):
        raise ValueError(f"Expected {n} × {len(names)} calibrated joint positions")
    invalid = np.argwhere(~np.isfinite(values))
    if invalid.size:
        i, j = invalid[0]
        raise ValueError(f"Source frame {i}, {names[j]}: non-finite joint position")

    ids = [world.robot.joint_names.index(name) for name in names]
    limits = world.robot.get_qpos_limits(joint_ids=ids)
    if limits.shape != (1, len(names), 2):
        raise ValueError("Episode replay requires a single robot instance")
    bounds = limits.detach().cpu().numpy()[0]
    if not np.isfinite(bounds).all() or not np.all(bounds[:, 0] < bounds[:, 1]):
        raise ValueError("Episode replay requires finite, ordered joint travel limits")
    angular = np.array([world.space.joints[name].unit == "rad" for name in names])
    # An encoder can place a valid angle on the neighbouring single-turn interval.
    # Compare at the native joint precision, including exact +/- pi endpoints.
    shifts = np.array([0.0, -math.tau, math.tau])
    options = values[:, :, None] + shifts
    native = options.astype(bounds.dtype)
    legal = (native >= bounds[:, 0, None]) & (native <= bounds[:, 1, None])
    legal[:, ~angular, 1:] = False
    invalid = np.argwhere(~legal.any(axis=2))
    if invalid.size:
        i, j = invalid[0]
        raise ValueError(
            f"Source frame {i}, {names[j]}: {values[i, j]:.7g} has no equivalent "
            f"within its joint limits [{bounds[j, 0]:.7g}, {bounds[j, 1]:.7g}]"
        )

    count = np.zeros(len(names), dtype=int)
    result = np.empty_like(values)
    cols = np.arange(len(names))
    for i in range(n):
        previous = result[i - 1] if i else values[0]
        distance = np.where(legal[i], abs(options[i] - previous[:, None]), np.inf)
        branch = distance.argmin(axis=1)
        result[i] = options[i, cols, branch]
        if i:
            jumps = np.flatnonzero(angular & (distance[cols, branch] >= math.pi - 1e-7))
            if jumps.size:
                j = jumps[0]
                raise ValueError(
                    f"Source frames {i - 1}–{i}, {names[j]}: no unambiguous continuous "
                    f"branch within joint limits ({previous[j]:.4f} to {result[i, j]:.4f} rad)"
                )
        count += branch != 0
    adjusted = {name: int(k) for name, k in zip(names, count, strict=True) if k}
    wrist_excursions = {}
    for j, name in enumerate(names):
        q = result[:, j]
        if "_wrist_" in name and np.ptp(q) >= math.pi:
            wrist_excursions[name] = dict(
                span_rad=float(np.ptp(q)), min_frame=int(q.argmin()), max_frame=int(q.argmax())
            )
    return (
        ids,
        torch.as_tensor(result, dtype=limits.dtype, device=limits.device),
        adjusted,
        wrist_excursions,
    )


def _object_tracks(world, tracks, n, joint_tensor):
    result = {}
    for uid, track in tracks.items():
        obj = world.objects.get(uid)
        if obj is None:
            obj = world.sim.get_visual_object(uid)
        if obj is None or getattr(obj, "body_type", None) not in (None, "static", "kinematic"):
            raise ValueError(
                f"Replay object {uid!r} must be a registered visual, static or kinematic object"
            )
        poses = np.asarray(track.poses_xyz_xyzw, dtype=np.float64)
        visible = np.ones(n, dtype=bool) if track.visible is None else np.asarray(track.visible)
        if poses.shape != (n, 7) or visible.shape != (n,) or visible.dtype != np.bool_:
            raise ValueError(
                f"Object {uid!r} requires {n} xyz+xyzw rows and a boolean visibility per frame"
            )
        lengths = np.linalg.norm(poses[:, 3:], axis=1)
        valid = np.isfinite(poses).all(axis=1) & (abs(lengths - 1.0) <= 1e-4)
        invalid = np.flatnonzero(visible & ~valid)
        if invalid.size:
            raise ValueError(
                f"Source frame {invalid[0]}, object {uid!r}: "
                "expected a finite pose and unit xyzw quaternion"
            )
        poses = poses.copy()
        poses[visible, 3:] /= lengths[visible, None]
        result[uid] = (obj, poses, visible, joint_tensor.new_tensor(poses))
    return result


def _samples(times, fps):
    if fps is None:
        for i, t in enumerate(times):
            yield float(t), i, i, 0.0
        return
    # Emit the original endpoint exactly once, even off the requested rate grid.
    span = float(times[-1] - times[0])
    for k in range(math.ceil(span * fps)):
        t = times[0] + k / fps
        if t >= times[-1]:
            break
        lo = int(np.searchsorted(times, t, side="right") - 1)
        hi = lo + 1
        fraction = (t - times[lo]) / (times[hi] - times[lo])
        yield float(t), lo, hi if fraction else lo, float(fraction)
    yield float(times[-1]), len(times) - 1, len(times) - 1, 0.0


def _object_pose(a, b, f):
    # Translation is linear. Antipodal quaternions encode the same orientation.
    qa, qb = a[3:], b[3:]
    dot = float(qa @ qb)
    if dot < 0:
        dot, qb = -dot, -qb
    if dot > 0.9995:
        q = qa + f * (qb - qa)
        q /= np.linalg.norm(q)
    else:
        angle = math.acos(dot)
        q = (math.sin((1 - f) * angle) * qa + math.sin(f * angle) * qb) / math.sin(angle)
    return np.concatenate((a[:3] + f * (b[:3] - a[:3]), q))


def replay_episode(
    world, *, timestamps_s, joint_names, qpos, objects=None, fps=None, on_frame=None, viewer=False
):
    """Display measured URDF joint coordinates and object tracks on the same clock.

    Input covers one episode and all of its arm and lift joints. Source frames use
    radians or metres and strictly increasing seconds. Optional resampling uses
    interpolation only between visible object poses. The callback receives the
    output index and source time after all state writes for that frame.
    """
    times = np.asarray(timestamps_s, dtype=np.float64)
    if (
        times.ndim != 1
        or not times.size
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(
            "Replay timestamps must be a nonempty, finite and strictly increasing sequence"
        )
    duration = float(times[-1] - times[0])
    if not math.isfinite(duration):
        raise ValueError("Replay duration must be finite")
    if fps is not None and (
        not math.isfinite(fps) or fps <= 0 or not math.isfinite(duration * fps)
    ):
        raise ValueError("Replay fps must be finite and positive")
    ids, joints, adjusted, excursions = _joint_trajectory(
        world, tuple(joint_names), qpos, len(times)
    )
    tracks = _object_tracks(world, objects or {}, len(times), joints)
    previous_visibility = {}
    last_pose = {}
    start = time.monotonic()
    for i, (t, lo, hi, f) in enumerate(_samples(times, fps)):
        if viewer:
            world.sim.sleep(max(0.0, (t - times[0]) - (time.monotonic() - start)))
            if not task_viewer_open(world.sim):
                raise RuntimeError("Viewer closed before episode replay finished")
        positions = joints[lo] if lo == hi else torch.lerp(joints[lo], joints[hi], f)
        world.robot.set_qpos(positions[None, :], joint_ids=ids, target=False)
        for uid, (obj, poses, visible, tensor) in tracks.items():
            show = bool(visible[lo] and visible[hi])
            if show:
                pose = poses[lo] if lo == hi else _object_pose(poses[lo], poses[hi], f)
                if not np.array_equal(last_pose.get(uid), pose):
                    device_pose = tensor[lo] if lo == hi else tensor.new_tensor(pose)
                    obj.set_local_pose(device_pose[None, :])
                    last_pose[uid] = pose
            if previous_visibility.get(uid) != show:
                obj.set_visible(show)
                previous_visibility[uid] = show
        # Direct playback publishes transforms without running a collision or PD step.
        with world.sim.render_frame():
            if on_frame is not None:
                on_frame(i, t)
    return dict(
        mode="kinematic_replay",
        frames=i + 1,
        source_frames=len(times),
        duration_s=duration,
        equivalent_samples_by_joint=adjusted,
        observed_wrist_excursions=excursions,
    )

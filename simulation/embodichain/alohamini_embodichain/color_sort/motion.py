"""One contact-based carry primitive for direct sorting and both legs of a relay."""

import numpy as np
from scipy.spatial.transform import Rotation

from alohamini.simulation.frames import rotation_rpy

from ..manipulation import UnreachablePose, closing_angle, gap_at_pad, grip_offset, grip_rotation
from ..scene import TABLE_Z
from .layout import GRASPS, INNER_HALF_XY, RIM
from .score import pose


def _yaw(transform, spec):
    yaw = np.arctan2(transform[1, 0], transform[0, 0])
    if spec.symmetry_deg is None:
        yaw = 0.0
    else:
        period = np.deg2rad(spec.symmetry_deg)
        yaw -= np.round(yaw / period) * period
    return yaw


def _pickup_rotation(transform, spec):
    yaw = _yaw(transform, spec)
    if abs(yaw) >= np.pi / 4:
        # For transverse bars, pitch the wrist forward in the base frame.
        # Pitching along the bar instead would put the elbow across midline.
        return rotation_rpy([0, -np.deg2rad(18), 0]) @ grip_rotation(yaw - np.pi / 2, 0)
    if spec.pickup_tilt_deg is not None:
        return grip_rotation(yaw - np.pi / 2, np.deg2rad(spec.pickup_tilt_deg))
    return grip_rotation(yaw - np.pi / 2)


def _coordinated(motion, poses, seconds, *, retire=(), grips=None):
    """Plan all arms, jaws and concurrent returns before sending a command."""
    indices = motion._home_joints(retire, preserve_grip=False)[1] if retire else []
    targets = motion.start[indices].tolist()
    for side, (xyz, rot) in poses.items():
        arm, q = motion._solve(side, xyz, rot)
        indices.extend(arm)
        targets.extend(q)
    for side, angle in (grips or {}).items():
        indices.append(motion.world.names.index(side + "_gripper"))
        targets.append(angle)
    motion._ramp(indices, np.asarray(targets), seconds)


def _place_pose(motion, arm, block, target, actual, spec, carry, height, *, to_table):
    """Level a tilted print as far as the reachable wrist orientations permit."""
    yaw = _yaw(actual, spec)
    turn = rotation_rpy([0, 0, -yaw])
    flat = rotation_rpy([0, 0, np.arctan2(actual[1, 0], actual[0, 0])])
    tilt = Rotation.from_matrix(flat @ actual[:3, :3].T).as_rotvec()
    relative_pad = np.array([*target, TABLE_Z + carry]) - actual[:3, 3]
    # Keep the long axis square to the slot. Validate both approach and
    # release before committing to the largest feasible tilt correction.
    for amount in (1.0, 0.75, 0.5, 0.25, 0.0):
        correction = turn @ Rotation.from_rotvec(amount * tilt).as_matrix()
        rot = correction @ grip_rotation(-np.pi / 2)
        projected = block.hull @ (correction @ actual[:3, :3]).T
        # After one end touches down the part rocks about that point. Align
        # its expected resting centre, keeping the tilted hull inside the rim.
        pivot = projected[:, 2].argmin()
        shift = projected[pivot, 0] - (turn @ flat @ block.hull[pivot])[0]
        x = target[0] - shift
        y = target[1]
        if not to_table:
            basket_xy = pose(motion.world, block.side + "_basket")[:2, 3]
            half_x, half_y = INNER_HALF_XY - 0.002
            lo_x = basket_xy[0] - half_x - projected[:, 0].min()
            hi_x = basket_xy[0] + half_x - projected[:, 0].max()
            if lo_x <= hi_x:
                x = np.clip(x, lo_x, hi_x)
            lo_y = basket_xy[1] - half_y - projected[:, 1].min()
            hi_y = basket_xy[1] + half_y - projected[:, 1].max()
            if lo_y <= hi_y:
                y = np.clip(y, lo_y, hi_y)
        rotated_pad = correction @ relative_pad
        xy = (float(x + rotated_pad[0]), float(y + rotated_pad[1]))
        try:
            for z in (carry, height):
                tcp = np.array([*xy, TABLE_Z + z]) - rot @ grip_offset(spec.width_m)
                motion.move_arms({arm: (tcp, rot)}, 0.45, dry_run=True)
        except UnreachablePose:
            if amount == 0:
                raise
        else:
            return xy, rot


def transfer(motion, blocks, targets, *, retire=(), to_table=False):
    specs = {arm: GRASPS[b.part] for arm, b in blocks.items()}
    starts = {arm: pose(motion.world, b.uid) for arm, b in blocks.items()}
    pickups = {arm: p[:2, 3] for arm, p in starts.items()}
    rotations = {arm: _pickup_rotation(p, specs[arm]) for arm, p in starts.items()}

    def at(points, height):
        return {
            arm: (
                np.array([*xy, TABLE_Z + height])
                - rotations[arm] @ grip_offset(specs[arm].width_m),
                rotations[arm],
            )
            for arm, xy in points.items()
        }

    def move(points, height, seconds):
        motion.move_arms(at(points, height), seconds)

    def angles(overtravel):
        return {arm: closing_angle(s.width_m, overtravel_m=overtravel) for arm, s in specs.items()}

    carry = 0.158
    opened = dict.fromkeys(blocks, -0.75)
    # Only one jaw moves. Centre the *open* gap for descent, then track its
    # midpoint while closing to keep the fixed pad from sweeping the part.
    approach = {
        arm: xy - rotations[arm][:2, 1] * (gap_at_pad(opened[arm]) - specs[arm].width_m) / 2
        for arm, xy in pickups.items()
    }
    motion.set_grippers(opened, 0.30)
    _coordinated(motion, at(approach, carry), 1.6 if retire else 1.0, retire=retire)
    if retire and not motion.home_status([motion.world.joints()], retire)["reached"]:
        return False
    staged = any(s.staged for s in specs.values())
    if staged:
        move(approach, 0.080, 0.55)
    opened_grasp = {arm: at({arm: xy}, specs[arm].height_m)[arm] for arm, xy in approach.items()}
    motion.move_arms(opened_grasp, 0.45 if staged else 0.85)
    grasp = {arm: at({arm: xy}, specs[arm].height_m)[arm] for arm, xy in pickups.items()}
    contact = angles(0.0008)
    _coordinated(motion, grasp, 0.50, grips=contact)
    # Command closure as on the follower. Contact and the motor's effort
    # limit determine the measured opening while carrying the print.
    closed = {arm: motion.world.command_limits[f"{arm}_gripper"][1] for arm in blocks}
    motion.set_grippers(closed, 0.15)
    move(pickups, carry, 0.90)
    motion.hold(0.15)
    for arm in blocks:
        rotations[arm] = grip_rotation(-np.pi / 2)
    move(targets, carry, 1.15)
    motion.hold(0.15)
    height = next(iter(specs.values())).height_m + 0.002 if to_table else RIM + 0.026
    release = {}
    for arm, b in blocks.items():
        actual = pose(motion.world, b.uid)
        if actual[2, 3] < TABLE_Z + RIM or np.linalg.norm(targets[arm] - actual[:2, 3]) > 0.035:
            return False
        release[arm], rotations[arm] = _place_pose(
            motion, arm, b, targets[arm], actual, specs[arm], carry, height, to_table=to_table
        )
    move(release, carry, 0.45)
    move(release, height, 0.75)
    # Unload the position error before separating the pads. A fast opening
    # from full effort can launch the print sideways as it drops.
    motion.set_grippers(contact, 0.12)
    motion.set_grippers(angles(-0.012), 0.80)
    motion.set_grippers(opened, 0.4)
    motion.hold(0.25)
    move(release, carry, 0.65)
    return True

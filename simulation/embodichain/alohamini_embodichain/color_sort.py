"""Bimanual sorting of printed blocks into two open baskets in the native physics world."""

from collections import deque
from dataclasses import dataclass
from math import ceil
from typing import ClassVar

import numpy as np
from embodichain.lab.sim.cfg import (
    MassPropertiesCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg

from . import black_studio
from .appearance import pla_material
from .manipulation import Manipulation, closing_angle, grip_offset, grip_rotation
from .print_assets import load_kit
from .runtime import FPS, tabletop_initial_positions
from .scene import TABLE_Z

_COLORS = {"green": (0.16, 0.64, 0.09), "blue": (0.04, 0.20, 0.78)}
_SIDES = {"green": "left", "blue": "right"}
_BASKETS = {"left": (0.320, 0.168), "right": (0.320, -0.168)}
# Conservative rectangle inside the rounded printing; the outer bounds are 230 x 150 mm.
_INNER_HALF_XY = np.array((0.105, 0.063))
_OUTER_HALF_XY = np.array((0.115, 0.075))
_FLOOR = 0.003806
_RIM = 0.085
SETTLING_FRAMES = ceil(0.35 * FPS)
_MIN_RAISED_FRAMES = ceil(0.15 * FPS)


@dataclass(frozen=True)
class Block:
    uid: str
    color: str
    part: str
    preloaded: bool
    start_xy: tuple[float, float]
    drop_xy: tuple[float, float]
    hull: np.ndarray
    mass: float

    @property
    def side(self):
        return _SIDES[self.color]


@dataclass(frozen=True)
class ColorSort:
    studio: ClassVar = black_studio
    entities: tuple
    blocks: tuple[Block, ...]
    seed: int
    ordinal: int
    hashes: dict

    def description(self):
        return {
            "recipe": "alohamini_printed_color_sort_v4",
            "environment": self.studio.description(),
            "initial_joint_positions": tabletop_initial_positions(),
            "seed": self.seed,
            "ordinal": self.ordinal,
            "table_z_m": TABLE_Z,
            "print_sha256": self.hashes,
            "basket_xy_m": _BASKETS,
            "blocks": {
                b.uid: {
                    "source_part": b.part,
                    "color": b.color,
                    "preloaded": b.preloaded,
                    "start_xy_m": b.start_xy,
                    "basket": b.side,
                    "drop_xy_m": b.drop_xy,
                    "sim_mass_kg": b.mass,
                }
                for b in self.blocks
            },
        }


def _printed_body(kit, uid, part, xy, color, *, mass=None, z=TABLE_Z):
    mesh = MeshCfg(
        fpath=str(kit.path(part)),
        collision=MeshCollisionCfg(
            approximation="triangle_mesh" if mass is None else "convex_hull"
        ),
        visual_material=pla_material(
            f"sort_{uid}",
            color,
            is_rt=ColorSort.studio.is_offline_rt(),
            roughness=0.37 if mass is None else 0.29,
            clearcoat=0.10 if mass is None else 0.16,
            transmission=0.03,
            transmission_color=color,
        ),
    )
    return RigidObjectCfg(
        uid=uid,
        body_type="static" if mass is None else "dynamic",
        init_pos=[*xy, z],
        shape=mesh,
        attrs=RigidBodyPhysicsCfg(
            mass_props=None if mass is None else MassPropertiesCfg(mass=mass),
            material_props=RigidBodyMaterialCfg(
                static_friction=0.8, dynamic_friction=0.7, restitution=0.0
            ),
        ),
    )


def make_scene(asset_dir, seed, ordinal):
    kit = load_kit(asset_dir, "color-sort")
    rng = np.random.default_rng(np.random.SeedSequence([seed, ordinal]))
    entities = ColorSort.studio.furniture()
    blocks = []
    for color, side in _SIDES.items():
        basket = _BASKETS[side]
        uid = side + "_basket"
        entities.append(_printed_body(kit, uid, "basket", basket, (0.89, 0.90, 0.88)))
        # Leave room for the cylinder's leading edge to swing forward as it lifts.
        start = (
            float(rng.uniform(0.145, 0.162)),
            float(np.sign(basket[1]) * rng.uniform(0.085, 0.15)),
        )
        preset = (basket[0] + 0.050, basket[1])
        drop = (basket[0] - 0.045, basket[1] - 0.008)
        for suffix, part, xy, target, mass, preloaded in (
            ("example", "long_block", preset, preset, 0.080, True),
            ("block", "short_block", start, drop, 0.035, False),
        ):
            uid = color + "_" + suffix
            hull = np.asarray(kit.mesh(part).convex_hull.vertices)
            blocks.append(Block(uid, color, part, preloaded, xy, target, hull, mass))
            z = TABLE_Z + (_FLOOR + 0.001 if preloaded else 0.0)
            entities.append(_printed_body(kit, uid, part, xy, _COLORS[color], mass=mass, z=z))
    return ColorSort(tuple(entities), tuple(blocks), seed, ordinal, kit.source_hashes)


def _pose(world, uid):
    return world.objects[uid].get_local_pose(to_matrix=True)[0].detach().cpu().numpy().copy()


def _points(pose, hull):
    return hull @ pose[:3, :3].T + pose[:3, 3]


def _basket_result(poses, basket_pose, hull):
    """Check the whole printed hull in the assigned basket over the settling window."""
    local = np.linalg.inv(basket_pose) @ np.asarray(poses)
    points = hull @ local[:, :3, :3].transpose(0, 2, 1) + local[:, None, :3, 3]
    bottom = points[:, :, 2].min(axis=1)
    movement = np.linalg.norm(points - points[:1], axis=2).max()
    margin = np.min(_INNER_HALF_XY - np.abs(points[:, :, :2]))
    return {
        "inside": bool(
            margin >= 0 and bottom.min() >= _FLOOR - 0.002 and points[:, :, 2].max() < _RIM
        ),
        "on_basket_floor": bool((np.abs(bottom - _FLOOR) <= 0.002).all()),
        "settled": bool(movement <= 0.002),
        "inner_margin_m": float(margin),
        "settling_displacement_m": float(movement),
        "end_xyz_m": poses[-1][:3, 3].tolist(),
    }


class SortScore:
    """Observe contact-based sorting, including clearance and the final settling window."""

    def __init__(self, world, scene):
        self.world = world
        self.scene = scene
        self.samples = {b.uid: deque(maxlen=SETTLING_FRAMES) for b in scene.blocks}
        self.active = {b.side: b for b in scene.blocks if not b.preloaded}
        self.examples = {b.side: b for b in scene.blocks if b.preloaded}
        self.preset_start = {
            b.side: _points(_pose(world, b.uid), b.hull) for b in self.examples.values()
        }
        self.preset_motion = dict.fromkeys(self.examples, 0.0)
        self.rim_gap = dict.fromkeys(self.active, np.inf)
        self.lowest = dict.fromkeys(self.active, np.inf)
        self.simultaneously_raised = 0
        self.carried = dict.fromkeys(self.active, False)
        self.lifts = dict.fromkeys(self.active, 0.0)

    def observe(self):
        for uid, samples in self.samples.items():
            samples.append(_pose(self.world, uid))
        raised = []
        for side, block in self.active.items():
            example = self.examples[side]
            preset = _points(self.samples[example.uid][-1], example.hull)
            drift = np.linalg.norm(preset - self.preset_start[side], axis=1).max()
            self.preset_motion[side] = max(self.preset_motion[side], float(drift))
            pose = self.samples[block.uid][-1]
            pts = _points(pose, block.hull)
            bottom = pts[:, 2].min() - TABLE_Z
            raised.append(bottom > _RIM)
            self.lowest[side] = min(self.lowest[side], bottom)
            self.lifts[side] = max(self.lifts[side], float(pose[2, 3] - TABLE_Z))
            if bottom > _RIM:
                self.carried[side] |= carried_toward_basket(block, block.start_xy, pose)
            xy = pts[:, :2] - _BASKETS[side]
            lo, hi = xy.min(axis=0), xy.max(axis=0)
            overlap = (lo < _OUTER_HALF_XY).all() and (hi > -_OUTER_HALF_XY).all()
            if overlap and not (np.abs(xy) < _INNER_HALF_XY).all():
                self.rim_gap[side] = min(self.rim_gap[side], bottom - _RIM)
        self.simultaneously_raised += int(all(raised))

    def report(self, returned, *, lifts=None, carried=None):
        if any(len(window) < SETTLING_FRAMES for window in self.samples.values()):
            return {"success": False}
        lifts = self.lifts if lifts is None else lifts
        carried = self.carried if carried is None else carried
        checks = {}
        for b in self.scene.blocks:
            side = b.side
            result = _basket_result(
                list(self.samples[b.uid]), _pose(self.world, side + "_basket"), b.hull
            )
            checks[b.uid] = dict(result, arm=side, preloaded=b.preloaded)
            if b.preloaded:
                checks[b.uid]["max_displacement_m"] = self.preset_motion[side]
            else:
                example = self.examples[side]
                new_pts = _points(self.samples[b.uid][-1], b.hull)
                old_pts = _points(self.samples[example.uid][-1], example.hull)
                # The example occupies the far end of the same basket.
                gap = old_pts[:, 0].min() - new_pts[:, 0].max()
                checks[b.uid].update(
                    carried=carried[side],
                    lifted_m=float(lifts[side]),
                    table_clearance_min_m=float(self.lowest[side]),
                    rim_crossing_clearance_m=None
                    if np.isinf(self.rim_gap[side])
                    else float(self.rim_gap[side]),
                    separated_from_example_m=float(gap),
                )
        success = (
            returned["reached"]
            and self.simultaneously_raised >= _MIN_RAISED_FRAMES
            and all(
                r["inside"]
                and r["on_basket_floor"]
                and r["settled"]
                and r["inner_margin_m"] >= 0.003
                for r in checks.values()
            )
            and all(
                carried[side]
                and lifts[side] >= _RIM
                and self.lowest[side] >= -0.003
                and 0.006 <= self.rim_gap[side] < np.inf
                and self.preset_motion[side] <= 0.003
                and checks[b.uid]["separated_from_example_m"] >= 0.003
                for side, b in self.active.items()
            )
        )
        return {
            **self.scene.description(),
            "task": "color-sort",
            "success": bool(success),
            "return_to_start": returned,
            "simultaneous_clear_frames": self.simultaneously_raised,
            "placements": checks,
        }


def carried_toward_basket(block, start_xy, pose):
    planned = np.asarray(block.drop_xy) - start_xy
    travelled = pose[:2, 3] - start_xy
    return bool(np.dot(travelled, planned) > 0.6 * np.dot(planned, planned))


def rollout(world, scene, *, capture=None, viewer=False):
    score = SortScore(world, scene)
    active = score.active
    controller = Manipulation(world, capture=capture, viewer=viewer, after_step=score.observe)
    phases = {}
    controller.hold(0.55)
    starts = {side: _pose(world, b.uid) for side, b in active.items()}
    rotations = {}
    offsets = {}
    angles = {}
    grasp = {}
    for side, b in active.items():
        size = np.ptp(b.hull, axis=0)
        # The two cylinders can share a transverse grip direction. This orientation
        # keeps both wrists away from their roll stops.
        rotations[side] = grip_rotation(-np.pi / 2, np.deg2rad(28.0))
        # Grip just above the centre of mass; the pads then clear the table
        # during closure while the upright cylinder hangs below them in transit.
        offsets[side] = rotations[side] @ grip_offset(size[1])
        angles[side] = closing_angle(size[1], overtravel_m=0.0008)
        grasp[side] = starts[side][:3, 3] + starts[side][:3, 2] * (size[2] / 2 + 0.010)

    def move(centres, seconds):
        controller.move_arms(
            {side: (xyz - offsets[side], rotations[side]) for side, xyz in centres.items()}, seconds
        )

    def at_height(centres, z):
        return {side: np.array([*xyz[:2], z]) for side, xyz in centres.items()}

    open_angles = dict.fromkeys(active, -0.75)
    carry_z = TABLE_Z + 0.151
    above_start = at_height(grasp, carry_z)
    above_basket = at_height({side: b.drop_xy for side, b in active.items()}, carry_z)
    controller.set_grippers(open_angles, 0.25)
    move(above_start, 1.05)
    move(grasp, 0.90)
    phases["close"] = controller.frames
    controller.set_grippers(angles, 0.55)
    controller.hold(0.15)
    move(above_start, 0.95)
    controller.hold(0.15)
    phases["carry"] = controller.frames
    lifts = {side: _pose(world, b.uid)[2, 3] - starts[side][2, 3] for side, b in active.items()}

    move(above_basket, 1.2)
    controller.hold(0.20)
    actual = {side: _pose(world, b.uid) for side, b in active.items()}
    carried = {}
    for side, b in active.items():
        carried[side] = bool(
            _points(actual[side], b.hull)[:, 2].min() > TABLE_Z + _RIM
            and carried_toward_basket(b, starts[side][:2, 3], actual[side])
        )
    if all(carried.values()):
        # Remove modest offsets due to jaw compliance before descending over the opening.
        for side, b in active.items():
            above_basket[side][:2] += np.clip(b.drop_xy - actual[side][:2, 3], -0.018, 0.018)
        move(above_basket, 0.40)
        release = {}
        for side, b in active.items():
            bottom = _points(_pose(world, b.uid), b.hull)[:, 2].min()
            release[side] = above_basket[side].copy()
            # Lower into the opening before opening both hands. The robot-side
            # wall still clears the wrist; the shorter fall limits sideways roll.
            release[side][2] -= max(0.0, bottom - (TABLE_Z + _RIM - 0.015))
        move(release, 0.52)
        controller.hold(0.15)
    phases["open"] = controller.frames
    controller.set_grippers(open_angles, 0.45)
    controller.hold(0.30)
    move(above_basket, 0.55)
    move(above_start, 0.95)
    phases["return_to_start"] = controller.frames
    returned = controller.return_to_start()
    phases["settle"] = controller.frames
    controller.hold(0.40)
    controller.hold(SETTLING_FRAMES / FPS)
    return {
        **score.report(returned, lifts=lifts, carried=carried),
        "frames": controller.frames,
        "phase_frames": phases,
    }

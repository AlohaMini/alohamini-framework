"""Printed sorting scenes. World +X points ahead, +Y to the robot's left."""

from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np
from embodichain.lab.sim.cfg import (
    CollisionPropertiesCfg,
    MassPropertiesCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg

from .. import SORT_REGIMES as REGIMES
from .. import black_studio
from ..appearance import pla_material
from ..print_assets import load_kit
from ..runtime import BASE_XYZ, host_initial_positions
from ..scene import TABLE_Z

COLORS = {"green": (0.16, 0.64, 0.09), "blue": (0.04, 0.20, 0.78)}
SIDES = ("left", "right")
FLOOR = 0.003806
RIM = 0.085
# Conservative interior inscribed in the rounded 230 x 150 mm basket print.
INNER_HALF_XY = np.array((0.105, 0.063))
OUTER_HALF_XY = np.array((0.115, 0.075))


@dataclass(frozen=True)
class GraspSpec:
    width_m: float
    height_m: float
    symmetry_deg: int | None  # None denotes a circular section.
    mass_kg: float
    staged: bool = False
    pickup_tilt_deg: float | None = None


# Dimensions refer to the upright OBJ frame, origin at bottom centre. Masses
# are simulation estimates, not print weights. Low parts only preload baskets.
GRASPS = {
    "long_block": GraspSpec(0.045, 0.031, 180, 0.045),
    # The cylinder uses the same 62° pitch as the camera-guided demonstration.
    "short_block": GraspSpec(0.045, 0.0325, None, 0.035, pickup_tilt_deg=28),
    "cube": GraspSpec(0.045, 0.031, 90, 0.035),
    "wedge": GraspSpec(0.045, 0.031, 180, 0.042, True),
    "small_wedge": GraspSpec(0.030, 0.026, 180, 0.022, True),
}
PREFILL_MASS = {"tile": 0.018, "disc": 0.016}


@dataclass(frozen=True)
class SortOptions:
    regime: str = "mix"
    prefill: str = "mixed"
    basket_order: str = "fixed"
    vary_handover: bool = False
    variation: int = 0
    handover_blocks: int = 3

    def __post_init__(self):
        if self.regime not in (*REGIMES, "mix"):
            raise ValueError(f"Unknown color-sort regime: {self.regime}")
        if self.prefill not in ("single", "mixed"):
            raise ValueError("prefill must be single or mixed")
        if self.basket_order not in ("fixed", "swapped", "random"):
            raise ValueError("basket_order must be fixed, swapped or random")
        if type(self.vary_handover) is not bool:
            raise ValueError("vary_handover must be a boolean")
        if type(self.variation) is not int or self.variation < 0:
            raise ValueError("variation must be a non-negative integer")
        if type(self.handover_blocks) is not int or self.handover_blocks not in (2, 3):
            raise ValueError("handover_blocks must be 2 or 3")


@dataclass(frozen=True)
class Block:
    uid: str
    color: str
    part: str
    source: str
    side: str
    start_xy: tuple[float, float]
    drop_xy: tuple[float, float]
    yaw: float
    preloaded: bool
    mass: float
    hull: np.ndarray

    @property
    def cross(self):
        return self.source != self.side

    @property
    def radius(self):
        return float(np.linalg.norm(self.hull[:, :2], axis=1).max())


@dataclass(frozen=True)
class ColorSort:
    studio: ClassVar = black_studio
    host_commands: ClassVar = True
    task: ClassVar[str] = "color-sort"
    entities: tuple
    blocks: tuple[Block, ...]
    seed: int
    ordinal: int
    hashes: dict
    options: SortOptions
    regime: str
    baskets: dict
    colors: dict
    handover: tuple[float, float]

    @property
    def initial(self):
        # Ready pose from the two wrist-flex commands at the start of the relay.
        # The encoder calibration pose points the wrist cameras below the desk.
        pose = host_initial_positions()
        for side in SIDES:
            pose[f"{side}_wrist_flex"] = float(np.deg2rad(72.7))
        return pose

    @property
    def loose(self):
        return tuple(b for b in self.blocks if not b.preloaded)

    def description(self):
        directions = [b.source[0] + "2" + b.side[0] for b in self.loose if b.cross]
        return {
            "recipe": "alohamini_printed_color_sort_v5",
            "environment": self.studio.description(),
            "initial_joint_positions": self.initial,
            "base_xyz_m": BASE_XYZ,
            "gripper_effort_limit": "urdf",
            "seed": self.seed,
            "ordinal": self.ordinal,
            "options": asdict(self.options),
            "regime": self.regime,
            "handover_dir": "+".join(sorted(directions)) or "none",
            "block_count": len(self.loose),
            "shapes": [b.part for b in self.loose],
            "table_z_m": TABLE_Z,
            "print_sha256": self.hashes,
            "basket_xy_m": self.baskets,
            "basket_colors": self.colors,
            "handover_xy_m": self.handover,
            "blocks": {
                b.uid: dict(
                    source_part=b.part,
                    color=b.color,
                    preloaded=b.preloaded,
                    start_xy_m=b.start_xy,
                    start_yaw_deg=b.yaw,
                    source_arm=b.source,
                    basket=b.side,
                    drop_xy_m=b.drop_xy,
                    sim_mass_kg=b.mass,
                    footprint_radius_m=b.radius,
                )
                for b in self.blocks
            },
        }


def _body(kit, uid, part, xy, color, *, mass=None, z=TABLE_Z, yaw=0.0):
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
        init_rot=[0.0, 0.0, yaw],
        shape=mesh,
        attrs=RigidBodyPhysicsCfg(
            mass_props=None if mass is None else MassPropertiesCfg(mass=mass),
            collision_props=CollisionPropertiesCfg(contact_offset=0.0005, rest_offset=0.0),
            material_props=RigidBodyMaterialCfg(
                static_friction=0.8, dynamic_friction=0.7, restitution=0.0
            ),
        ),
    )


def _placements(regime, rng, *, diagonal, handover_blocks):
    """Source, basket, part, base_link x, |y| in metres and yaw in degrees."""
    left, right = SIDES
    if regime == "same_side_pair":
        for side in SIDES:
            yield side, side, "short_block", rng.uniform(0.335, 0.352), rng.uniform(0.085, 0.15), 0
        return
    if regime in ("handover_r2l", "handover_l2r"):
        src, dst = (right, left) if regime == "handover_r2l" else (left, right)
        # Mirror asymmetric yaw angles across the robot's sagittal plane.
        sign = -1 if src == left else 1
        # The two-block layout starts with both colors on the sender's side.
        if handover_blocks == 3:
            yield dst, dst, "long_block", 0.345, 0.148, 5 * sign
        if diagonal:
            yield src, src, "long_block", 0.3581, 0.0592, -72.49 * sign
        else:
            yield src, src, "long_block", 0.348, 0.082, -4 * sign
        yield src, dst, "wedge", 0.345, 0.205, 3 * sign
        return
    src, dst = (right, left) if rng.integers(2) else (left, right)
    if regime == "single_cross":
        yield src, dst, str(rng.choice(["wedge", "small_wedge"])), 0.346, 0.172, 0
    elif regime == "crossed_swap":
        yield src, dst, "cube", 0.344, 0.138, 0
        yield dst, src, "long_block", 0.348, 0.145, 0
    else:
        sides = SIDES if regime == "multi_round" else (src,)
        count = int(rng.integers(2 * len(sides) - 1, 2 * len(sides) + 1))
        for i in range(count):
            side = sides[i % len(sides)]
            parts = ("cube", "short_block") if i < len(sides) else ("long_block", "wedge")
            yield side, side, str(rng.choice(parts)), 0.344, (0.091 if i < len(sides) else 0.211), 0


def _examples(prefill, rng):
    if prefill == "single":
        return [("long_block", 0.064, 0.0, 90)]
    # Pack the 45 mm samples from the rear wall, leaving two contact
    # offsets per body and an 11 mm landing strip for a bar rocking flat.
    width, gap = 0.045, 0.002
    rear = float(INNER_HALF_XY[0]) - width / 2 - gap
    slots = [(x, y) for x in (rear - width - gap, rear) for y in (-0.028, 0.028)]
    rng.shuffle(slots)
    parts = rng.permutation(["cube", "short_block", "tile", "disc"])
    count = rng.integers(2, 5)
    return [(str(p), x, y, 0) for p, (x, y) in zip(parts[:count], slots[:count], strict=True)]


def make_scene(asset_dir, seed, ordinal, options=None):
    options = options or SortOptions()
    regime = options.regime
    if regime == "mix":
        cycle, position = divmod(ordinal, len(REGIMES))
        order = np.random.default_rng([seed, cycle, 1]).permutation(REGIMES)
        regime = str(order[position])
    # A failed grasp can resample positions, but must not replace a difficult
    # shape, direction or object count with an easier training example.
    layout_rng = np.random.default_rng([seed, ordinal])
    rng = (
        np.random.default_rng([seed, ordinal, 5, options.variation])
        if options.variation
        else layout_rng
    )
    props = np.random.default_rng([seed, ordinal, 2])
    swap = options.basket_order == "swapped" or (
        options.basket_order == "random" and np.random.default_rng([seed, ordinal, 3]).integers(2)
    )
    colors = dict(zip(SIDES, reversed(COLORS) if swap else COLORS, strict=True))
    pair = regime == "same_side_pair" and options.prefill == "single"

    # The docked base is aligned with the world. Convert once at placement.
    def world_xy(x, y):
        return float(BASE_XYZ[0] + x), float(BASE_XYZ[1] + y)

    baskets = {
        side: world_xy(0.510 if pair else 0.535, y)
        for side, y in zip(SIDES, (0.168, -0.168), strict=True)
    }
    handover = np.array(world_xy(0.352, 0.0))
    if regime in ("handover_r2l", "handover_l2r"):
        handover[1] += 0.015 if regime.endswith("r2l") else -0.015
    if options.vary_handover:
        handover += np.random.default_rng([seed, ordinal, 4, options.variation]).uniform(
            -0.02, 0.02, 2
        )
    diagonal = bool(np.random.default_rng([seed, ordinal, 6]).random() >= 0.5)
    moves = list(
        _placements(
            regime,
            rng if regime == "same_side_pair" else layout_rng,
            diagonal=diagonal,
            handover_blocks=options.handover_blocks,
        )
    )
    examples = {side: _examples(options.prefill, props) for side in SIDES}
    parts = {p for _, _, p, *_ in moves} | {p for row in examples.values() for p, *_ in row}
    kit = load_kit(asset_dir, "color-sort", required=parts)
    hulls = {p: np.asarray(kit.mesh(p).convex_hull.vertices) for p in sorted(parts)}
    entities = ColorSort.studio.furniture()
    blocks = []

    def add(uid, src, dst, part, xy, drop, yaw, preloaded=False):
        if any(other.uid == uid for other in blocks):
            raise ValueError(f"Duplicate block uid: {uid}")
        mass = PREFILL_MASS[part] if part in PREFILL_MASS else GRASPS[part].mass_kg
        color = colors[dst]
        block = Block(uid, color, part, src, dst, xy, drop, yaw, preloaded, mass, hulls[part])
        if not preloaded:
            if xy[0] + block.radius >= baskets[src][0] - OUTER_HALF_XY[0]:
                raise ValueError(f"{uid} starts too close to a basket")
            for other in blocks:
                if (
                    not other.preloaded
                    and np.linalg.norm(np.subtract(xy, other.start_xy))
                    <= block.radius + other.radius
                ):
                    raise ValueError(f"Overlapping loose blocks: {uid} and {other.uid}")
        blocks.append(block)
        z = TABLE_Z + (FLOOR + 0.001 if preloaded else 0.0)
        entities.append(_body(kit, uid, part, xy, COLORS[color], mass=mass, z=z, yaw=yaw))

    for side, (x, y) in baskets.items():
        entities.append(_body(kit, side + "_basket", "basket", (x, y), (0.89, 0.90, 0.88)))
        for i, (part, dx, dy, yaw) in enumerate(examples[side]):
            xy = (x + (0.050 if pair else dx), y + dy)
            uid = colors[side] + "_example" + (str(i + 1) if i else "")
            add(uid, side, side, part, xy, xy, 0 if pair else yaw, True)

    assigned = dict.fromkeys(SIDES, 0)
    for src, dst, part, x, y, yaw in moves:
        if regime != "same_side_pair":
            narrow = regime.startswith("handover_")
            x, y = np.array([x, y]) + rng.uniform(-1, 1, 2) * (
                [0.003, 0.003] if narrow else [0.008, 0.008]
            )
            if not narrow:
                yaw += rng.uniform(-15, 15)
        xy = world_xy(x, y if src == "left" else -y)
        bx, by = baskets[dst]
        double = sum(basket == dst for _, basket, *_ in moves) == 2
        offset = (0.027 if not assigned[dst] else -0.027) if double else 0.0
        drop = (bx - (0.045 if pair else 0.050), by + offset)
        suffix = {"long_block": "bar", "short_block": "block"}.get(part, part)
        base_uid = f"{colors[dst]}_{suffix}"
        existing = sum(
            not b.preloaded and (b.uid == base_uid or b.uid.startswith(f"{base_uid}_"))
            for b in blocks
        )
        uid = f"{base_uid}_{existing + 1}" if existing else base_uid
        add(uid, src, dst, part, xy, drop, float(yaw))
        assigned[dst] += 1
    return ColorSort(
        tuple(entities),
        tuple(blocks),
        seed,
        ordinal,
        kit.source_hashes,
        options,
        regime,
        baskets,
        colors,
        tuple(handover.tolist()),
    )

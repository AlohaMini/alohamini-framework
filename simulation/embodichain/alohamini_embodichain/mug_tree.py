"""Active lift-axis mug-tree task in BlackStudioBooth, aligned with real lift_axis_01."""

from collections import deque
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import ClassVar

import numpy as np
from embodichain.lab.sim.cfg import (
    CollisionPropertiesCfg,
    MassPropertiesCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    VisualElementCfg,
)
from embodichain.lab.sim.shapes import CompoundShapeCfg, MeshCfg, MeshCollisionCfg, ShapePartCfg

from alohamini.simulation.assets.provenance import file_sha256

from . import black_studio
from .appearance import pla_material
from .jaw_contacts import JawContacts
from .runtime import BASE_XYZ, FPS, SETTLING_FRAMES, host_initial_positions

# Low standing-desk height and 300 mm start lift leave full upward travel for hanging
# on the upper pegs, matching the physical AlohaMini2 Pro lift_axis_01 demonstrations.
MUG_TABLE_Z = 0.53
START_LIFT_M = 0.30
HANG_LIFT_M = 0.45

TREE_OFFSET_XY = np.array([0.495, 0.0])
TREE_XY = np.array(BASE_XYZ[:2]) + TREE_OFFSET_XY
TREE_YAW_DEG = -90.0
TREE_BASE_RADIUS = 0.075
TREE_COLOR = (0.91, 0.91, 0.90)

MUG_BODY_RADIUS = 0.041
MUG_WALL_RADIUS = 0.0385
MUG_WALL_THICKNESS = 0.0055
MUG_HEIGHT = 0.0955
MUG_HANDLE_LOCAL = np.array([0.056, 0.0, 0.046])
MUG_MASS_KG = 0.085
_MIN_TABLE_CLEARANCE_M = 0.025
_MIN_CARRY_FRAMES = ceil(0.15 * FPS)
_BUNDLED_ASSETS = Path(__file__).with_name("assets") / "mug_tree"

# Exact CAD peg shafts (pole root -> tip) in mug_tree.obj local metres (base bottom at Z=0).
# At TREE_YAW_DEG=-90°, peg 5 is the top-left (+Y) peg and peg 4 is the top-right (-Y) peg.
_LOCAL_PEG_SEGMENTS = (
    ((0.014, 0.0, 0.102), (0.0433, 0.0, 0.127)),
    ((-0.014, 0.0, 0.112), (-0.0433, 0.0, 0.137)),
    ((0.0, -0.014, 0.182), (0.0, -0.0433, 0.207)),
    ((0.0, 0.014, 0.192), (0.0, 0.0433, 0.217)),
    ((0.014, 0.0, 0.262), (0.0433, 0.0, 0.287)),
    ((-0.014, 0.0, 0.272), (-0.0433, 0.0, 0.297)),
)
TOP_LEFT_PEG_INDEX = 5

# Nominal mug spec relative to BASE_XYZ[:2] (matches real lift_axis_01 red left-side mug).
MUGS = (("red_mug", "red", (0.86, 0.17, 0.19), (0.435, 0.215), -15.0),)


def _rotation(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


@dataclass(frozen=True)
class Peg:
    index: int
    root_xyz: np.ndarray
    tip_xyz: np.ndarray


@dataclass(frozen=True)
class MugSpec:
    uid: str
    color_name: str
    color_rgb: tuple[float, float, float]
    initial_xy: tuple[float, float]
    start_yaw_deg: float
    hull: np.ndarray
    target_peg: int = TOP_LEFT_PEG_INDEX


@dataclass(frozen=True)
class MugTreeScene:
    studio: ClassVar = black_studio
    host_commands: ClassVar = True
    dynamic_lift: ClassVar = True
    table_z: ClassVar[float] = MUG_TABLE_Z
    seed: int
    ordinal: int
    entities: tuple
    mugs: tuple[MugSpec, ...]
    pegs: tuple[Peg, ...]
    source_hashes: dict

    @property
    def pegs_xyz(self) -> np.ndarray:
        return np.asarray([peg.tip_xyz for peg in self.pegs], dtype=float)

    @property
    def initial(self) -> dict[str, float]:
        pose = host_initial_positions()
        pose["vertical_move"] = START_LIFT_M
        return pose

    def description(self):
        return {
            "recipe": "alohamini_printed_mug_tree_v2",
            "base_xyz_m": list(BASE_XYZ),
            "tree_xy_m": TREE_XY.tolist(),
            "tree_yaw_deg": TREE_YAW_DEG,
            "environment": self.studio.description(),
            "initial_joint_positions": self.initial,
            "start_lift_m": START_LIFT_M,
            "seed": self.seed,
            "ordinal": self.ordinal,
            "table_z_m": self.table_z,
            "sources_sha256": self.source_hashes,
            "pegs_xyz_m": self.pegs_xyz.tolist(),
            "peg_segments_m": [
                {
                    "index": p.index,
                    "root_xyz_m": p.root_xyz.tolist(),
                    "tip_xyz_m": p.tip_xyz.tolist(),
                }
                for p in self.pegs
            ],
            "mugs": [
                {
                    "uid": m.uid,
                    "color": m.color_name,
                    "start_xy_m": list(m.initial_xy),
                    "start_yaw_deg": m.start_yaw_deg,
                    "target_peg": m.target_peg,
                    "sim_mass_kg": MUG_MASS_KG,
                }
                for m in self.mugs
            ],
        }


def _resolve_assets(asset_dir: Path | None):
    from .print_assets import PrintKit, asset_root, load_kit

    if asset_dir is not None:
        return load_kit(asset_dir, "mug-tree")
    custom = asset_root(None) / "mug-tree" / "kit.json"
    if custom.is_file():
        return load_kit(None, "mug-tree")
    parts = sorted((_BUNDLED_ASSETS / "mug_collision").glob("part_*.obj"))
    if not parts:
        raise FileNotFoundError(
            f"Incomplete bundled mug-tree assets: missing collision hulls in {_BUNDLED_ASSETS}"
        )
    hashes = {
        "mug_tree": file_sha256(_BUNDLED_ASSETS / "mug_tree.obj"),
        "mug": file_sha256(_BUNDLED_ASSETS / "mug.obj"),
    }
    return PrintKit(_BUNDLED_ASSETS, hashes)


def _mug_collision_shape(kit):
    parts = sorted((kit.directory / "mug_collision").glob("part_*.obj"))
    if not parts:
        raise FileNotFoundError(
            f"Incomplete mug-tree kit: missing mug_collision/part_*.obj in {kit.directory}"
        )
    return CompoundShapeCfg(
        parts=[
            ShapePartCfg(
                shape=MeshCfg(
                    fpath=str(part),
                    collision=MeshCollisionCfg(approximation="convex_hull"),
                )
            )
            for part in parts
        ]
    )


def _world_pegs(table_z: float = MUG_TABLE_Z) -> tuple[Peg, ...]:
    rot = _rotation(TREE_YAW_DEG)
    pegs = []
    for index, (root, tip) in enumerate(_LOCAL_PEG_SEGMENTS):
        rx, ry = rot @ np.array(root[:2]) + TREE_XY
        tx, ty = rot @ np.array(tip[:2]) + TREE_XY
        pegs.append(
            Peg(
                index=index,
                root_xyz=np.array([rx, ry, table_z + root[2]], dtype=float),
                tip_xyz=np.array([tx, ty, table_z + tip[2]], dtype=float),
            )
        )
    return tuple(pegs)


def _sample_mug_poses(seed: int, ordinal: int, specs=MUGS):
    base = np.asarray(BASE_XYZ[:2], dtype=float)
    if seed == 0 and ordinal == 0:
        return [(tuple((base + offset).tolist()), yaw) for _, _, _, offset, yaw in specs]
    rng = np.random.default_rng(np.random.SeedSequence([seed, ordinal]))
    poses = []
    for _, _, _, offset, nominal_yaw in specs:
        nominal = base + np.asarray(offset, dtype=float)
        for _ in range(128):
            cand = nominal + rng.uniform(-0.018, 0.018, size=2)
            clear_tree = (
                np.linalg.norm(cand - TREE_XY) >= TREE_BASE_RADIUS + MUG_BODY_RADIUS + 0.030
            )
            clear_other = all(
                np.linalg.norm(cand - prev_xy) >= 2 * MUG_BODY_RADIUS + 0.035
                for prev_xy, _ in poses
            )
            if clear_tree and clear_other:
                yaw = float(nominal_yaw + rng.uniform(-15.0, 15.0))
                poses.append((tuple(cand.tolist()), yaw))
                break
        else:
            poses.append((tuple(nominal.tolist()), nominal_yaw))
    return poses


def make_scene(asset_dir: Path | None, seed: int, ordinal: int) -> MugTreeScene:
    kit = _resolve_assets(asset_dir)
    is_rt = MugTreeScene.studio.is_offline_rt()
    contact = CollisionPropertiesCfg(contact_offset=0.0005, rest_offset=0.0)
    tree_mat = pla_material(
        "mug_tree_stand",
        TREE_COLOR,
        roughness=0.36,
        is_rt=is_rt,
        clearcoat=0.08,
        clearcoat_roughness=0.24,
        specular=0.46,
    )
    entities = [
        *MugTreeScene.studio.furniture(table_z=MUG_TABLE_Z),
        RigidObjectCfg(
            uid="mug_tree",
            body_type="static",
            init_pos=[*TREE_XY, MUG_TABLE_Z],
            init_rot=[0.0, 0.0, TREE_YAW_DEG],
            shape=MeshCfg(
                fpath=str(kit.path("mug_tree")),
                visual_material=tree_mat,
                collision=MeshCollisionCfg(approximation="triangle_mesh"),
            ),
            attrs=RigidBodyPhysicsCfg(
                collision_props=contact,
                material_props=RigidBodyMaterialCfg(
                    static_friction=0.8, dynamic_friction=0.6, restitution=0.0
                ),
            ),
        ),
    ]
    collision_shape = _mug_collision_shape(kit)
    hull = np.asarray(kit.mesh("mug").convex_hull.vertices, dtype=float)
    sampled = _sample_mug_poses(seed, ordinal)
    mugs = []
    for (uid, color_name, color_rgb, _, _), (xy, yaw) in zip(MUGS, sampled, strict=True):
        mug_mat = pla_material(
            f"mug_{uid}",
            color_rgb,
            roughness=0.30,
            is_rt=is_rt,
            clearcoat=0.14,
            transmission=0.03,
            transmission_color=color_rgb,
        )
        entities.append(
            RigidObjectCfg(
                uid=uid,
                body_type="dynamic",
                init_pos=[*xy, MUG_TABLE_Z],
                init_rot=[0.0, 0.0, yaw],
                shape=collision_shape,
                visuals=[
                    VisualElementCfg(
                        representation=MeshCfg(fpath=str(kit.path("mug")), visual_material=mug_mat)
                    )
                ],
                attrs=RigidBodyPhysicsCfg(
                    mass_props=MassPropertiesCfg(mass=MUG_MASS_KG),
                    collision_props=contact,
                    material_props=RigidBodyMaterialCfg(
                        static_friction=0.95, dynamic_friction=0.85, restitution=0.0
                    ),
                ),
            )
        )
        mugs.append(MugSpec(uid, color_name, color_rgb, xy, yaw, hull))
    return MugTreeScene(
        seed=seed,
        ordinal=ordinal,
        entities=tuple(entities),
        mugs=tuple(mugs),
        pegs=_world_pegs(MUG_TABLE_Z),
        source_hashes=kit.source_hashes,
    )


def _pose(world, uid: str) -> np.ndarray:
    return world.objects[uid].get_local_pose(to_matrix=True)[0].detach().cpu().numpy().copy()


def _points(pose: np.ndarray, hull: np.ndarray) -> np.ndarray:
    return hull @ pose[:3, :3].T + pose[:3, 3]


def _peg_threaded(pose: np.ndarray, pegs: tuple[Peg, ...]) -> int | None:
    """Return the peg index if a peg shaft threads strictly through the mug's handle loop."""
    rot, pos = pose[:3, :3], pose[:3, 3]
    for peg in pegs:
        q0 = rot.T @ (peg.root_xyz - pos)
        q1 = rot.T @ (peg.tip_xyz - pos)
        seg = q1 - q0
        length = float(np.linalg.norm(seg))
        if length < 1e-6:
            continue
        axis = seg / length
        # Require the peg to pierce the handle symmetry plane (y=0) inside the
        # handle opening (x in [40, 78] mm, strictly outside the cup hollow x <= 40 mm).
        if abs(axis[1]) < 0.45:
            continue
        s = float(np.clip(-q0[1] / seg[1], 0.0, 1.0))
        crossing = q0 + s * seg
        if (
            abs(crossing[1]) <= 0.012
            and 0.040 <= crossing[0] <= 0.078
            and 0.010 <= crossing[2] <= 0.084
        ):
            return peg.index
    return None


class MugTreeScore:
    """Verify grasped, lifted, released, and settled handle-on-peg hanging."""

    def __init__(self, world, scene: MugTreeScene):
        self.world = world
        self.scene = scene
        self.contacts = JawContacts(world)
        self.ids = {m.uid: self.contacts.sensor.get_actor_ids(m.uid).item() for m in scene.mugs}
        self.samples = {m.uid: deque(maxlen=SETTLING_FRAMES) for m in scene.mugs}
        self.carry_streak = dict.fromkeys(self.ids, 0)
        self.carried = dict.fromkeys(self.ids, False)
        self.free_ticks = dict.fromkeys(self.ids, 0)

    def observe(self):
        held = self.contacts.held_ids
        for mug in self.scene.mugs:
            uid = mug.uid
            obj = _pose(self.world, uid)
            verts = _points(obj, mug.hull)
            clearance = float(verts[:, 2].min() - self.scene.table_z)
            is_held = any(self.ids[uid] in held[arm] for arm in ("left", "right"))
            if is_held and clearance >= 0.030:
                self.carry_streak[uid] += 1
                if self.carry_streak[uid] >= _MIN_CARRY_FRAMES:
                    self.carried[uid] = True
            else:
                self.carry_streak[uid] = 0
            self.free_ticks[uid] = 0 if is_held else self.free_ticks[uid] + 1
            peg_index = _peg_threaded(obj, self.scene.pegs)
            self.samples[uid].append((peg_index, clearance, verts, obj[:3, 3].copy()))

    def report(self, returned):
        status = {}
        used_pegs = set()
        for mug in self.scene.mugs:
            uid = mug.uid
            window = list(self.samples[uid])
            if len(window) < SETTLING_FRAMES:
                status[uid] = {"hung": False, "carried": self.carried[uid]}
                continue
            peg_ids = [item[0] for item in window]
            peg_index = peg_ids[-1]
            same_peg = peg_index is not None and all(p == peg_index for p in peg_ids)
            min_clearance = float(min(item[1] for item in window))
            first_verts = window[0][2]
            displacement = float(
                max(np.linalg.norm(item[2] - first_verts, axis=1).max() for item in window)
            )
            released = self.free_ticks[uid] >= SETTLING_FRAMES
            settled = displacement <= 0.002
            hung = bool(
                same_peg
                and self.carried[uid]
                and released
                and settled
                and min_clearance >= _MIN_TABLE_CLEARANCE_M
            )
            if hung:
                used_pegs.add(peg_index)
            status[uid] = {
                "hung": hung,
                "peg_index": peg_index if same_peg else None,
                "carried": self.carried[uid],
                "released": released,
                "settled": settled,
                "min_table_clearance_m": min_clearance,
                "settling_displacement_m": displacement,
                "end_xyz_m": window[-1][3].tolist(),
            }
        distinct_pegs = len(used_pegs) == len(self.scene.mugs)
        return {
            **self.scene.description(),
            "task": "mug-tree",
            "success": bool(
                returned["reached"]
                and distinct_pegs
                and all(entry["hung"] for entry in status.values())
            ),
            "distinct_pegs": distinct_pegs,
            "return_to_start": returned,
            "mugs": status,
        }


def rollout(world, scene: MugTreeScene, *, capture=None, viewer=False):
    """Grasp the mug wall, raise the lift axis, thread the handle on a peg, and return home."""
    from .manipulation import Manipulation, gap_at_pad, grip_rotation, pad_offset

    score = MugTreeScore(world, scene)

    def observe():
        score.contacts.update(world)
        score.observe()

    motion = Manipulation(world, capture=capture, viewer=viewer, after_step=observe)
    motion.hold(0.4)
    phases = {"grasp": motion.frames}

    mug = scene.mugs[0]
    peg = scene.pegs[mug.target_peg]
    peg_mid = 0.5 * (peg.root_xyz + peg.tip_xyz)

    T_mug = _pose(world, mug.uid)
    mug_yaw = float(np.arctan2(T_mug[1, 0], T_mug[0, 0]))
    # Pinch the front-left rim (125° CCW from the handle) so the handle projects ~8 cm
    # right of the left TCP, keeping both wrist and cup body well clear of the tree pole.
    theta_local = np.deg2rad(125.0)
    wall_local = np.array(
        [MUG_WALL_RADIUS * np.cos(theta_local), MUG_WALL_RADIUS * np.sin(theta_local), 0.082]
    )
    wall_world = T_mug[:3, :3] @ wall_local + T_mug[:3, 3]
    grip_yaw = mug_yaw + theta_local - np.pi
    grasp_rot = grip_rotation(grip_yaw, tilt=np.deg2rad(38.0))

    open_angle = -0.35
    close_limit = float(world.command_limits["left_gripper"][1])
    pad_off = pad_offset(MUG_WALL_THICKNESS)
    open_pad_off = pad_offset(gap_at_pad(open_angle))

    above = wall_world + np.array([0.0, 0.0, 0.055]) - grasp_rot @ open_pad_off
    at_wall = wall_world - grasp_rot @ open_pad_off
    clamp_tcp = wall_world - grasp_rot @ pad_off

    motion.set_grippers({"left": open_angle}, 0.35)
    motion.move_arms({"left": (above, grasp_rot)}, 1.2)
    motion.move_arms({"left": (at_wall, grasp_rot)}, 0.8)
    arm_idx, arm_q = motion._solve("left", clamp_tcp, grasp_rot)
    grip_idx = world.names.index("left_gripper")
    motion._ramp([*arm_idx, grip_idx], np.append(arm_q, min(0.31, close_limit)), 0.5)
    motion.set_grippers({"left": close_limit}, 0.2)
    motion.hold(0.2)

    phases["lift"] = motion.frames
    hang_rot = grip_rotation(np.deg2rad(-115.0), tilt=np.deg2rad(68.0))
    motion.move_arms({"left": (clamp_tcp + np.array([0.02, -0.02, 0.085]), hang_rot)}, 1.0)
    motion.set_lift(HANG_LIFT_M, 1.0)
    motion.hold(0.2)

    if score.carried[mug.uid]:
        phases["hang"] = motion.frames
        T_tcp_lifted = world.link_pose("left_tcp")
        T_mug_lifted = _pose(world, mug.uid)
        T_tcp_to_mug = np.linalg.inv(T_tcp_lifted) @ T_mug_lifted
        handle_in_tcp = T_tcp_to_mug[:3, :3] @ MUG_HANDLE_LOCAL + T_tcp_to_mug[:3, 3]
        offset_world = hang_rot @ handle_in_tcp

        def tcp_for_handle(handle_world):
            return handle_world - offset_world

        wp_pre = peg.tip_xyz + np.array([0.0, 0.060, 0.028])
        wp_tip = peg.tip_xyz + np.array([0.0, 0.012, 0.010])
        wp_mid = peg_mid + np.array([0.0, 0.005, 0.004])
        wp_seat = peg_mid + np.array([0.0, 0.002, -0.014])

        for wp, dur in ((wp_pre, 1.3), (wp_tip, 0.8), (wp_mid, 0.8), (wp_seat, 0.6)):
            motion.move_arms({"left": (tcp_for_handle(wp), hang_rot)}, dur)

        phases["release"] = motion.frames
        motion.set_grippers({"left": open_angle}, 0.6)
        motion.hold(0.25)
        motion.move_arms(
            {"left": (tcp_for_handle(wp_seat) + np.array([-0.04, 0.09, 0.02]), hang_rot)}, 1.0
        )

    phases["return_to_start"] = motion.frames
    returned = motion.return_to_start(include_lift=True)
    motion.hold(0.4)
    return {
        **score.report(returned),
        "frames": motion.frames,
        "phase_frames": phases,
    }

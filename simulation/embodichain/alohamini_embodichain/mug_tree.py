"""Mug tree and two mugs in BlackStudioBooth, replacing the tangram tabletop layout."""

from collections import deque
from dataclasses import dataclass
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
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.shapes import CompoundShapeCfg, MeshCfg, MeshCollisionCfg, ShapePartCfg

from alohamini.simulation.assets.provenance import file_sha256

from . import black_studio
from .runtime import BASE_XYZ, SETTLING_FRAMES, tabletop_initial_positions
from .scene import TABLE_Z

# Keep the mug tree centred in the BlackStudioBooth tabletop workspace with full
# headroom under STUDIO_CAMERA and clean clearance from both folded AlohaMini arms.
TREE_XY = np.array(BASE_XYZ[:2]) + (0.344, 0.0)
TREE_YAW_DEG = 45.0
TREE_BASE_RADIUS = 0.075
TREE_COLOR = (0.58, 0.40, 0.25)

MUG_BODY_RADIUS = 0.041
MUG_HEIGHT = 0.0955
MUG_HANDLE_LOCAL = np.array([0.056, 0.0, 0.046])
MUG_MASS_KG = 0.10
_HANG_CLEARANCE_Z = 0.045
_PEG_PROXIMITY_M = 0.048
_BUNDLED_ASSETS = Path(__file__).with_name("assets") / "mug_tree"

# Exact CAD peg tips in mug_tree.obj local metres (base bottom at Z=0, pole at XY=(0,0)).
_LOCAL_PEGS = (
    (0.0433, 0.0, 0.127),
    (-0.0433, 0.0, 0.137),
    (0.0, -0.0433, 0.207),
    (0.0, 0.0433, 0.217),
    (0.0433, 0.0, 0.287),
    (-0.0433, 0.0, 0.297),
)

# Two distinct glazed ceramic mugs flanking the mug tree on left (+Y) and right (-Y).
MUGS = (
    ("left_mug", "red", (0.82, 0.22, 0.18), (0.235, 0.165), 115.0),
    ("right_mug", "blue", (0.16, 0.50, 0.78), (0.235, -0.165), -115.0),
)


def _rotation(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


@dataclass(frozen=True)
class MugSpec:
    uid: str
    color_name: str
    color_rgb: tuple[float, float, float]
    initial_xy: tuple[float, float]
    start_yaw_deg: float


@dataclass(frozen=True)
class MugTreeScene:
    studio: ClassVar = black_studio
    seed: int
    ordinal: int
    entities: tuple
    mugs: tuple[MugSpec, ...]
    pegs_xyz: np.ndarray
    source_hashes: dict

    def description(self):
        return {
            "recipe": "alohamini_printed_mug_tree_v1",
            "tree_xy_m": TREE_XY.tolist(),
            "tree_yaw_deg": TREE_YAW_DEG,
            "environment": self.studio.description(),
            "initial_joint_positions": tabletop_initial_positions(),
            "seed": self.seed,
            "ordinal": self.ordinal,
            "table_z_m": TABLE_Z,
            "sources_sha256": self.source_hashes,
            "pegs_xyz_m": self.pegs_xyz.tolist(),
            "mugs": [
                {
                    "uid": m.uid,
                    "color": m.color_name,
                    "start_xy_m": list(m.initial_xy),
                    "start_yaw_deg": m.start_yaw_deg,
                }
                for m in self.mugs
            ],
        }


def _visual_mesh(path, color, *, roughness=0.45, approximation="convex_hull"):
    return MeshCfg(
        fpath=str(path),
        visual_material=VisualMaterialCfg(
            base_color=[*color, 1.0], roughness=roughness, metallic=0.0
        ),
        collision=MeshCollisionCfg(approximation=approximation),
    )


def _resolve_assets(asset_dir: Path | None):
    from .print_assets import PrintKit, asset_root, load_kit

    if asset_dir is not None:
        return load_kit(asset_dir, "mug-tree")
    custom = asset_root(None) / "mug-tree" / "kit.json"
    if custom.is_file():
        return load_kit(None, "mug-tree")
    hashes = {
        "mug_tree": file_sha256(_BUNDLED_ASSETS / "mug_tree.obj"),
        "mug": file_sha256(_BUNDLED_ASSETS / "mug.obj"),
    }
    return PrintKit(_BUNDLED_ASSETS, hashes)


def _mug_collision_shape(kit):
    col_dir = kit.directory / "mug_collision"
    parts = sorted(col_dir.glob("part_*.obj"))
    if parts:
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
    return MeshCfg(
        fpath=str(kit.path("mug")),
        collision=MeshCollisionCfg(approximation="convex_hull"),
    )


def _sample_mug_poses(seed: int, ordinal: int):
    if seed == 0 and ordinal == 0:
        return [(xy, yaw) for _, _, _, xy, yaw in MUGS]
    rng = np.random.default_rng(np.random.SeedSequence([seed, ordinal]))
    poses = []
    for _, _, _, nominal_xy, nominal_yaw in MUGS:
        xy = np.asarray(nominal_xy, dtype=float)
        for _ in range(128):
            cand = xy + rng.uniform(-0.015, 0.015, size=2)
            clear_tree = (
                np.linalg.norm(cand - TREE_XY) >= TREE_BASE_RADIUS + MUG_BODY_RADIUS + 0.025
            )
            clear_other = all(
                np.linalg.norm(cand - prev_xy) >= 2 * MUG_BODY_RADIUS + 0.035
                for prev_xy, _ in poses
            )
            if clear_tree and clear_other:
                yaw = float(nominal_yaw + rng.uniform(-20.0, 20.0))
                poses.append((tuple(cand.tolist()), yaw))
                break
        else:
            poses.append((nominal_xy, nominal_yaw))
    return poses


def _world_pegs() -> np.ndarray:
    rot = _rotation(TREE_YAW_DEG)
    pegs = []
    for x, y, z in _LOCAL_PEGS:
        wx, wy = rot @ np.array([x, y]) + TREE_XY
        pegs.append([wx, wy, TABLE_Z + z])
    return np.asarray(pegs, dtype=float)


def make_scene(asset_dir: Path | None, seed: int, ordinal: int) -> MugTreeScene:
    kit = _resolve_assets(asset_dir)
    contact = CollisionPropertiesCfg(contact_offset=0.0005, rest_offset=0.0)
    entities = [
        *MugTreeScene.studio.furniture(),
        RigidObjectCfg(
            uid="mug_tree",
            body_type="static",
            init_pos=[*TREE_XY, TABLE_Z],
            init_rot=[0.0, 0.0, TREE_YAW_DEG],
            shape=_visual_mesh(
                kit.path("mug_tree"), TREE_COLOR, roughness=0.68, approximation="triangle_mesh"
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
    sampled = _sample_mug_poses(seed, ordinal)
    mugs = []
    for (uid, color_name, color_rgb, _, _), (xy, yaw) in zip(MUGS, sampled, strict=True):
        entities.append(
            RigidObjectCfg(
                uid=uid,
                body_type="dynamic",
                init_pos=[*xy, TABLE_Z],
                init_rot=[0.0, 0.0, yaw],
                shape=collision_shape,
                visuals=[
                    VisualElementCfg(
                        representation=_visual_mesh(kit.path("mug"), color_rgb, roughness=0.25)
                    )
                ],
                attrs=RigidBodyPhysicsCfg(
                    mass_props=MassPropertiesCfg(mass=MUG_MASS_KG),
                    collision_props=contact,
                    material_props=RigidBodyMaterialCfg(
                        static_friction=0.8, dynamic_friction=0.6, restitution=0.0
                    ),
                ),
            )
        )
        mugs.append(MugSpec(uid, color_name, color_rgb, xy, yaw))
    return MugTreeScene(
        seed=seed,
        ordinal=ordinal,
        entities=tuple(entities),
        mugs=tuple(mugs),
        pegs_xyz=_world_pegs(),
        source_hashes=kit.source_hashes,
    )


def _pose(world, uid: str) -> np.ndarray:
    return world.objects[uid].get_local_pose(to_matrix=True)[0].detach().cpu().numpy().copy()


class MugTreeScore:
    """Measure whether both mugs are hung stably on the mug tree pegs."""

    def __init__(self, world, scene: MugTreeScene):
        self.world = world
        self.scene = scene
        self.samples = {m.uid: deque(maxlen=SETTLING_FRAMES) for m in scene.mugs}

    def observe(self):
        for mug in self.scene.mugs:
            pose = _pose(self.world, mug.uid)
            handle_world = pose[:3, :3] @ MUG_HANDLE_LOCAL + pose[:3, 3]
            peg_dist = float(np.linalg.norm(self.scene.pegs_xyz - handle_world, axis=1).min())
            elevated = float(pose[2, 3] - TABLE_Z) >= _HANG_CLEARANCE_Z
            self.samples[mug.uid].append((elevated, peg_dist, pose[:3, 3].copy()))

    def report(self, returned):
        status = {}
        for uid, window in self.samples.items():
            if len(window) < SETTLING_FRAMES:
                status[uid] = {"hung": False}
                continue
            hung = all(elev and dist <= _PEG_PROXIMITY_M for elev, dist, _ in window)
            status[uid] = {
                "hung": bool(hung),
                "max_peg_distance_m": float(max(dist for _, dist, _ in window)),
                "end_xyz_m": window[-1][2].tolist(),
            }
        return {
            "task": "mug-tree",
            "success": bool(returned["reached"] and all(s["hung"] for s in status.values())),
            "return_to_start": returned,
            "mugs": status,
        }


def rollout(world, scene: MugTreeScene, *, capture=None, viewer=False):
    """Settle the mug tree and two mugs in physics and report their resting poses."""
    from .manipulation import Manipulation

    motion = Manipulation(world, capture=capture, viewer=viewer)
    motion.hold(1.0)
    settled = {}
    stable = True
    for mug in scene.mugs:
        pose = _pose(world, mug.uid)
        pos = pose[:3, 3]
        upright_cos = float(pose[2, 2])
        drift_xy = float(np.linalg.norm(pos[:2] - np.asarray(mug.initial_xy)))
        z_err = float(abs(pos[2] - TABLE_Z))
        ok = upright_cos >= 0.98 and drift_xy <= 0.010 and z_err <= 0.005
        stable = stable and ok
        settled[mug.uid] = {
            "xyz_m": pos.tolist(),
            "upright_cos": upright_cos,
            "drift_xy_m": drift_xy,
            "z_error_m": z_err,
            "stable": ok,
        }
    return {
        **scene.description(),
        "task": "mug-tree",
        "success": stable,
        "frames": motion.frames,
        "settled_mugs": settled,
    }

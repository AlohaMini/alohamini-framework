"""Seeded placements in the right arm's tabletop workspace, in metres."""

from dataclasses import dataclass
from pathlib import Path

from embodichain.lab.sim.cfg import (
    MassPropertiesCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    UsdSourceCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.scene.composition import SceneFragment
from embodichain.lab.sim.scene.layout import LayoutProblem
from embodichain.lab.sim.scene.procedural import SceneRecipe, generate
from embodichain.lab.sim.shapes import CubeCfg

from alohamini.simulation.assets.provenance import file_sha256

from . import PRINTED_TASKS, TASKS, printed_task

RECIPE = "alohamini_tabletop_v1"
TABLE_Z = 0.75
BLOCK_HALF = 0.03
GOAL_HALF = 0.07


@dataclass(frozen=True)
class VisualProp:
    usd: Path
    prim: str

    def config(self):
        return VisualObjectCfg(
            uid="scene_prop",
            source=UsdSourceCfg(file_path=str(self.usd), source_prim_path=self.prim),
            source_pose_mode="preserve",
        )

    def description(self):
        return dict(
            file=self.usd.name,
            usd_sha256=file_sha256(self.usd),
            prim=self.prim,
            pose="authored",
            role="visual",
        )


def box(size, color):
    return CubeCfg(size=list(size), visual_material=VisualMaterialCfg(base_color=[*color, 1.0]))


def make_scene(task, seed, ordinal, asset_dir=None, sort=None):
    if task == "color-sort":
        from .color_sort import make_scene as make_sort

        return make_sort(asset_dir, seed, ordinal, sort)
    if sort is not None:
        raise ValueError("Sorting options require color-sort")
    if task in PRINTED_TASKS:
        return printed_task(task).make_scene(asset_dir, seed, ordinal)
    if task not in TASKS:
        raise ValueError(f"Unknown tabletop task: {task}")
    return tabletop(seed, ordinal)


@dataclass(frozen=True)
class Tabletop:
    seed: int
    ordinal: int
    entities: tuple
    block_xy: tuple[float, float]

    @property
    def goal_xy(self):
        x, y = self.block_xy
        return (x, y - 0.10)

    def description(self):
        return dict(
            recipe=RECIPE,
            seed=self.seed,
            ordinal=self.ordinal,
            block_xy_m=self.block_xy,
            push_target_xy_m=self.goal_xy,
            table_z_m=TABLE_Z,
        )


def tabletop(seed: int, ordinal: int) -> Tabletop:
    home = (0.30, -0.18)
    thickness = 0.05
    table = RigidObjectCfg(
        uid="table",
        body_type="static",
        init_pos=[0.50, 0, TABLE_Z - thickness / 2],
        shape=box((0.90, 0.80, thickness), (0.20, 0.22, 0.24)),
    )
    block = RigidObjectCfg(
        uid="block",
        body_type="dynamic",
        init_pos=[*home, TABLE_Z + BLOCK_HALF],
        shape=box((2 * BLOCK_HALF,) * 3, (0.06, 0.35, 0.92)),
        attrs=RigidBodyPhysicsCfg(mass_props=MassPropertiesCfg(mass=0.05)),
    )
    # Bounds describe the entire box. Leave 15 mm of XY variation on either side.
    radius = BLOCK_HALF + 0.015
    bounds = (tuple(v - radius for v in home), tuple(v + radius for v in home))
    problem = LayoutProblem(
        "table", {"block": home}, {"block": (BLOCK_HALF, BLOCK_HALF)}, {"block": bounds}
    )
    result = generate(
        SceneRecipe(RECIPE, SceneFragment([table, block]), problem), seed=seed, ordinal=ordinal
    )
    if result.fragment is None:
        raise RuntimeError(f"Tabletop generation failed: {result.layout.message}")
    return Tabletop(
        seed, ordinal, tuple(result.fragment.entities), result.layout.xy_by_uid["block"]
    )

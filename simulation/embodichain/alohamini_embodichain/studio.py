"""Worktable, laboratory floor, lighting and freestanding drape for the tabletop tasks."""

from pathlib import Path

import numpy as np
from embodichain.lab.sim.cfg import LightCfg, RigidObjectCfg, VisualObjectCfg
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.shapes import CompoundShapeCfg, CubeCfg, MeshCfg, PlaneCfg, ShapePartCfg

TABLE_Z = 0.75
TABLE_NEAR_X = 0.05
TABLE_DEPTH = 0.90
TABLE_WIDTH = 0.80
_SLAB = 0.05
_WEAVE = Path(__file__).with_name("materials") / "woven_normal.png"


def floor() -> VisualObjectCfg:
    """Matte floor at the height of the SDK's hidden, collidable ground plane."""
    return VisualObjectCfg(
        uid="studio_floor",
        shape=PlaneCfg(
            size=[14.0, 14.0],
            visual_material=VisualMaterialCfg(
                base_color=[0.083, 0.085, 0.087, 1.0], roughness=0.87
            ),
        ),
    )


def lights() -> tuple[LightCfg, LightCfg]:
    """Neutral key and fill shared by the printed tabletop scenes."""
    return (
        LightCfg(uid="studio_key", init_pos=(-0.15, -0.50, 2.20), intensity=9.5),
        LightCfg(uid="studio_fill", init_pos=(0.50, 0.55, 1.90), intensity=4.5),
    )


def table() -> RigidObjectCfg:
    """The slab and underframe share their contact and visual geometry in one static body."""
    top = VisualMaterialCfg(base_color=[0.037, 0.039, 0.042, 1.0], roughness=0.82)
    steel = VisualMaterialCfg(base_color=[0.035, 0.039, 0.045, 1.0], metallic=0.38, roughness=0.46)
    slab_z = TABLE_Z - _SLAB / 2
    parts = [
        ShapePartCfg(shape=CubeCfg(size=[TABLE_DEPTH, TABLE_WIDTH, _SLAB], visual_material=top))
    ]
    leg_height = TABLE_Z - _SLAB
    tube = 0.036
    inset = 0.046
    dx, dy = TABLE_DEPTH / 2 - inset, TABLE_WIDTH / 2 - inset

    def underframe_box(x, y, z, size):
        return ShapePartCfg(
            position=(x, y, z - slab_z), shape=CubeCfg(size=size, visual_material=steel)
        )

    for x in (-dx, dx):
        for y in (-dy, dy):
            parts.append(underframe_box(x, y, leg_height / 2, [tube, tube, leg_height]))
    # Rails span between the legs. The front centre remains clear for the robot base.
    rail_z = leg_height - tube / 2
    for y in (-dy, dy):
        parts.append(underframe_box(0, y, rail_z, [2 * dx - tube, tube, tube]))
    for x in (-dx, dx):
        parts.append(underframe_box(x, 0, rail_z, [tube, 2 * dy - tube, tube]))
    return RigidObjectCfg(
        uid="table",
        body_type="static",
        init_pos=[TABLE_NEAR_X + TABLE_DEPTH / 2, 0, slab_z],
        shape=CompoundShapeCfg(parts=parts),
    )


def _curtain_track():
    """Rail with rounded corners and an open doorway behind the robot to its right."""
    back, side, front, bend = 1.62, 1.44, -2.40, 0.24
    step = 0.017

    def line(start, end):
        count = int(np.ceil(np.linalg.norm(np.subtract(end, start)) / step))
        return np.linspace(start, end, count, endpoint=False)

    def corner(center, angle):
        count = int(np.ceil(np.pi * bend / (2 * step)))
        theta = np.linspace(angle, angle - np.pi / 2, count, endpoint=False)
        return center + bend * np.column_stack((np.cos(theta), np.sin(theta)))

    return np.vstack(
        [
            line((front, -0.78), (front, side - bend)),
            corner((front + bend, side - bend), np.pi),
            line((front + bend, side), (back - bend, side)),
            corner((back - bend, side - bend), np.pi / 2),
            line((back, side - bend), (back, -side + bend)),
            corner((back - bend, -side + bend), 0.0),
            line((back - bend, -side), (-1.69, -side)),
            (-1.69, -side),
        ]
    )


def backdrop() -> VisualObjectCfg:
    """A finite, double-sided fabric mesh outside the robot and the normal orbit path."""
    route = _curtain_track()
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    tangents = np.gradient(route, axis=0)
    inward = np.column_stack((tangents[:, 1], -tangents[:, 0]))
    inward /= np.linalg.norm(inward, axis=1, keepdims=True)
    s, h = np.meshgrid(length, np.linspace(0, 1, 25))
    # Folds hang from gathers with uneven spacing. Their crests wander and broaden
    # towards the hem, so the cloth has a different silhouette from each side.
    phase = 2 * np.pi * s / 0.19 + 1.05 * np.sin(5.7 * s)
    phase += (1 - h) * (0.65 * np.sin(4.1 * s + 2.4 * h) + 0.33 * np.sin(8.1 * s))
    amplitude = (0.033 + 0.007 * np.sin(3.8 * s)) * (1.18 - 0.28 * h)
    pleats = amplitude * (np.sin(phase) + 0.21 * np.sin(2 * phase + 0.4))
    xy = route + pleats[:, :, None] * inward
    hem = 0.025 + 0.009 * (1 + np.sin(phase + 0.4))
    heading = 2.30 - 0.014 * (1 - np.cos(phase))
    z = (1 - h) * hem + h * heading
    vertices = np.dstack((xy, z))
    normals = np.cross(np.gradient(vertices, axis=1), np.gradient(vertices, axis=0))
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    ids = np.arange(s.size, dtype=np.int32).reshape(s.shape)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]
    faces = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
    # Original tile of woven thread normals. UVs repeat every 48 mm in both directions.
    material = VisualMaterialCfg(
        base_color=[0.024, 0.026, 0.029, 1.0],
        roughness=0.91,
        normal_texture=str(_WEAVE),
        parameters={"double_sided": True},
    )
    return VisualObjectCfg(
        uid="studio_curtain",
        shape=MeshCfg(
            vertices=vertices.reshape(-1, 3).astype(np.float32),
            triangles=faces,
            normals=normals.reshape(-1, 3).astype(np.float32),
            uv_coords=(np.stack((s, z), axis=-1) / 0.048).reshape(-1, 2).astype(np.float32),
            visual_material=material,
        ),
    )

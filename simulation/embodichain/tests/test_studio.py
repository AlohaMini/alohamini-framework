import numpy as np
from alohamini_embodichain.studio import (
    TABLE_DEPTH,
    TABLE_NEAR_X,
    TABLE_WIDTH,
    TABLE_Z,
    backdrop,
    floor,
    table,
)
from embodichain.lab.sim.cfg import VisualObjectCfg
from embodichain.lab.sim.spawn.descriptors import visual_desc_from_cfg


def test_table_support_preserves_the_work_area_and_open_underframe():
    bench = table()
    parts = bench.shape.parts
    size = np.array([part.shape.size for part in parts])
    center = np.asarray(bench.init_pos) + np.array([part.position for part in parts])
    low, high = center - size / 2, center + size / 2
    top = np.argmax(high[:, 2])
    np.testing.assert_allclose(low[top, :2], [TABLE_NEAR_X, -TABLE_WIDTH / 2])
    np.testing.assert_allclose(high[top], [TABLE_NEAR_X + TABLE_DEPTH, TABLE_WIDTH / 2, TABLE_Z])
    assert np.isclose(low[:, 2], 0).sum() == 4
    assert low[:, 2].min() >= -1e-8
    # Touching faces are intentional. Neither rail nor leg passes through another part.
    overlap = np.minimum(high[:, None], high) - np.maximum(low[:, None], low)
    assert not np.any(np.all(overlap > 1e-8, axis=-1) & ~np.eye(len(parts), dtype=bool))
    # The lab floor covers the existing ground collision, including under all four legs.
    ground = floor()
    visual, _ = visual_desc_from_cfg(ground)
    assert visual.physics is None and not visual.collisions and len(visual.renders) == 1
    np.testing.assert_allclose(ground.init_pos[2], low[:, 2].min(), atol=1e-8)
    assert np.all(np.asarray(ground.shape.size) / 2 > np.maximum(abs(low), abs(high))[:, :2])


def test_curtain_has_consistently_wound_folds_clear_of_the_orbit():
    curtain = backdrop()
    assert isinstance(curtain, VisualObjectCfg)
    mesh = curtain.shape
    p = mesh.vertices[mesh.triangles]
    face_normals = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    normals = mesh.normals[mesh.triangles].mean(axis=1)
    assert np.all(np.sum(face_normals * normals, axis=1) > 0)
    assert mesh.vertices[:, 2].min() > 0
    # A camera can orbit the work area all the way around at a one-metre radius.
    assert np.linalg.norm(mesh.vertices[:, :2] - [0.2, 0.0], axis=1).min() > 1.0
    # Looking from the props towards the robot sees the curtain beyond it.
    x, y, z = mesh.vertices.T
    assert np.any((x < -2.0) & (abs(y) < 0.12) & (abs(z - 1.4) < 0.12))
    assert mesh.visual_material.parameters["double_sided"]

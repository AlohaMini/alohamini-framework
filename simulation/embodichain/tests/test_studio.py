import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import trimesh
from alohamini_embodichain.studio import (
    TABLE_DEPTH,
    TABLE_NEAR_X,
    TABLE_WIDTH,
    TABLE_Z,
    backdrop,
    floor,
    table,
)
from alohamini_embodichain.tangram import TangramScene
from embodichain.lab.sim.cfg import VisualObjectCfg
from embodichain.lab.sim.spawn.descriptors import visual_desc_from_cfg


def test_wheel_ships_studio_and_demonstration_assets(tmp_path):
    from alohamini_embodichain.demonstrations import demonstration

    package = Path(__file__).resolve().parents[1]
    source = tmp_path / "source"
    shutil.copytree(
        package / "alohamini_embodichain",
        source / "alohamini_embodichain",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copyfile(package / "pyproject.toml", source / "pyproject.toml")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-index",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(tmp_path),
            str(source),
        ],
        check=True,
    )
    prefix = "alohamini_embodichain/assets/black_studio_booth/"
    expected = {
        file.relative_to(source).as_posix()
        for file in (source / prefix).rglob("*")
        if file.is_file()
    }
    assert prefix + "scene_manifest.json" in expected
    with ZipFile(next(tmp_path.glob("*.whl"))) as wheel:
        assert "alohamini_embodichain/assets/tangram_layouts.csv" in wheel.namelist()
        assert {name for name in wheel.namelist() if name.startswith(prefix)} == expected
        for task, name in [
            ("reach", "reach.py"),
            ("push", "push.py"),
            ("color-sort", "color_sort.py"),
        ]:
            program = demonstration(task, 42)
            assert program.name == name
            assert (
                wheel.read(f"alohamini_embodichain/assets/experts/{name}") == program.read_bytes()
            )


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


def test_tangram_booth_aligns_visible_meshes_with_the_table_and_keeps_the_orbit_clear():
    environment = TangramScene.environment
    objects = {obj.uid: obj for obj in [*environment.furniture(), environment.floor()]}
    bench = objects.pop("table")
    slab = bench.visuals[0].representation
    visible = trimesh.load_mesh(slab.fpath, process=False).bounds + bench.init_pos
    half_size = np.asarray(bench.shape.size) / 2
    np.testing.assert_allclose(visible, [bench.init_pos - half_size, bench.init_pos + half_size])
    np.testing.assert_allclose(visible[1, 2], TABLE_Z)
    frame = objects["booth_desk_frame"]
    assert frame.shape.collision.approximation == "triangle_mesh"
    np.testing.assert_allclose(trimesh.load_mesh(frame.shape.fpath).bounds[1, 2], visible[0, 2])
    assert len(objects) == 12 and objects["booth_carpet_floor"].init_pos[2] == 0

    for name, entity in objects.items():
        assert Path(entity.shape.fpath).is_file()
        if name.startswith("booth_curtain_"):
            vertices = (
                trimesh.load_mesh(entity.shape.fpath, process=False).vertices + entity.init_pos
            )
            assert np.linalg.norm(vertices[:, :2] - [0.2, 0], axis=1).min() > 1.0
    for mesh in [slab, *(entity.shape for entity in objects.values())]:
        material = mesh.visual_material
        for field in (
            "base_color_texture",
            "normal_texture",
            "ao_texture",
            "roughness_texture",
            "metallic_texture",
        ):
            texture = getattr(material, field)
            if texture is not None:
                assert Path(texture).is_file()
    assert len(environment.lights()) == 3
    assert Path(slab.visual_material.base_color_texture).name == "tex_desk_rgb.png"

import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import trimesh
from alohamini_embodichain.scene import TABLE_Z
from alohamini_embodichain.tangram import TangramScene


def test_wheel_ships_studio_and_demonstration_assets(tmp_path):
    from alohamini_embodichain.demonstrations import demonstration

    with pytest.raises(ValueError, match="No demonstration"):
        demonstration("../push")
    with pytest.raises(ValueError, match="No demonstration"):
        demonstration("tangram")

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
            program = demonstration(task)
            assert program.name == name
            assert (
                wheel.read(f"alohamini_embodichain/assets/experts/{name}") == program.read_bytes()
            )


def test_booth_aligns_visible_meshes_with_the_table_and_keeps_the_orbit_clear():
    studio = TangramScene.studio
    objects = {obj.uid: obj for obj in [*studio.furniture(), studio.floor()]}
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
    assert len(studio.lights()) == 3
    assert Path(slab.visual_material.base_color_texture).name == "tex_desk_rgb.png"

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import trimesh
from alohamini_embodichain import black_studio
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


@pytest.mark.parametrize("mode", black_studio.RENDER_MODES)
def test_booth_aligns_visible_meshes_with_the_table_and_keeps_the_orbit_clear(monkeypatch, mode):
    monkeypatch.setenv(black_studio.RENDER_MODE_ENV, mode)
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
    cfg = studio.render_cfg()
    assert cfg.tone_mapping_enabled and cfg.tone_mapping_type == "aces"
    assert studio.description()["render_mode"] == mode
    if mode == "pbr":
        assert cfg.renderer == "rt" and cfg.denoising.offscreen == "optix"
        assert len(studio.lights()) == 4
        assert Path(frame.shape.fpath).name == "booth_desk_frame.obj"
        lantern = objects["booth_lantern_shell"].shape.visual_material
        assert lantern.emissive_intensity > 0
    elif mode == "baked_fastrt":
        assert cfg.renderer == "fast-rt" and cfg.denoising.offscreen == "dlss"
        assert len(studio.lights()) == 4
        assert Path(frame.shape.fpath).name == "booth_desk_frame_uv.obj"
        carpet_tex = objects["booth_carpet_floor"].shape.visual_material.base_color_texture
        assert Path(carpet_tex).name == "baked_booth_carpet_lightmap.png"
    else:
        assert cfg.renderer == "rt" and cfg.denoising.offscreen == "optix"
        assert len(studio.lights()) == 3
    assert Path(slab.visual_material.base_color_texture).name == "tex_desk_dark.png"


def test_black_studio_lighting_and_fastrt_desk_fusion(tmp_path, monkeypatch):
    monkeypatch.delenv(black_studio.RENDER_MODE_ENV, raising=False)
    assert black_studio.render_mode() == "baked_fastrt"
    with pytest.raises(ValueError, match="Unsupported BlackStudioBooth render mode"):
        black_studio.render_mode("invalid_mode")

    calls = {}
    fake_pbr_sim = SimpleNamespace(
        set_emission_light=lambda color=None, intensity=None: calls.update(
            color=color, intensity=intensity
        ),
    )
    black_studio.configure_lighting(fake_pbr_sim, mode="pbr")
    assert calls["color"] == [0.1, 0.11, 0.13]
    assert calls["intensity"] == pytest.approx(0.95)

    baked_calls = {}
    bound = {}

    class _FakeTable:
        def set_visual_material(self, mat):
            bound["table"] = mat

    fake_baked_sim = SimpleNamespace(
        set_indirect_lighting=lambda path: baked_calls.__setitem__("hdr", path),
        set_emission_light=lambda color=None, intensity=None: baked_calls.__setitem__(
            "intensity", intensity
        ),
        get_asset=lambda uid: _FakeTable() if uid == "table" else None,
        create_visual_material=lambda cfg: cfg,
    )
    black_studio.configure_lighting(fake_baked_sim, mode="baked_fastrt")
    assert Path(baked_calls["hdr"]).is_file()
    assert Path(baked_calls["hdr"]).name == "baked_booth_probe.hdr"
    assert baked_calls["intensity"] == pytest.approx(1.32)

    black_studio.bind_materials(fake_baked_sim, tmp_path, mode="baked_fastrt")
    desk_mat = bound["table"]
    assert Path(desk_mat.base_color_texture).is_file()
    assert Path(desk_mat.base_color_texture).name == "fused_desk_albedo.png"
    assert Path(desk_mat.roughness_texture).name == "tex_desk_rough_satin.png"
    assert Path(desk_mat.normal_texture).name == "tex_desk_norm.png"

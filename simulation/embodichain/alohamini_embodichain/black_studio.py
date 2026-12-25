"""Lighting, desk and enclosure for the BlackStudioBooth print scenes."""

import json
import os
from functools import cache
from pathlib import Path

import numpy as np
from embodichain.lab.sim.cfg import (
    DenoisingCfg,
    DLSSCfg,
    LightCfg,
    RenderCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    VisualElementCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.shapes import CubeCfg, MeshCfg, MeshCollisionCfg
from PIL import Image

_ROOT = Path(__file__).parent / "assets" / "black_studio_booth"
RENDER_MODE_ENV = "ALOHAMINI_STUDIO_RENDER_MODE"
RENDER_MODES = ("pbr", "baked_fastrt", "baked_rt")


@cache
def _manifest():
    return json.loads((_ROOT / "scene_manifest.json").read_text(encoding="utf-8"))


def recommended_camera(name: str) -> dict:
    return _manifest()["recommended_cameras"][name]


def render_mode(mode: str | None = None) -> str:
    """Resolve the active studio rendering mode."""
    selected = mode or os.environ.get(RENDER_MODE_ENV) or _manifest()["rendering"]["default_mode"]
    if selected not in RENDER_MODES:
        options = ", ".join(RENDER_MODES)
        raise ValueError(
            f"Unsupported BlackStudioBooth render mode {selected!r}; expected one of: {options}"
        )
    return selected


def is_offline_rt(mode: str | None = None) -> bool:
    """Return whether the selected mode runs DexSim's OfflineRT (``rt``) backend."""
    spec = _manifest()["rendering"]["modes"][render_mode(mode)]
    return spec["renderer"] == "rt"


def description(mode: str | None = None):
    manifest = _manifest()
    return {
        "name": manifest["name"],
        "version": manifest["version"],
        "render_mode": render_mode(mode),
    }


def render_cfg(mode: str | None = None) -> RenderCfg:
    """Build the calibrated native RenderCfg for the selected studio mode."""
    manifest = _manifest()
    rendering = manifest["rendering"]
    spec = rendering["modes"][render_mode(mode)]
    denoiser = spec["denoiser"]
    kwargs = dict(
        renderer=spec["renderer"],
        spp=spec["spp"],
        denoising=DenoisingCfg(window=denoiser, offscreen=denoiser),
        min_bounces=spec["min_bounces"],
        max_bounces=spec["max_bounces"],
        tone_mapping_enabled=True,
        tone_mapping_type=rendering["tone_mapping_type"],
        tone_mapping_exposure=spec["exposure"],
    )
    if "dlss_quality" in spec:
        kwargs["dlss"] = DLSSCfg(dlss_quality=spec["dlss_quality"])
    return RenderCfg(**kwargs)


def _desk_material(uid: str, albedo: Path):
    textures = _manifest()["rendering"]["desk_textures"]
    return VisualMaterialCfg(
        uid=uid,
        base_color=[1.0, 1.0, 1.0, 1.0],
        metallic=0.05,
        roughness=0.40,
        ior=1.48,
        base_color_texture=str(albedo),
        roughness_texture=str(_ROOT / textures["roughness"]),
        normal_texture=str(_ROOT / textures["normal"]),
    )


def _mesh(name: str, mode: str | None = None) -> MeshCfg:
    selected = render_mode(mode)
    manifest = _manifest()
    spec = manifest["assets"]["meshes"][f"{name}.obj"]
    if selected in ("baked_fastrt", "baked_rt") and "baked_lightmap" in spec:
        mesh_rel = spec.get("baked_uv") or spec["path"]
        params = {"double_sided": True} if spec.get("double_sided") else {}
        material = VisualMaterialCfg(
            uid=f"{selected}_{name}",
            base_color=list(spec["fastrt_base_color"]),
            metallic=0.0,
            roughness=0.96,
            base_color_texture=str(_ROOT / spec["baked_lightmap"]),
            parameters=params,
        )
        return MeshCfg(fpath=str(_ROOT / mesh_rel), visual_material=material)
    if selected in ("baked_fastrt", "baked_rt") and name == "booth_desk_top":
        desk = manifest["rendering"]["desk_textures"]
        material = _desk_material(f"{selected}_booth_desk_top", _ROOT / desk["base_color"])
        return MeshCfg(fpath=str(_ROOT / spec["path"]), visual_material=material)
    properties = dict(manifest["materials"][spec["material"]])
    for field, path in properties.pop("textures", {}).items():
        properties[field] = str(_ROOT / path)
    return MeshCfg(
        fpath=str(_ROOT / spec["path"]),
        visual_material=VisualMaterialCfg(**properties),
    )


def furniture(mode: str | None = None, *, table_z: float | None = None):
    """Give the desk one supporting surface and an open, collidable underframe."""
    selected = render_mode(mode)
    manifest = _manifest()
    workspace = manifest["workspace"]
    dz = 0.0 if table_z is None else float(table_z) - float(workspace["table_top_z"])
    table_center = list(workspace["table_collider_center_xyz"])
    table_center[2] += dz
    table = RigidObjectCfg(
        uid="table",
        body_type="static",
        init_pos=table_center,
        shape=CubeCfg(size=workspace["table_collider_size_xyz"]),
        visuals=[VisualElementCfg(representation=_mesh("booth_desk_top", mode=selected))],
        attrs=RigidBodyPhysicsCfg(
            material_props=RigidBodyMaterialCfg(**workspace["table_physics"])
        ),
    )
    frame_mesh = _mesh("booth_desk_frame", mode=selected)
    frame_mesh.collision = MeshCollisionCfg(approximation="triangle_mesh")
    frame = RigidObjectCfg(
        uid="booth_desk_frame",
        body_type="static",
        init_pos=[0.0, 0.0, dz],
        shape=frame_mesh,
    )
    entities = [table, frame]
    for filename, spec in manifest["assets"]["meshes"].items():
        name = Path(filename).stem
        if name in {"booth_desk_top", "booth_desk_frame", "booth_carpet_floor"}:
            continue
        if name == "booth_desk_accessories":
            position = (0.0, 0.0, dz)
        else:
            position = manifest["enclosure_offset_xyz"] if spec.get("enclosure") else (0, 0, 0)
        entities.append(
            VisualObjectCfg(uid=name, shape=_mesh(name, mode=selected), init_pos=position)
        )
    return entities


def floor(mode: str | None = None):
    return VisualObjectCfg(
        uid="booth_carpet_floor", shape=_mesh("booth_carpet_floor", mode=render_mode(mode))
    )


def lights(mode: str | None = None):
    selected = render_mode(mode)
    manifest = _manifest()
    lighting = manifest["lighting"]
    mode_spec = manifest["rendering"]["modes"][selected]
    scale = mode_spec["intensity_scale"]
    fixtures = [LightCfg(**spec) for spec in lighting[mode_spec["lights_key"]]]
    for fixture in fixtures:
        fixture.intensity *= scale
    if selected == "baked_fastrt" and "fastrt_lantern_uplight" in lighting:
        fixtures.append(LightCfg(**lighting["fastrt_lantern_uplight"]))
    return fixtures


def configure_lighting(sim, mode: str | None = None) -> None:
    """Configure studio environment lighting (ambient or HDRI probe) before ``sim.prepare()``."""
    spec = _manifest()["rendering"]["modes"][render_mode(mode)]
    if "hdri" in spec:
        hdr = (_ROOT / spec["hdri"]).resolve(strict=True)
        sim.set_indirect_lighting(str(hdr))
        sim.set_emission_light(intensity=float(spec["env_intensity"]))
    else:
        sim.set_emission_light(
            color=list(spec["ambient_color"]),
            intensity=float(spec["ambient_intensity"]),
        )


def _bind_lightmap(sim, stage, uid, gain, lightmap, *, parameters=None, textures=None):
    # VisualMaterialCfg has no emissive texture slot. DexSim resolves the maps
    # relative to material.json and binds the template to each mesh segment.
    directory = stage / uid
    directory.mkdir()
    maps = {}
    for slot, source in {**(textures or {}), "emissive": lightmap}.items():
        path = directory / (slot + source.suffix)
        path.symlink_to(source.resolve(strict=True))
        maps[slot] = path.name
    manifest = {
        "schema_version": 1,
        "renderer": "OFFLINERT",
        "parameters": {
            "base_color": [0.0, 0.0, 0.0, 1.0],
            "metallic": 0.0,
            "roughness": 1.0,
            **(parameters or {}),
            "emissive": [1.0, 1.0, 1.0],
            "emission_intensity": gain,
        },
        "textures": maps,
    }
    (directory / "material.json").write_text(json.dumps(manifest), encoding="utf-8")
    template = sim.get_env().load_material(str(directory), f"booth_{uid}")
    if template is None:
        raise RuntimeError(f"Cannot load OfflineRT lightmap for {uid}")
    instance = template.get_inst(f"booth_{uid}_inst")
    entity = sim.get_asset(uid)._entities[0]
    entity.set_material(instance)
    body = entity.get_render_body()
    if body is not None:
        for index in range(body.get_mesh_count()):
            body.set_material(index, instance)


def bind_materials(sim, stage_root: Path, *, mode: str | None = None) -> None:
    """Apply the lightmaps to the prepared, single-environment studio."""
    selected = render_mode(mode)
    if selected == "pbr":
        return
    rendering = _manifest()["rendering"]
    desk = {slot: _ROOT / path for slot, path in rendering["desk_textures"].items()}
    indirect = desk.pop("indirect_gi")
    stage = stage_root / "black_studio_booth"
    stage.mkdir()

    if selected == "baked_rt":
        for filename, spec in _manifest()["assets"]["meshes"].items():
            if "baked_lightmap" in spec:
                _bind_lightmap(
                    sim,
                    stage,
                    Path(filename).stem,
                    rendering["lightmap_gain"] * spec["baked_gain"],
                    _ROOT / spec["baked_lightmap"],
                )
        _bind_lightmap(
            sim,
            stage,
            "table",
            rendering["desk_gi_gain"],
            indirect,
            parameters={
                "base_color": [1.0, 1.0, 1.0, 1.0],
                "metallic": 0.04,
                "roughness": 0.42,
                "ior": 1.48,
                "clearcoat": 0.04,
                "clearcoat_roughness": 0.34,
                "specular_strength": 0.44,
            },
            textures=desk,
        )
        return

    # FastRT receives a combined albedo map. Moving objects still cast live shadows.
    base_weight, gi_weight = rendering["fastrt_desk_blend"]
    with Image.open(desk["base_color"]) as base, Image.open(indirect) as gi:
        grain = np.asarray(base.convert("RGB"), dtype=np.float32)
        lighting = np.asarray(
            gi.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32
        )
    fused = np.clip(grain * base_weight + lighting * gi_weight, 0, 255).astype(np.uint8)
    path = stage / "fused_desk_albedo.png"
    Image.fromarray(fused).save(path)
    material = sim.create_visual_material(_desk_material("fastrt_hybrid_desk_top", path))
    sim.get_asset("table").set_visual_material(material)

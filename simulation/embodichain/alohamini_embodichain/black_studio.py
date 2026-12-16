"""Assemble the packaged BlackStudioBooth in the robot's tabletop frame."""

import json
from functools import cache
from pathlib import Path

from embodichain.lab.sim.cfg import (
    LightCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    VisualElementCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.shapes import CubeCfg, MeshCfg, MeshCollisionCfg

_ROOT = Path(__file__).parent / "assets" / "black_studio_booth"


@cache
def _manifest():
    return json.loads((_ROOT / "scene_manifest.json").read_text(encoding="utf-8"))


def description():
    manifest = _manifest()
    return {"name": manifest["name"], "version": manifest["version"]}


def _mesh(name):
    manifest = _manifest()
    spec = manifest["assets"]["meshes"][f"{name}.obj"]
    properties = dict(manifest["materials"][spec["material"]])
    for field, path in properties.pop("textures", {}).items():
        properties[field] = str(_ROOT / path)
    return MeshCfg(
        fpath=str(_ROOT / spec["path"]),
        visual_material=VisualMaterialCfg(**properties),
    )


def furniture():
    """Give the desk one supporting surface and an open, collidable underframe."""
    manifest = _manifest()
    workspace = manifest["workspace"]
    table = RigidObjectCfg(
        uid="table",
        body_type="static",
        init_pos=workspace["table_collider_center_xyz"],
        shape=CubeCfg(size=workspace["table_collider_size_xyz"]),
        visuals=[VisualElementCfg(representation=_mesh("booth_desk_top"))],
        attrs=RigidBodyPhysicsCfg(
            material_props=RigidBodyMaterialCfg(**workspace["table_physics"])
        ),
    )
    frame_mesh = _mesh("booth_desk_frame")
    frame_mesh.collision = MeshCollisionCfg(approximation="triangle_mesh")
    frame = RigidObjectCfg(uid="booth_desk_frame", body_type="static", shape=frame_mesh)
    entities = [table, frame]
    for filename, spec in manifest["assets"]["meshes"].items():
        name = Path(filename).stem
        if name in {"booth_desk_top", "booth_desk_frame", "booth_carpet_floor"}:
            continue
        position = manifest["enclosure_offset_xyz"] if spec.get("enclosure") else (0, 0, 0)
        entities.append(VisualObjectCfg(uid=name, shape=_mesh(name), init_pos=position))
    return entities


def floor():
    return VisualObjectCfg(uid="booth_carpet_floor", shape=_mesh("booth_carpet_floor"))


def lights():
    lighting = _manifest()["lighting"]
    fixtures = [LightCfg(**spec) for spec in lighting["live_lights"]]
    for fixture in fixtures:
        fixture.intensity *= lighting["tangram_intensity_scale"]
    return fixtures

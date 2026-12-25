"""Prepare the tabletop kits from the original 3MF build instances."""

import errno
import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import trimesh

from alohamini.paths import WorkspacePaths
from alohamini.simulation.assets.provenance import file_sha256

# 3MF instance names and nominal printed bounding boxes (metres). The task
# layouts, jaw widths and slot clearances depend on these particular prints.
_PARTS = {
    "tangram": {
        "tangram": {
            "board": ("7", (0.235, 0.090, 0.016)),
            "circle": ("1", (0.066, 0.066, 0.057)),
            "pentagon": ("3", (0.0658, 0.0626, 0.057)),
            "square": ("5", (0.056, 0.056, 0.057)),
        }
    },
    "color-sort": {
        "basket": {"basket": ("1", (0.230, 0.150, 0.085))},
        "blocks": {
            "short_block": ("11", (0.045, 0.045, 0.045)),
            "long_block": ("3", (0.090, 0.045, 0.045)),
            "wedge": ("7", (0.0855, 0.0585, 0.045)),
            "cube": ("9", (0.045, 0.045, 0.045)),
            "small_wedge": ("23", (0.056745, 0.050214, 0.030)),
            "tile": ("19", (0.045, 0.045, 0.0225)),
            "disc": ("21", (0.045, 0.045, 0.0225)),
        },
    },
    "mug-tree": {
        "mug_tree": {"mug_tree": ("assembled", (0.150, 0.150, 0.312))},
        "mug": {"mug": ("mesh", (0.12215, 0.082, 0.0955))},
    },
}


def asset_root(asset_dir):
    if asset_dir is not None:
        return Path(asset_dir).expanduser().absolute()
    return WorkspacePaths().root / "simulation" / "embodichain" / "printed-assets"


@cache
def _load_cached_mesh(path: str, mtime_ns: int, size: int):
    return trimesh.load_mesh(path, process=False)


@dataclass(frozen=True)
class PrintKit:
    directory: Path
    source_hashes: dict[str, str]

    def path(self, name):
        return self.directory / f"{name}.obj"

    def mesh(self, name):
        path = self.path(name)
        stat = path.stat()
        return _load_cached_mesh(str(path), stat.st_mtime_ns, stat.st_size).copy()


def load_kit(asset_dir, task, *, required=()):
    directory = asset_root(asset_dir) / task
    manifest = directory / "kit.json"
    if not manifest.is_file():
        options = " ".join(f"--{source.replace('_', '-')} FILE.3mf" for source in _PARTS[task])
        raise ValueError(
            f"Missing {task} assets in {directory}. Run alohamini sim prepare-assets {options}"
            " with the original prints, or select their prepared --asset-dir."
        )
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("format") != "alohamini-print-kit-v1" or data.get("task") != task:
        raise ValueError(f"Unexpected print kit in {manifest}")
    kit = PrintKit(directory, data["source_sha256"])
    names = {name for parts in _PARTS[task].values() for name in parts}
    if task == "color-sort":
        names = {"basket", "short_block", "long_block", *required}
    for name in sorted(names):
        if not kit.path(name).is_file():
            raise FileNotFoundError(
                f"Incomplete {task} kit: {kit.path(name)}. "
                "Run alohamini sim prepare-assets with the original prints."
            )
    if task == "mug-tree" and not sorted((kit.directory / "mug_collision").glob("part_*.obj")):
        raise FileNotFoundError(
            f"Incomplete mug-tree kit: missing mug_collision/part_*.obj in {kit.directory}. "
            "Run alohamini sim prepare-assets --mug-tree ... --mug ... with the original prints."
        )
    return kit


def _export_parts(path, parts, directory):
    scene = trimesh.load_scene(path, file_type="3mf")
    scale = trimesh.units.unit_conversion(scene.units, "meters")
    for name, (node, expected) in parts.items():
        if node not in scene.graph.nodes_geometry:
            # Earlier subsets of this kit contain just the bars, cylinders and wedges.
            if name in ("cube", "small_wedge", "tile", "disc"):
                continue
            raise ValueError(f"{path.name} is missing the {name} print instance {node}")
        transform, geometry = scene.graph[node]
        mesh = scene.geometry[geometry].copy()
        mesh.apply_transform(transform)
        mesh.apply_scale(scale)
        if not np.allclose(mesh.extents, expected, atol=0.001, rtol=0):
            raise ValueError(
                f"{path.name}: unexpected printed dimensions for {name}: {mesh.extents}"
            )
        if name in ("wedge", "small_wedge"):
            # The print lies on one triangular end. Stand it on its long rectangular base.
            mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        mesh.apply_translation(np.r_[-mesh.bounds.mean(axis=0)[:2], -mesh.bounds[0, 2]])
        mesh.export(directory / f"{name}.obj", include_color=False, include_texture=False, digits=9)


def _load_3mf_object(archive, entry_name):
    xml_root = ET.fromstring(archive.read(entry_name))
    for elem in xml_root.iter():
        if "}" in elem.tag:
            elem.tag = elem.tag.split("}", 1)[1]
    verts = np.array(
        [
            [float(v.attrib["x"]), float(v.attrib["y"]), float(v.attrib["z"])]
            for v in xml_root.findall(".//vertex")
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [int(t.attrib["v1"]), int(t.attrib["v2"]), int(t.attrib["v3"])]
            for t in xml_root.findall(".//triangle")
        ],
        dtype=np.int32,
    )
    return verts, tris


def _export_mug_tree_kit(tree_path: Path, mug_path: Path, directory: Path):
    import coacd

    with ZipFile(tree_path, "r") as archive:
        base_v, base_t = _load_3mf_object(archive, "3D/Objects/object_1.model")
        branch_v, branch_t = _load_3mf_object(archive, "3D/Objects/object_2.model")
        pole_v, pole_t = _load_3mf_object(archive, "3D/Objects/object_8.model")
    # CAD assembly sockets (millimetres) for the physical 6-peg mug tree print.
    base_pos = base_v + np.array([0.0, 0.0, 11.0])
    pole_pos = pole_v + np.array([0.0, 0.0, 157.0])
    branch_root = branch_v + np.array([21.650635123252869, 0.0, 12.5])
    sockets = (
        (0.0, 102.0),
        (180.0, 112.0),
        (-90.0, 182.0),
        (90.0, 192.0),
        (0.0, 262.0),
        (180.0, 272.0),
    )
    parts = [
        trimesh.Trimesh(vertices=base_pos / 1000.0, faces=base_t, process=True),
        trimesh.Trimesh(vertices=pole_pos / 1000.0, faces=pole_t, process=True),
    ]
    for yaw_deg, z_mm in sockets:
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        bv = (branch_root @ rot.T + np.array([0.0, 0.0, z_mm])) / 1000.0
        parts.append(trimesh.Trimesh(vertices=bv, faces=branch_t, process=True))
    for part in parts:
        trimesh.repair.fix_normals(part)
    tree_mesh = trimesh.util.concatenate(parts)
    tree_mesh.apply_translation([0.0, 0.0, -float(tree_mesh.bounds[0, 2])])
    expected_tree = _PARTS["mug-tree"]["mug_tree"]["mug_tree"][1]
    if not np.allclose(tree_mesh.extents, expected_tree, atol=0.002, rtol=0):
        raise ValueError(
            f"{tree_path.name}: unexpected mug tree dimensions: {tree_mesh.extents.tolist()}"
        )
    tree_mesh.export(
        directory / "mug_tree.obj", include_color=False, include_texture=False, digits=9
    )

    mug_mesh = trimesh.load_mesh(mug_path, process=True)
    if mug_mesh.extents.max() > 1.0:
        mug_mesh.apply_scale(0.001)
    mug_mesh.apply_translation([0.0, 0.0, -float(mug_mesh.bounds[0, 2])])
    trimesh.repair.fix_normals(mug_mesh)
    expected_mug = _PARTS["mug-tree"]["mug"]["mug"][1]
    if not np.allclose(mug_mesh.extents, expected_mug, atol=0.002, rtol=0):
        raise ValueError(f"{mug_path.name}: unexpected mug dimensions: {mug_mesh.extents.tolist()}")
    mug_mesh.export(directory / "mug.obj", include_color=False, include_texture=False, digits=6)

    hulls = coacd.run_coacd(
        coacd.Mesh(mug_mesh.vertices, mug_mesh.faces),
        threshold=0.04,
        max_convex_hull=24,
        max_ch_vertex=64,
        preprocess_mode="auto",
        resolution=2000,
    )
    col_dir = directory / "mug_collision"
    col_dir.mkdir(exist_ok=True)
    for idx, (vs, fs) in enumerate(hulls):
        trimesh.Trimesh(vertices=vs, faces=fs, process=True).export(
            col_dir / f"part_{idx:02d}.obj", include_color=False, include_texture=False, digits=6
        )


def _prepare_kit(root, task, sources):
    hashes = {key: file_sha256(path) for key, path in sources.items()}
    target = root / task
    if not target.exists():
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".prepare-", dir=root) as temp:
            staging = Path(temp) / task
            staging.mkdir()
            if task == "mug-tree":
                _export_mug_tree_kit(sources["mug_tree"], sources["mug"], staging)
            else:
                for key, path in sources.items():
                    _export_parts(path, _PARTS[task][key], staging)
            manifest = {"format": "alohamini-print-kit-v1", "task": task, "source_sha256": hashes}
            (staging / "kit.json").write_text(json.dumps(manifest, indent=2) + "\n")
            try:
                staging.rename(target)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
    kit = load_kit(root, task)
    if kit.source_hashes != hashes:
        raise FileExistsError(f"A different {task} kit exists at {target}. Use a new --asset-dir.")
    if task == "color-sort":
        missing = {
            k: spec for k, spec in _PARTS[task]["blocks"].items() if not kit.path(k).exists()
        }
        if missing:
            # Only extend matching kits, preserving all existing meshes and recordings.
            with TemporaryDirectory(prefix=".prepare-", dir=root) as temp:
                _export_parts(sources["blocks"], missing, Path(temp))
                for mesh in Path(temp).glob("*.obj"):
                    try:
                        kit.path(mesh.stem).hardlink_to(mesh)
                    except FileExistsError:
                        pass
    return str(target)


def prepare_assets(
    asset_dir=None, *, tangram=None, blocks=None, basket=None, mug_tree=None, mug=None
):
    if bool(blocks) != bool(basket):
        raise ValueError("Supply both --blocks and --basket to prepare the color-sort kit.")
    if bool(mug_tree) != bool(mug):
        raise ValueError("Supply both --mug-tree and --mug to prepare the mug-tree kit.")
    if not (tangram or blocks or mug_tree):
        raise ValueError(
            "Supply --tangram, the --blocks/--basket pair, and/or the --mug-tree/--mug pair."
        )
    root = asset_root(asset_dir)
    result = {}
    if tangram:
        result["tangram"] = _prepare_kit(root, "tangram", {"tangram": Path(tangram).expanduser()})
    if blocks:
        sources = {"blocks": Path(blocks).expanduser(), "basket": Path(basket).expanduser()}
        result["color-sort"] = _prepare_kit(root, "color-sort", sources)
    if mug_tree:
        sources = {"mug_tree": Path(mug_tree).expanduser(), "mug": Path(mug).expanduser()}
        result["mug-tree"] = _prepare_kit(root, "mug-tree", sources)
    return result

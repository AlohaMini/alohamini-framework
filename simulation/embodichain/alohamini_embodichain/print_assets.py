"""Prepare the tabletop kits from the original 3MF build instances."""

import errno
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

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
        options = " ".join(f"--{source} FILE.3mf" for source in _PARTS[task])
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


def _prepare_kit(root, task, sources):
    hashes = {key: file_sha256(path) for key, path in sources.items()}
    target = root / task
    if not target.exists():
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".prepare-", dir=root) as temp:
            staging = Path(temp) / task
            staging.mkdir()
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


def prepare_assets(asset_dir=None, *, tangram=None, blocks=None, basket=None):
    if bool(blocks) != bool(basket):
        raise ValueError("Supply both --blocks and --basket to prepare the color-sort kit.")
    if not (tangram or blocks):
        raise ValueError("Supply --tangram and/or the --blocks and --basket pair.")
    root = asset_root(asset_dir)
    result = {}
    if tangram:
        result["tangram"] = _prepare_kit(root, "tangram", {"tangram": Path(tangram).expanduser()})
    if blocks:
        sources = {"blocks": Path(blocks).expanduser(), "basket": Path(basket).expanduser()}
        result["color-sort"] = _prepare_kit(root, "color-sort", sources)
    return result

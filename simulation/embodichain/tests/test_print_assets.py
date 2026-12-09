from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest
import trimesh
from alohamini_embodichain.print_assets import load_kit, prepare_assets


def _print_file(path, parts):
    """Build instances have a 2x print scale and a nonzero print-bed origin."""
    model = ET.Element("model", unit="millimeter")
    resources = ET.SubElement(model, "resources")
    build = ET.SubElement(model, "build")
    for node, dimensions in parts.items():
        shape = trimesh.creation.box(extents=np.array(dimensions) / 2)
        mesh = ET.SubElement(ET.SubElement(resources, "object", id=node), "mesh")
        vertices = ET.SubElement(mesh, "vertices")
        for x, y, z in shape.vertices:
            ET.SubElement(vertices, "vertex", x=str(x), y=str(y), z=str(z))
        triangles = ET.SubElement(mesh, "triangles")
        for a, b, c in shape.faces:
            ET.SubElement(triangles, "triangle", v1=str(a), v2=str(b), v3=str(c))
        ET.SubElement(build, "item", objectid=node, transform="2 0 0 0 2 0 0 0 2 100 200 30")
    with ZipFile(path, "w") as archive:
        archive.writestr("3D/3dmodel.model", ET.tostring(model))


def test_prepared_kit_uses_printed_dimensions_and_can_be_reused(tmp_path):
    source, output = tmp_path / "board.3mf", tmp_path / "assets"
    _print_file(
        source, {"7": (235, 90, 16), "1": (66, 66, 57), "3": (65.8, 62.6, 57), "5": (56, 56, 57)}
    )
    prepare_assets(output, tangram=source)
    kit = load_kit(output, "tangram")
    np.testing.assert_allclose(
        kit.mesh("board").bounds, [[-0.1175, -0.045, 0], [0.1175, 0.045, 0.016]]
    )
    first = kit.path("board").stat().st_mtime_ns
    prepare_assets(output, tangram=source)
    assert kit.path("board").stat().st_mtime_ns == first
    with ZipFile(source, "a") as archive:
        archive.writestr("Metadata/revision.txt", "2")
    with pytest.raises(FileExistsError, match="different tangram kit"):
        prepare_assets(output, tangram=source)


def test_incomplete_prints_do_not_leave_a_partial_kit(tmp_path):
    source, output = tmp_path / "board.3mf", tmp_path / "assets"
    _print_file(source, {"7": (235, 90, 16)})
    with pytest.raises(ValueError, match="missing the circle"):
        prepare_assets(output, tangram=source)
    assert not (output / "tangram").exists()

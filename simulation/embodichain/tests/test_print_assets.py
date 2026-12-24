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


def test_sort_kit_adds_upright_wedge_only_from_matching_prints(tmp_path):
    from alohamini_embodichain.cli import main

    blocks, basket = tmp_path / "blocks.3mf", tmp_path / "basket.3mf"
    _print_file(
        blocks,
        {
            "11": (45, 45, 45),
            "3": (90, 45, 45),
            "7": (85.5, 58.5, 45),
            "9": (45, 45, 45),
            "23": (56.745, 50.214, 30),
            "19": (45, 45, 22.5),
            "21": (45, 45, 22.5),
        },
    )
    _print_file(basket, {"1": (230, 150, 85)})
    assert (
        main(
            [
                "prepare-assets",
                "--blocks",
                str(blocks),
                "--basket",
                str(basket),
                "--asset-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    kit = load_kit(tmp_path, "color-sort", required={"wedge"})
    np.testing.assert_allclose(
        kit.mesh("wedge").bounds, [[-0.04275, -0.0225, 0], [0.04275, 0.0225, 0.0585]]
    )
    np.testing.assert_allclose(kit.mesh("small_wedge").extents, [0.056745, 0.03, 0.050214])
    for part in ("tile", "disc", "cube"):
        assert kit.mesh(part).bounds[0, 2] == pytest.approx(0)
    kit.path("disc").unlink()
    with pytest.raises(FileNotFoundError, match="disc.obj"):
        load_kit(tmp_path, "color-sort", required={"disc"})
    # Kits prepared for the two-piece task have no wedge.
    previous = kit.path("wedge").read_bytes()
    kit.path("wedge").unlink()
    assert load_kit(tmp_path, "color-sort") == kit
    with pytest.raises(FileNotFoundError, match="prepare-assets"):
        load_kit(tmp_path, "color-sort", required={"wedge"})
    other = tmp_path / "other.3mf"
    _print_file(other, {"11": (45, 45, 45)})
    with pytest.raises(FileExistsError, match="different color-sort kit"):
        prepare_assets(tmp_path, blocks=other, basket=basket)
    assert not kit.path("wedge").exists()
    original = kit.path("long_block").stat().st_mtime_ns
    prepare_assets(tmp_path, blocks=blocks, basket=basket)
    assert kit.path("disc").is_file()
    assert kit.path("wedge").read_bytes() == previous
    assert kit.path("long_block").stat().st_mtime_ns == original

import csv
import json
from contextlib import nullcontext
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import torch
from alohamini_embodichain.collection import collect
from alohamini_embodichain.runtime import MODEL, _import_urdf
from alohamini_embodichain.scene import tabletop
from alohamini_embodichain.validation import read_trace

from alohamini.learning.lerobot import LeRobotSource
from alohamini.model import get_robot_model


def test_native_import_resolves_every_original_visual_and_collision_mesh(tmp_path):
    model = get_robot_model(MODEL)
    path, joints = _import_urdf(model, tmp_path)
    source = model.description_source_path("collision")
    original = model.description_tree("collision")
    imported = ET.parse(path).getroot()
    for before, after in zip(original.iter("mesh"), imported.iter("mesh"), strict=True):
        new_path = after.attrib["filename"]
        assert not new_path.startswith(("/", ".."))
        assert (path.parent / new_path).samefile(source.parent / before.attrib["filename"])
        after.set("filename", before.attrib["filename"])
    assert ET.tostring(original) == ET.tostring(imported)
    assert "right_gripper" in joints


def test_generated_layout_replays_by_seed_and_ordinal():
    scene = tabletop(42, 1)
    assert scene.description() == tabletop(42, 1).description()
    assert scene.block_xy != tabletop(42, 0).block_xy
    block = next(c for c in scene.entities if c.uid == "block")
    np.testing.assert_allclose(block.init_pos[:2], scene.block_xy)
    np.testing.assert_allclose(np.subtract(scene.goal_xy, scene.block_xy), [0.0, -0.10])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native RGB capture uses CUDA")
def test_push_collection_reads_back_with_the_platform_reader(tmp_path):
    root = tmp_path / "push"
    collect(root, "push", 42, 0, 1)
    meta = json.loads((root / "meta/simulation.json").read_text())
    episode = meta["episodes"][0]
    assert episode["success"] and episode["block_travel_xy_m"] >= 0.07
    assert meta["frame"] == "pre_action"
    info = json.loads((root / "meta/info.json").read_text())
    source = LeRobotSource(root, info, allow_unannotated=True)
    rows, _, _ = source.read_episode(0, ["observation.state", "action", "timestamp", "task"])
    assert len(rows) == episode["frames"]
    names = info["features"]["action"]["names"]
    assert names == info["features"]["observation.state"]["names"]
    lift = names.index("vertical_move")
    assert info["features"]["action"]["units"][lift] == "m"
    assert rows[0]["action"][lift] == pytest.approx(0.20)
    np.testing.assert_allclose([r["timestamp"] for r in rows], np.arange(len(rows)) / meta["fps"])
    camera = "observation.images.workspace"
    first = source.image(rows[0][camera], "workspace")
    middle = source.image(rows[len(rows) // 2][camera], "workspace")
    assert first.shape == (240, 320, 3) and first.dtype == np.uint8
    assert np.mean(np.abs(first.astype(float) - middle)) > 1
    with pytest.raises(FileExistsError):
        collect(root, "push", 42, 0, 1)


def test_trace_rejects_discontinuous_or_faulted_feedback(tmp_path):
    path = tmp_path / "trace.csv"

    def write(rows):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "phase",
                    "elapsed_s",
                    "frame_fault",
                    "right_wrist_roll.target_rad",
                    "right_wrist_roll.actual_rad",
                ]
            )
            writer.writerows(rows)

    start = ["sweep", 3, 0, 0.1, 0.08]
    end = ["sweep", 3.02, 0, 0.24, 0.11]
    write([start, end])
    trace = read_trace(path, "sweep")
    np.testing.assert_allclose(trace.time, [0, 0.02])
    np.testing.assert_allclose(trace.target[:, 0], [0.1, 0.24])
    write([start, ["rest", 3.01, 0, 0, 0], end])
    with pytest.raises(ValueError, match="multiple intervals"):
        read_trace(path, "sweep")
    write([start, ["sweep", 3.02, 1, 0.24, 0.11]])
    with pytest.raises(ValueError, match="Faulted feedback"):
        read_trace(path, "sweep")


def test_failed_episode_is_not_published(tmp_path, monkeypatch):
    from alohamini_embodichain import collection

    monkeypatch.setattr(collection, "open_world", lambda *args, **kwargs: nullcontext(None))
    monkeypatch.setattr(collection, "rollout", lambda *args, **kwargs: {"success": False})
    root = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="failed its task check"):
        collect(root, "push", 0, 0, 1)
    assert list(tmp_path.iterdir()) == []


def test_trace_does_not_apply_a_later_target_before_its_timestamp(tmp_path, monkeypatch):
    from alohamini_embodichain import validation

    from alohamini.calibration.joint_space import StandardJointSpace

    path = tmp_path / "pulse.csv"
    path.write_text(
        "phase,elapsed_s,frame_fault,right_wrist_roll.target_rad,right_wrist_roll.actual_rad\n"
        "pulse,0.000,0,0,0\npulse,0.007,0,0.5,0\npulse,0.020,0,0.5,0.5\n"
    )

    # A perfect position drive changes at the end of a physics tick. At 7 ms
    # the new target has just arrived and cannot have affected feedback yet.
    class Drive:
        names = ("right_wrist_roll",)
        space = StandardJointSpace.from_model(MODEL)

        def __init__(self):
            self.position = np.zeros(1)
            self.sim = SimpleNamespace(update=self.update)

        def joints(self):
            return self.position.copy()

        def command(self, target):
            self.target = target.copy()

        def update(self, **kwargs):
            self.position = self.target

    monkeypatch.setattr(validation, "open_world", lambda **kwargs: nullcontext(Drive()))
    report = validation.compare_trace(path, "pulse")
    assert report["joints"]["right_wrist_roll"]["max_abs_deg"] == pytest.approx(0)

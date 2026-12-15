import json

import pytest
import torch

from alohamini.datasets.lerobotv3 import export_lerobot
from alohamini.datasets.record import StateSelection
from alohamini.learning.data import AlohaMiniDataset
from alohamini.learning.statistics import sample_arguments
from alohamini.policies.registry import algorithm
from tests.training.test_native_learning import recording as recording


def test_state_selection_uses_platform_metadata_and_preserves_legacy_configs(recording, tmp_path):
    root = tmp_path / "v3"
    export_lerobot(recording, root)
    recipe = algorithm("evo1")
    cfg = {"dataset": str(root), "train_episodes": [0], "image_size": [32, 32]}

    def fields(**settings):
        args, _, _ = sample_arguments({**cfg, **settings}, recipe, {})
        return args["state"]

    assert fields() == fields(state="auto") == fields(state="recorded") == StateSelection.DEFAULT
    assert fields(state="joint_position") == "joint_position"
    automatic = AlohaMiniDataset(root, episodes=[0], state="auto")
    legacy = AlohaMiniDataset(root, episodes=[0], state="recorded")
    assert automatic.state == legacy.state == StateSelection.DEFAULT
    assert automatic.selection.units == legacy.selection.units
    assert automatic.selection.units[-1] == "mm"
    torch.testing.assert_close(automatic[0]["observation.state"], legacy[0]["observation.state"])

    visual = tmp_path / "visual"
    export_lerobot(root, visual, vision_only=True)
    assert fields(dataset=str(visual)) == "none"
    with pytest.raises(ValueError, match="requires observation.state"):
        fields(dataset=str(visual), state="recorded")


def test_original_v3_opt_in_preserves_windows_and_missing_provenance(recording, tmp_path):
    root = tmp_path / "v3"
    export_lerobot(recording, root)
    args = dict(episodes=[0, 1], state="none", chunk_size=3, image_size=(32, 32))
    native = AlohaMiniDataset(root, **args)
    (root / "meta/alohamini.json").unlink()
    for sidecar in (root / "meta/safety").glob("*.jsonl"):
        sidecar.unlink()
    with pytest.raises(ValueError, match="allow_unannotated"):
        AlohaMiniDataset(root, **args)
    original = AlohaMiniDataset(root, allow_unannotated=True, **args)
    assert "robot_metadata" not in original.info
    assert original.info["training_only"]["calibration"] == "unavailable"
    assert original.records == [{}] * len(original.rows)
    assert native.locations == original.locations
    assert native.statistics() == original.statistics()
    for i in range(len(native)):
        for key in native[i]:
            torch.testing.assert_close(native[i][key], original[i][key], rtol=0, atol=0)
    assert not (root / "meta/alohamini.json").exists()
    args, _, _ = sample_arguments({"dataset": str(root)}, algorithm("act"), {})
    assert args["state"] == "recorded"
    recorded = AlohaMiniDataset(root, episodes=[0], state="recorded", allow_unannotated=True)
    torch.testing.assert_close(
        recorded[0]["observation.state"], torch.tensor(recorded.rows[0]["observation.state"])
    )
    assert set(recorded.selection.units) == {"recorded (unit unverified)"}


@pytest.mark.parametrize("allow_unannotated", [False, True])
def test_annotated_export_rejects_missing_safety_or_wrong_axis(
    recording, tmp_path, allow_unannotated
):
    root = tmp_path / "v3"
    export_lerobot(recording, root)
    safety = root / "meta/safety/episode_000000.jsonl"
    saved = safety.read_bytes()
    safety.unlink()
    with pytest.raises(ValueError, match="sidecar"):
        AlohaMiniDataset(root, episodes=[0], state="none", allow_unannotated=allow_unannotated)
    safety.write_bytes(saved)
    metadata = root / "meta/alohamini.json"
    content = json.loads(metadata.read_text())
    content["source_info"]["features"]["action"]["names"][0] = "wrong_axis"
    metadata.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="coordinates"):
        AlohaMiniDataset(root, episodes=[0], state="none", allow_unannotated=allow_unannotated)

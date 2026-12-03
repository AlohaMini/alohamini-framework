"""Regression coverage for the LingBot-Map 2.0 pipeline adapter."""

import numpy as np
import pytest
from video2sim.cli import DEFAULTS, build_cmd, sentinel
from video2sim.lingbot_map2_infer import MAP2_FRAMES, MAP2_PREDICTIONS, normalize_predictions


def test_map2_prediction_conversion():
    pytest.importorskip("torch")
    c2w = np.array([[[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]]], dtype=np.float32)
    depth = np.arange(1, 7, dtype=np.float32).reshape(1, 2, 3)
    confidence = depth[..., None] + 1
    intrinsics = np.array([[[10, 0, 1.5], [0, 10, 1], [0, 0, 1]]], dtype=np.float32)

    converted = normalize_predictions(
        {"poses_c2w": c2w, "intrinsics": intrinsics, "depth": depth, "depth_conf": confidence},
        frame_count=1,
        height=2,
        width=3,
    )

    np.testing.assert_array_equal(converted["depth"].numpy(), depth[..., None])
    np.testing.assert_array_equal(converted["depth_conf"].numpy(), confidence[..., 0])
    np.testing.assert_array_equal(converted["intrinsic"].numpy(), intrinsics)
    world_point = np.array([2, 4, 4, 1], dtype=np.float32)
    np.testing.assert_allclose(converted["extrinsic"][0].numpy() @ world_point, [1, 0, 0])


@pytest.mark.parametrize(
    ("stage", "option", "path"),
    [
        ("fuse", "--frames_glob", MAP2_FRAMES / "f_*.jpg"),
        ("to_colmap", "--frames_dir", MAP2_FRAMES),
        ("train", "--frames-dir", MAP2_FRAMES),
        ("refine", "--pred", MAP2_PREDICTIONS),
    ],
)
def test_map2_routes_paired_rgb_and_predictions(tmp_path, stage, option, path):
    legacy = build_cmd(stage, DEFAULTS, tmp_path, None, force=False, gui=False)
    map2 = build_cmd(stage, {**DEFAULTS, "lingbot_backend": "v2"}, tmp_path, None, force=False, gui=False)
    assert option not in legacy
    assert map2[map2.index(option) + 1] == str(tmp_path / path)


def test_map2_resume_checks_its_own_outputs(tmp_path):
    predictions = tmp_path / MAP2_PREDICTIONS
    predictions.parent.mkdir(parents=True)
    predictions.touch()
    assert not sentinel("lingbot_infer", tmp_path, "v2")[0]

    rgb = tmp_path / MAP2_FRAMES
    rgb.mkdir()
    (rgb / "f_000001.jpg").touch()
    assert sentinel("lingbot_infer", tmp_path, "v2")[0]
    assert not sentinel("lingbot_infer", tmp_path)[0]

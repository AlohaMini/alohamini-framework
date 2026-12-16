"""Regression coverage for the LingBot-Map 2.0 pipeline adapter."""

import numpy as np
import pytest
from video2sim.cli import DEFAULTS, build_cmd
from video2sim.lingbot_map2_infer import MAP2_FRAMES, MAP2_PREDICTIONS, normalize_predictions


def test_map2_prediction_conversion():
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
    legacy = build_cmd(
        stage, {**DEFAULTS, "lingbot_backend": "v1"}, tmp_path, None, force=False, gui=False
    )
    map2 = build_cmd(
        stage, {**DEFAULTS, "lingbot_backend": "v2"}, tmp_path, None, force=False, gui=False
    )
    assert option not in legacy
    assert map2[map2.index(option) + 1] == str(tmp_path / path)


@pytest.mark.parametrize(
    ("orientation", "size", "expected_size"),
    [
        (None, {"width": 16, "height": 32}, (16, 32)),
        ("portrait", {}, (16, 32)),
        ("landscape", {"width": 16, "height": 48}, (48, 16)),
    ],
)
def test_stream_pairs_initial_batch_and_transient_frames(
    tmp_path, monkeypatch, orientation, size, expected_size
):
    import sys
    from types import ModuleType, SimpleNamespace

    import torch
    import yaml
    from PIL import Image
    from video2sim import cli, lingbot_map2_infer

    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(1, 6):
        Image.new("RGB", (4, 4), (i * 40, 0, 0)).save(frames / f"f_{i:04d}.jpg")
    seen = []
    spec = SimpleNamespace(scale_frames=2, max_frames=4, width=32, height=16)

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def online(self, image, *, persistent):
            seen.append(persistent)
            end = len(seen)
            if end == 1:
                return None
            ids = np.arange(1 if end == 2 else end, end + 1, dtype=np.float32)
            h, w = image.shape[-2:]
            return {
                "depth": np.tile(ids[:, None, None], (1, h, w)),
                "depth_conf": np.ones((len(ids), h, w)),
                "intrinsics": np.tile(np.eye(3), (len(ids), 1, 1)),
                "poses_c2w": np.tile(np.eye(4), (len(ids), 1, 1)),
            }

    def prepare(path):
        a = np.array(Image.open(path).convert("RGB").resize(expected_size))
        return torch.from_numpy(a).permute(2, 0, 1)[None, None].float() / 255

    def load_model(*args, width, height, **kwargs):
        w = spec.width if width is None else width
        h = spec.height if height is None else height
        assert (w, h) == expected_size
        return SimpleNamespace(
            width=w, height=h, prepare=prepare, create_stream=lambda **kw: Stream()
        )

    module = ModuleType("lingbot_map2")
    module.load_model = load_model
    monkeypatch.setitem(sys.modules, "lingbot_map2", module)
    monkeypatch.setitem(
        sys.modules,
        "lingbot_map2.utils.checkpoint",
        SimpleNamespace(
            CheckpointConfig=SimpleNamespace(read=lambda _: spec),
            checkpoint_paths=lambda checkpoint, config: (checkpoint, config),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "lingbot_map2.utils.load_fn",
        SimpleNamespace(uniform_keyframe_ids=lambda *args, **kwargs: [0, 1, 3]),
    )
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"test")
    (tmp_path / "config.json").write_text("{}")
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump({"stage_args": {"lingbot_infer": size}}))
    stage = "lingbot_infer"
    args = [
        "run",
        "--workdir",
        str(tmp_path),
        "--lingbot-model",
        str(weights),
        "--config",
        str(config),
        "--from",
        stage,
        "--until",
        stage,
    ]
    if orientation is not None:
        args.extend(["--orientation", orientation])
    monkeypatch.setattr(cli, "run_stage", lambda name, cmd: lingbot_map2_infer.main(cmd[3:]))
    assert cli.main(args) == 0
    assert seen == [True, True, False, True, False]
    batch = torch.load(tmp_path / MAP2_PREDICTIONS, weights_only=True)["predictions"]
    np.testing.assert_array_equal(batch["depth"][:, 0, 0, 0], [1, 2, 3, 4, 5])
    assert tuple(batch["depth"].shape[1:3]) == tuple(reversed(expected_size))
    for i, path in enumerate(sorted((tmp_path / MAP2_FRAMES).glob("*.jpg")), 1):
        with Image.open(path) as image:
            assert image.size == expected_size
            assert abs(image.getpixel((0, 0))[0] - i * 40) <= 2

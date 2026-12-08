import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from alohamini.policies.dpc_wam import modeling
from alohamini.policies.dpc_wam._vendor import encoder
from alohamini.policies.dpc_wam._vendor.dpc import DPCModel
from alohamini.policies.dpc_wam._vendor.lang_cache import write_lang_cache
from alohamini.policies.dpc_wam.configuration import DPCConfig


def test_compact_wam_training_and_causal_sampling(tmp_path, monkeypatch):
    class TinyVision(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 32, 8, 8)
            self.blocks = nn.ModuleList([nn.Identity()])

        def get_intermediate_layers(self, x, n, norm):
            return [self.conv(x).flatten(2).transpose(1, 2)]

    monkeypatch.setattr(encoder, "_load_backbone", lambda *args, **kwargs: (TinyVision(), 32, 8))

    def compact(config):
        cfg = json.loads(Path(modeling.__file__).with_name("wam_660k.json").read_text())
        enc = cfg.pop("encoder")
        enc.update(image_size=32, feature_layers=[1])
        cfg.update(
            dim=64,
            n_heads=2,
            n_layers=1,
            ffn_mult=2,
            z_head_width=64,
            skip_cond_width=64,
            t_emb_dim=32,
            wan_freq_dim=32,
            use_fa4=False,
            far_goal_prob=0.0,
        )
        return DPCModel(encoder=encoder.DPCEncoder(**enc), **cfg)

    monkeypatch.setattr(modeling, "build_core", compact)
    key = "observation.images.forward"
    layout = {name: dict(slots=[0, 1, 9]) for name in ("action", "observation.state")}
    cfg = DPCConfig(
        input_features={
            key: dict(type="VISUAL", shape=[3, 32, 32]),
            "observation.state": dict(type="STATE", shape=[3]),
        },
        output_features={"action": dict(type="ACTION", shape=[3])},
        u80_layout=layout,
        assets_path=str(tmp_path),
        chunk_size=3,
        n_action_steps=2,
        num_inference_steps=2,
    )
    tokens = np.ones((2, 4096), np.float16)
    write_lang_cache(
        tmp_path,
        keys=["pick"],
        tokens=[tokens],
        pooled=tokens[:1],
        model="google/umt5-xxl",
        max_tokens=128,
    )
    model = modeling.DPCPolicy(cfg)
    batch = {
        key: torch.rand(1, 17, 3, 32, 32),
        "observation.state": torch.randn(1, 3),
        "action": torch.randn(1, 64, 3),
        "action_is_pad": torch.zeros(1, 64, dtype=torch.bool),
        "task": ["pick"],
    }
    loss, metrics = model(batch)
    assert torch.isfinite(loss) and all(torch.isfinite(m) for m in metrics.values())
    loss.backward()
    assert model.core.encoder.backbone.conv.weight.grad is not None
    assert model.target_encoder.backbone.conv.weight.grad is None
    with torch.no_grad():
        model.core.encoder.backbone.conv.weight.add_(1)
    model.update()
    model.eval()
    torch.manual_seed(912)
    pred = model.predict_action_chunk(batch)
    batch[key] = batch[key][:, 0]
    torch.manual_seed(912)
    torch.testing.assert_close(pred, model.predict_action_chunk(batch))
    assert pred.shape == (1, 3, 3) and torch.isfinite(pred).all()
    from dataclasses import asdict

    from alohamini.policies.registry import algorithm

    component = algorithm("dpc_wam")
    path = tmp_path / "checkpoint"
    path.mkdir()
    component.save(path, model, {"config": asdict(cfg)})
    options = component.checkpoint_options(path, asdict(cfg), "cpu", None, "checkpoint")
    restored = component.build(options).eval()
    component.load(path, restored)
    torch.manual_seed(912)
    torch.testing.assert_close(pred, restored.predict_action_chunk(batch))


def test_calibrated_u80_layout_and_quantile_overrides():
    from alohamini.datasets.field_transforms import FieldTransforms
    from alohamini.policies.dpc_wam.adapter import field_layout
    from tests.policies.test_openwam_semantic import geometry

    fields = FieldTransforms(
        dict(
            state_representation="tcp",
            action_representation="tcp_delta",
            rotation_representation="rotation_6d_columns",
            kinematic_fields=geometry(),
        )
    )
    absolute = fields.geometry.feature()
    features = {"action": fields.relative.feature(absolute), "observation.state": absolute}
    layout = field_layout(fields, features)
    action = layout["action"]

    def slot(stream, name):
        return stream["slots"][stream["names"].index(name)]

    assert slot(action, "delta.left.x") == 0 and slot(action, "left.gripper") == 9
    assert slot(action, "lift_axis.height_mm") == 71
    assert slot(layout["observation.state"], "lift_axis.height_mm") is None
    assert action["bounds"][str(action["names"].index("delta.left.r00"))] == [-1, 1]

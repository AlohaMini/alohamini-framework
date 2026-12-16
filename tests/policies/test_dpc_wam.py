import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from alohamini.policies.dpc_wam import modeling
from alohamini.policies.dpc_wam._vendor import encoder
from alohamini.policies.dpc_wam._vendor.dpc import DPCModel
from alohamini.policies.dpc_wam._vendor.lang_cache import write_lang_cache
from alohamini.policies.dpc_wam.configuration import DPCConfig


def tiny_options(tmp_path, monkeypatch, task):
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
    tokens = np.ones((2, 4096), np.float16)
    write_lang_cache(
        tmp_path,
        keys=[task],
        tokens=[tokens],
        pooled=tokens[:1],
        model="google/umt5-xxl",
        max_tokens=128,
    )
    return dict(assets_path=str(tmp_path), chunk_size=3, n_action_steps=2, num_inference_steps=2)


def compact_policy_batch(tmp_path, monkeypatch):
    options = tiny_options(tmp_path, monkeypatch, "pick")
    key = "observation.images.forward"
    layout = {name: dict(slots=[0, 1, 9]) for name in ("action", "observation.state")}
    cfg = DPCConfig(
        input_features={
            key: dict(type="VISUAL", shape=[3, 32, 32]),
            "observation.state": dict(type="STATE", shape=[3]),
        },
        output_features={"action": dict(type="ACTION", shape=[3])},
        u80_layout=layout,
        **options,
    )
    model = modeling.DPCPolicy(cfg)
    batch = {
        key: torch.rand(1, 17, 3, 32, 32),
        "observation.state": torch.randn(1, 3),
        "action": torch.randn(1, 64, 3),
        "action_is_pad": torch.zeros(1, 64, dtype=torch.bool),
        "task": ["pick"],
    }
    return model, batch


def test_compact_wam_training_and_causal_sampling(tmp_path, monkeypatch):
    model, batch = compact_policy_batch(tmp_path, monkeypatch)
    key = "observation.images.forward"
    cfg = model.config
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


def check_native_dataset_checkpoint(tmp_path, monkeypatch):
    from alohamini.learning.data import AlohaMiniDataset
    from alohamini.learning.data_fields import prepare_fields
    from alohamini.learning.policy import NativePolicy, make_processor, save_checkpoint
    from alohamini.learning.statistics import sample_arguments
    from alohamini.policies.registry import algorithm
    from tests.policies.test_openwam_semantic import kinematic_v3
    from tests.training.test_native_learning import recording

    recorded = recording.__wrapped__(tmp_path / "long-clips", frames=65)
    root, specification = kinematic_v3(recorded, tmp_path)
    component = algorithm("dpc_wam")
    options = tiny_options(tmp_path / "language", monkeypatch, "test")
    cfg = component.apply_preset(dict(
        dataset=str(root), allow_unannotated=True, image_size=[32, 32],
        train_episodes=[0], val_episodes=[1],
    ))
    args, train, _ = sample_arguments(cfg, component, options)
    source = AlohaMiniDataset(**args, episodes=train)
    assert len(source) == 1 and "robot_metadata" not in source.info
    with pytest.raises(ValueError, match="Original v3 has no Host metadata"):
        prepare_fields(source, cfg, component, options=options)
    cfg["data"]["kinematics"] = {"spec": str(specification)}
    samples = prepare_fields(source, cfg, component, options=options)
    options.update(input_features=samples.input_features, output_features=samples.output_features)
    component.prepare_options(options, samples)
    stats = component.statistics(samples, options)
    model = component.build(options, stats)
    processor = make_processor(model, stats, "cpu", data_fields=cfg["data"])
    batch = processor(next(iter(torch.utils.data.DataLoader(samples, batch_size=1))))
    assert batch["action"].shape[1] == 64 and batch["observation.images.forward"].shape[1] == 17
    loss, metrics = model(batch)
    assert torch.isfinite(loss) and set(metrics) == set(component.loss_terms)
    loss.backward()
    assert model.core.encoder.backbone.conv.weight.grad is not None

    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(checkpoint, model, stats, samples, training={})
    restored = NativePolicy(checkpoint, offline=True)
    assert restored.config.u80_layout == options["u80_layout"]
    torch.manual_seed(91)
    with torch.no_grad():
        expected = model.eval().predict_action_chunk(batch)
    torch.manual_seed(91)
    predicted = restored.model.predict_action_chunk(batch)
    assert predicted.isfinite().all()
    torch.testing.assert_close(predicted, expected)
    # Random TCP rotations can be unreachable. Exercise the physical output path
    # with a reachable three-step target from the same recorded window.
    monkeypatch.setattr(restored.model, "predict_action_chunk", lambda _: batch["action"][:, :3])
    torch.testing.assert_close(
        restored.predict(source[0]), source[0]["action"][:3], atol=2e-3, rtol=0,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="BF16 CUDA required"
)
def test_sharded_bf16_wam_updates_transition_and_target_encoder(tmp_path, monkeypatch):
    from torch.distributed.fsdp import MixedPrecisionPolicy

    from alohamini.learning.sharding import prepare_sharded_model
    from alohamini.policies.dpc_wam.adapter import DPCAlgorithm

    model, batch = compact_policy_batch(tmp_path, monkeypatch)
    optimizer = torch.optim.AdamW(model.get_optim_params(), lr=1e-4)
    torch.distributed.init_process_group(
        "nccl", init_method=(tmp_path / "nccl").as_uri(), rank=0, world_size=1,
        device_id=torch.device("cuda", torch.cuda.current_device()),
    )
    try:
        prepare_sharded_model(
            model, optimizer, preferred=DPCAlgorithm.fsdp_classes,
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
            ),
        )
        batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model(batch)
        loss.backward()
        transition = model.core.transition
        for layer in (
            model.core.lang_proprio, model.core.lang_proprio_mask_in,
            transition.time_embedding[0], transition.action.time_projection.proj[1],
            transition.blocks[0].cross_attn.k,
        ):
            assert torch.isfinite(layer.weight.grad.to_local()).all()
        optimizer.step()
        model.update()
    finally:
        torch.distributed.destroy_process_group()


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

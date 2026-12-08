"""JAM validates on the main DDP rank while its peers wait for the next update."""

from unittest.mock import Mock

import pytest
import torch

from alohamini.policies.jam._vendor import regularizers
from alohamini.policies.jam.adapter import JAMAlgorithm
from tests.policies.test_jam_distributed import tiny_encoders


def tiny_options(path):
    assets = path / "backbones"
    tiny_encoders(assets)
    (assets / "vision").rename(assets / "dinov3")
    (assets / "text").rename(assets / "siglip")
    recipe = dict(
        reference_fps=30,
        train={},
        data={"adapter": "recorded"},
        model={"embed_dim": 16},
        vision_backbone=dict(microbatch_size=4, finetune_last_layers=1),
        instruction_conditioner=dict(max_length=8),
        predictor=dict(depth=1, heads=2, dim_head=8, mlp_dim=32),
        action_head=dict(
            hidden_dim=16,
            heads=2,
            depth=1,
            time_dim=16,
            mlp_ratio=2,
            dropout=0,
            qk_rms_norm=False,
            qk_rms_norm_eps=1e-6,
            attention_mode="causal",
        ),
        aggregator=dict(max_num_views=1, hidden_dim=16),
        motion_alignment=dict(hidden_dim=16, rgb_readout=dict(hidden_dim=16, max_pairs=2)),
        transition_loss=dict(type="velocity", reference_dt=1 / 30),
        distribution_regularizer=dict(ddp_gather=True, max_pool_size=16, num_proj=8),
        loss=dict.fromkeys((*JAMAlgorithm.loss_terms, "gripper_weight"), 1.0),
    )
    return dict(
        assets_path=str(path),
        recipe=recipe,
        history_frames=2,
        chunk_size=2,
        n_action_steps=2,
        observation_stride=1,
    )


@pytest.fixture
def policy_batch(tmp_path):
    key = "observation.images.forward"
    model = JAMAlgorithm().build(
        dict(
            **tiny_options(tmp_path),
            camera_keys=[key],
            input_features={key: dict(type="VISUAL", shape=[3, 16, 16])},
            output_features={"action": dict(type="ACTION", shape=[2])},
        )
    )
    batch = {
        key: torch.rand(2, 4, 3, 16, 16),
        "action": torch.rand(2, 2, 2),
        "past_action": torch.rand(2, 2, 2),
        "action_is_pad": torch.zeros(2, 2, dtype=torch.bool),
        "past_action_is_pad": torch.zeros(2, 2, dtype=torch.bool),
        "sequence_index": torch.tensor([1, 2]),
        "task": ["red", "blue"],
    }
    return model, batch


def test_main_rank_validation_with_global_training_pools(policy_batch, monkeypatch):
    model, batch = policy_batch
    # A peer not participating in evaluation can never enter a VISReg collective.
    group = Mock()
    group.is_available.return_value = group.is_initialized.return_value = True
    group.get_world_size.return_value = 2
    group.all_gather.side_effect = RuntimeError("collective requires the other rank")
    monkeypatch.setattr(regularizers, "dist", group)
    with torch.no_grad():
        loss, _ = model.eval()(batch)
    assert torch.isfinite(loss)
    group.all_gather.assert_not_called()
    with pytest.raises(RuntimeError, match="requires the other rank"):
        model.train()(batch)


def test_sharded_validation_placeholder_contributes_to_neither_pool(policy_batch, monkeypatch):
    from alohamini.policies.jam import modeling_jam

    model, batch = policy_batch
    # Exercise the FSDP evaluation branch on CPU and inspect the actual VISReg inputs.
    monkeypatch.setattr(modeling_jam, "FSDPModule", type(model))
    regularize = regularizers.VISReg.random_pool_components
    counts = []

    def observe(module, samples, valid, **kwargs):
        assert kwargs["ddp_gather"]
        counts.append(int(valid.sum()))
        return regularize(module, samples, valid, **kwargs)

    monkeypatch.setattr(regularizers.VISReg, "random_pool_components", observe)
    model.eval()
    with torch.no_grad():
        model({**batch, "_loss_weight": 0.5})
        loss, _ = model({**batch, "_loss_weight": 0.0})
    assert len(counts) == 4 and min(counts[:2]) > 0 and counts[2:] == [0, 0]
    assert loss.item() == 0

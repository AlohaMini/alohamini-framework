from types import SimpleNamespace

import torch
from torch import nn

from alohamini.policies.dreamzero import modeling


def tiny_options(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from tests.policies.test_hyvla_openwam import tokenizer_assets

    class VAE(nn.Module):
        def encode(self, x):
            return torch.cat((x, x[:, :1]), 1)[:, :, ::4, ::8, ::8]

    class Text(nn.Module):
        def forward(self, ids, mask):
            return torch.zeros(len(ids), ids.size(1), 8)

    class Image(nn.Module):
        def encode_image(self, x):
            return torch.zeros(len(x), 257, 1280)

    monkeypatch.setattr(modeling, "WanVideoVAE", VAE)
    monkeypatch.setattr(modeling, "WanImageEncoder", Image)
    monkeypatch.setattr(modeling, "WanTextEncoder", Text)
    base = tmp_path / "dreamzero-base"
    tokenizer_assets(base)
    options = dict(
        dit=dict(
            model_type="i2v",
            in_dim=12,
            out_dim=4,
            dim=32,
            ffn_dim=48,
            num_heads=2,
            num_layers=1,
            freq_dim=8,
            text_dim=8,
            text_len=4,
            num_frame_per_block=1,
            num_action_per_block=4,
            num_state_per_block=1,
            hidden_size=16,
            action_dim=32,
            max_state_dim=32,
            frame_seqlen=16,
            max_chunk_size=2,
        ),
        assets_path=str(base),
        chunk_size=4,
        n_action_steps=2,
        dtype="float32",
        denoising_steps=2,
    )
    original = modeling.DreamZeroPolicy(SimpleNamespace(**options))
    save_file(
        {"action_head." + k: v for k, v in original.state_dict().items()},
        base / "model.safetensors",
    )
    return options


def test_joint_flow_with_causal_action_inference(monkeypatch, tmp_path):
    from safetensors.torch import load_file

    from alohamini.policies.registry import algorithm

    recipe = algorithm("dreamzero")
    options = tiny_options(tmp_path, monkeypatch)
    cams = [f"observation.images.{name}" for name in ("head", "left", "right")]
    options.update(
        camera_keys=cams,
        input_features={
            **{k: {"type": "VISUAL", "shape": [3, 32, 32]} for k in cams},
            "observation.state": {"type": "STATE", "shape": [3]},
        },
        output_features={"action": {"type": "ACTION", "shape": [2]}},
    )
    model = recipe.build(options)
    base = tmp_path / "dreamzero-base"
    recipe.initialize(model, {"pretrained_path": str(base)})
    original = load_file(base / "model.safetensors")
    torch.testing.assert_close(
        model.model.patch_embedding.weight, original["action_head.model.patch_embedding.weight"]
    )
    assert not torch.equal(
        model.model.action_decoder.layer2.W, original["action_head.model.action_decoder.layer2.W"]
    )
    batch = {cam: torch.rand(2, 5, 3, 32, 32) for cam in cams}
    batch.update(
        task=["pick", "place"],
        action=torch.rand(2, 4, 2),
        **{"observation.state": torch.rand(2, 3)},
    )
    loss, metrics = model(batch)
    loss.backward()
    assert set(metrics) == {"action", "video"} and torch.isfinite(loss)
    assert model.model.action_decoder.layer2.W.grad is not None
    model.eval()
    torch.manual_seed(16)
    pred = model.predict_action_chunk(batch)
    assert pred.shape == (2, 4, 2) and pred.isfinite().all()
    torch.manual_seed(16)
    torch.testing.assert_close(
        pred, model.predict_action_chunk({**batch, **{cam: batch[cam][:, 0] for cam in cams}})
    )

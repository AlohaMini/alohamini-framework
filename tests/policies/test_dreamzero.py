from types import SimpleNamespace

import torch
from torch import nn

from alohamini.policies.dreamzero import modeling


def test_joint_flow_with_causal_action_inference(monkeypatch, tmp_path):
    class VAE(nn.Module):
        def encode(self, x):
            return torch.cat((x, x[:, :1]), 1)[:, :, ::4, ::8, ::8]

    class Text(nn.Module):
        def forward(self, ids, mask):
            return torch.zeros(len(ids), ids.size(1), 8)

    class Image(nn.Module):
        def encode_image(self, x):
            return torch.zeros(len(x), 257, 1280)

    class Tokens(dict):
        __getattr__ = dict.__getitem__

        def to(self, device):
            return self

    class Tokenizer:
        def __call__(self, tasks, **kw):
            ids = torch.ones(len(tasks), 4, dtype=torch.long)
            return Tokens(input_ids=ids, attention_mask=ids)

    monkeypatch.setattr(modeling, "WanVideoVAE", VAE)
    monkeypatch.setattr(modeling, "WanImageEncoder", Image)
    monkeypatch.setattr(modeling, "WanTextEncoder", Text)
    monkeypatch.setattr(modeling.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    cams = [f"observation.images.{name}" for name in ("head", "left", "right")]
    c = SimpleNamespace(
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
            action_dim=4,
            max_state_dim=4,
            frame_seqlen=4,
            max_chunk_size=2,
        ),
        assets_path="",
        camera_keys=cams,
        chunk_size=4,
        action_feature=SimpleNamespace(shape=(2,)),
        denoising_steps=2,
    )
    from safetensors.torch import save_file

    from alohamini.policies.registry import algorithm

    original = modeling.DreamZeroPolicy(c)
    save_file(
        {"action_head." + k: v for k, v in original.state_dict().items()},
        tmp_path / "model.safetensors",
    )
    recipe = algorithm("dreamzero")
    options = {k: v for k, v in vars(c).items() if k != "action_feature"}
    options.update(
        dtype="float32",
        n_action_steps=2,
        input_features={
            **{k: {"type": "VISUAL", "shape": [3, 16, 16]} for k in cams},
            "observation.state": {"type": "STATE", "shape": [3]},
        },
        output_features={"action": {"type": "ACTION", "shape": [2]}},
    )
    model = recipe.build(options)
    recipe.initialize(model, {"pretrained_path": str(tmp_path)})
    torch.testing.assert_close(
        model.model.patch_embedding.weight, original.model.patch_embedding.weight
    )
    assert not torch.equal(
        model.model.action_decoder.layer2.W, original.model.action_decoder.layer2.W
    )
    batch = {cam: torch.rand(2, 5, 3, 16, 16) for cam in cams}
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

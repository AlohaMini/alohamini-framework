import inspect
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from alohamini.agents.fast_rua import lora
from alohamini.agents.fast_rua.training import lora as trainer


class _Decisions:
    """Small upstream-compatible batches with unequal supervision lengths."""

    def __init__(self, path, processor, max_length):
        self.rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def row(self, i):
        return self.rows[i]

    def __getitem__(self, i):
        ids = torch.tensor([[1, 62, 60, 63, 4, 5, 6, 2]])
        if ids.numel() > self.max_length:
            raise ValueError("tokens exceed max length")
        labels = ids.clone()
        labels[:, : 5 + i] = -100
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": torch.tensor([[0, 0, 1, 0, 0, 0, 0, 0]]),
            "pixel_values": torch.linspace(0, 1, 4 * 96).reshape(4, 96),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "labels": labels,
        }


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    modules = {"Decisions": _Decisions, "collate": lambda rows: rows[0]}
    monkeypatch.setattr(trainer, "runpy", SimpleNamespace(run_path=lambda _: modules))
    function = {"name": "python", "arguments": {"code": "print(robot.look())"}}
    turn = {"role": "assistant", "tool_calls": [{"type": "function", "function": function}]}
    for split in ("train", "val"):
        with (tmp_path / f"{split}.jsonl").open("w") as stream:
            for i in range(2):
                row = {"id": f"{split}-{i}", "messages": [turn], "tools": lora.SFT_TOOLS}
                print(json.dumps(row), file=stream)
    return tmp_path


def test_lora_trains_and_reloads_both_attention_types(dataset, monkeypatch):
    from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5 import modeling_qwen3_5

    # Transformers selects installed FLA and CUDA convolution kernels even on CPU.
    for name in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn"):
        monkeypatch.setattr(modeling_qwen3_5, name, inspect.unwrap(getattr(modeling_qwen3_5, name)))
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *a, **kw: object())
    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            layer_types=["linear_attention", "full_attention"],
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            pad_token_id=0,
            eos_token_id=2,
            rope_parameters=dict(
                rope_type="default",
                rope_theta=1e4,
                mrope_section=[2, 3, 3],
                partial_rotary_factor=1.0,
            ),
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=40,
            num_heads=2,
            out_hidden_size=32,
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            num_position_embeddings=16,
        ),
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
        tie_word_embeddings=True,
    )
    args = SimpleNamespace(
        source=dataset,
        dataset=dataset,
        model=dataset / "base",
        output_dir=dataset / "out",
        device="cpu",
        steps=1,
        grad_accum=2,
        eval_steps=0,
        lr=1e-3,
        rank=2,
        alpha=4,
        seed=6,
        max_length=8,
    )
    torch.manual_seed(args.seed)
    model = Qwen3_5ForConditionalGeneration(config).eval()
    model.save_pretrained(args.model)
    rows = _Decisions(dataset / "val.jsonl", None, args.max_length)

    @torch.no_grad()
    def expected_loss():
        return sum(model(**rows[i], use_cache=False).loss.item() * (3 - i) for i in range(2)) / 5

    initial = expected_loss()
    summary = trainer.train_lora(args)
    assert json.loads((args.output_dir / "summary.json").read_text()) == summary
    assert summary["loss"] == pytest.approx(initial)
    assert summary["tokens"] == 5 and summary["grad_norm"] > 0
    weights = load_file(args.output_dir / "adapter.safetensors")
    assert len(weights) == 12 and all(".lora_" in key for key in weights)
    assert sum(p.numel() for p in weights.values()) == summary["trainable_parameters"]
    assert all(p.count_nonzero() for key, p in weights.items() if key.endswith(".lora_B"))
    assert lora.read_adapter_config(args.output_dir)["tools"] == lora.SFT_TOOLS
    moved = args.model.rename(dataset / "moved")
    manifest = args.output_dir / "adapter_config.json"
    saved = json.loads(manifest.read_text())
    for overrides, error in [
        ({"tools": [{"type": "other"}]}, "Python tool schema"),
        ({"adapter_sha256": "wrong"}, "checksum mismatch"),
        ({"rank": args.rank + 1}, "Invalid Fast-RUA LoRA tensors"),
    ]:
        manifest.write_text(json.dumps({**saved, **overrides}))
        with pytest.raises(ValueError, match=error):
            lora.load_lora(model, args.output_dir, base_model=moved)
    manifest.write_text(json.dumps(saved))
    lora.load_lora(model, args.output_dir, base_model=moved)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert expected_loss() == pytest.approx(summary["eval_loss"])
    (moved / "chat_template.jinja").write_text("changed")
    with pytest.raises(ValueError, match="original base"):
        lora.load_lora(model, args.output_dir, base_model=moved)
    with pytest.raises(FileExistsError, match="empty"):
        trainer.train_lora(args)


def test_rejects_other_tools_and_overlong_decisions(dataset):
    train, _ = trainer._decisions(dataset, dataset, None, 7)
    with pytest.raises(ValueError, match="tokens exceed"):
        next(iter(train))
    path = dataset / "val.jsonl"
    first, second = path.read_text().splitlines()
    row = json.loads(second)
    row["messages"][-1]["tool_calls"][0]["function"]["name"] = "finish"
    path.write_text(first + "\n" + json.dumps(row))
    with pytest.raises(ValueError, match="val-1: expected a single python"):
        trainer._decisions(dataset, dataset, None, 8)
    row["tools"].append({"type": "other"})
    path.write_text(first + "\n" + json.dumps(row))
    with pytest.raises(ValueError, match="val-1: expected the Fast-RUA Python tool schema"):
        trainer._decisions(dataset, dataset, None, 8)

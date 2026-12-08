"""OpenVLA base import, autoregressive action tokens and portable native checkpoint."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from alohamini.learning.data import AlohaMiniDataset
from alohamini.learning.policy import NativePolicy
from alohamini.learning.train import train
from alohamini.learning.train_config import parse_training_args
from alohamini.policies.registry import algorithm
from tests.training.test_native_learning import recording as recording


def tiny_base(tmp_path, monkeypatch):
    import timm
    from timm.models.vision_transformer import VisionTransformer
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    # Exercise real timm/Transformers layers without loading the 7B base in CI.
    monkeypatch.setattr(
        timm,
        "create_model",
        lambda model_id, img_size, **kwargs: VisionTransformer(
            img_size=img_size,
            patch_size=8,
            depth=2,
            embed_dim=32,
            num_heads=4,
            init_values=1e-4,
            num_classes=0,
        ),
    )
    base = tmp_path / "base"
    base.mkdir()
    vocabulary = {
        name: i for i, name in enumerate(["<unk>", "<s>", "</s>", "<pad>", "test", "In", "Out"])
    }
    vocabulary.update({f"tok{i}": i for i in range(len(vocabulary), 48)})
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", 1)]
    )
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
    ).save_pretrained(base)
    cfg = dict(
        model_type="openvla",
        use_fused_vision_backbone=True,
        image_resize_strategy="resize-naive",
        llm_backbone_id="llama2-7b-pure",
        timm_model_ids=["dino", "siglip"],
        image_sizes=[32, 32],
        pad_to_multiple_of=16,
        n_action_bins=8,
        text_config=dict(
            model_type="llama",
            vocab_size=64,
            bos_token_id=1,
            pad_token_id=3,
            eos_token_id=2,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=192,
        ),
    )
    (base / "config.json").write_text(json.dumps(cfg))
    (base / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_resize_strategy": "resize-naive",
                "input_sizes": [[3, 32, 32]] * 2,
                "interpolations": ["bicubic"] * 2,
                "tvf_normalize_params": [{"mean": [0.5] * 3, "std": [0.5] * 3}] * 2,
            }
        )
    )
    return base


def test_openvla_recorded_finetune_and_reload(recording, tmp_path, monkeypatch):
    from alohamini.learning.sharding import sharding_units

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "ws"))
    base = tiny_base(tmp_path, monkeypatch)
    component = algorithm("openvla")
    samples = AlohaMiniDataset(
        recording,
        episodes=[0],
        state="none",
        cameras=["forward"],
        image_size=(32, 32),
        **component.sample_spec({}),
    )
    settings = dict(
        policy="openvla",
        pretrained_path=str(base),
        dataset=str(recording),
        cameras=["forward"],
        model={"dtype": "float32", "lora_rank": 2, "gradient_checkpointing": True},
        device="cpu",
        image_size=[32, 32],
        state="none",
        mixed_precision="none",
        num_workers=0,
        cpu_threads=1,
        steps=1,
        batch_size=2,
        save_freq=1,
        log_freq=1,
        eval_steps=1,
        train_episodes=[0],
        val_episodes=[1],
        output_dir=str(tmp_path / "run"),
    )
    options = component.options(settings, "cpu")
    full = component.build(
        dict(
            options,
            input_features=samples.input_features,
            output_features=samples.output_features,
            finetuning_mode="full",
        )
    )
    units = sharding_units(full, component.fsdp_classes)
    assert full.language_model.get_input_embeddings() in units
    source = {k.replace(".gamma", ".scale_factor"): v for k, v in full.state_dict().items()}
    save_file(source, base / "model.safetensors")
    checkpoint = Path(train(settings))
    base.rename(tmp_path / "removed-source")
    native = NativePolicy(checkpoint, offline=True)
    assert native.model.config.finetuning_mode == "lora"
    for prefix in (
        "vision_backbone.featurizer",
        "vision_backbone.fused_featurizer",
        "projector",
        "language_model",
    ):
        updates = [
            p
            for n, p in native.model.named_parameters()
            if n.startswith(prefix) and n.endswith("lora_B")
        ]
        assert updates and all(p.any() for p in updates)
    assert (checkpoint / "assets/tokenizer.json").is_file()
    action = native.predict(samples[0])
    assert (
        action.shape == (1, samples.output_features["action"].shape[0])
        and torch.isfinite(torch.as_tensor(action)).all()
    )
    batch = next(iter(torch.utils.data.DataLoader(samples, batch_size=2)))
    batch["task"] = ["test", "test test test"]
    encoded = native.processor(batch)
    model = native.model
    pairs = model.predict_action_chunk(encoded)
    for i in range(2):
        item = native.processor({key: value[i : i + 1] for key, value in batch.items()})
        torch.testing.assert_close(model.predict_action_chunk(item), pairs[i : i + 1])
    ids = model.encode_actions(torch.tensor([-1.0, 0.0, 1.0]))
    assert ids.tolist() == [47, 44, 40]
    decoded = model.decode_actions(ids)
    torch.testing.assert_close(decoded, torch.tensor([-6 / 7, 0.0, 6 / 7]))
    with pytest.raises(ValueError, match="one selected camera"):
        component.sample_spec({}, cameras=["forward", "wrist_left"])

    resumed, _ = parse_training_args(
        ["--config_path", str(checkpoint / "train_config.json"), "--resume=true", "--steps=2"]
    )
    assert Path(train(resumed)).resolve().parent.name == "000002"


def test_openx_declared_gripper_and_recorded_rare_commands(monkeypatch):
    from types import SimpleNamespace

    from alohamini.policies.openvla import processor
    from alohamini.policies.openvla.configuration_openvla import OpenVLAConfig

    names = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]
    selected = SimpleNamespace(info={"features": {"action": {"names": names}}})
    component = algorithm("openvla")
    with pytest.raises(ValueError, match="field order"):
        component.prepare_options({"openx_action_order": list(reversed(names))}, selected)
    tokenizer = SimpleNamespace(
        vocab_size=32000, bos_token_id=1, eos_token_id=2, pad_token_id=32000
    )
    monkeypatch.setattr(processor, "local_tokenizer", lambda _: tokenizer)
    kwargs = dict(
        assets_path="test",
        text_config={"vocab_size": 32064, "pad_token_id": 32000},
        input_features={"observation.images.forward": {"type": "VISUAL", "shape": [3, 32, 32]}},
        output_features={"action": {"type": "ACTION", "shape": [7]}},
    )
    stats = {"action": {"q01": [0] * 7, "q99": [1] * 6 + [0], "min": [0] * 7, "max": [1] * 7}}
    action = torch.ones(1, 1, 7)
    action[..., -1] = 0.25
    for order, expected in [(names, 0.25), ([], -0.5)]:
        config = OpenVLAConfig(**kwargs, openx_action_order=order)
        numeric = processor.OpenVLAProcessor(SimpleNamespace(config=config), stats, "cpu").numeric
        normalized = numeric({"action": action})["action"]
        assert normalized[0, 0, -1].item() == expected
        torch.testing.assert_close(numeric.action(normalized), action)

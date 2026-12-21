"""Fast-RUA LoRA checkpoint format, language projections and inference loading."""

import json
import math
from pathlib import Path

from alohamini.datasets.experience.storage import digest_file
from alohamini.learning.weights import resolve_weights

# Fast-RUA ff50c03 SFT exporter, Copyright 2026 RobotEra Team (Apache-2.0).
SFT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": (
                "Run a Python cell in the persistent robot session where `robot`, "
                "`np`, and `math` are defined."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute in the persistent session.",
                    }
                },
                "required": ["code"],
            },
        },
    }
]
_FORMAT = "alohamini.fast_rua.lora.v1"
_TARGETS = {
    "full_attention": ["self_attn." + name for name in ("q_proj", "k_proj", "v_proj", "o_proj")],
    "linear_attention": ["linear_attn.in_proj_qkv", "linear_attn.out_proj"],
}


def _base_files(root):
    # A checkpoint may be moved between the collection and training PCs.
    root = Path(root).expanduser()
    files = [file for file, _ in resolve_weights(root).files]
    files.extend(
        root / name
        for name in (
            "config.json",
            "model.safetensors.index.json",
            "preprocessor_config.json",
            "processor_config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "chat_template.jinja",
        )
        if (root / name).is_file()
    )
    return {path.name: digest_file(path) for path in files}


def build_adapter_config(base, rank, alpha):
    return {
        "format": _FORMAT,
        "base_model": base.name,
        "base_sha256": _base_files(base),
        "rank": rank,
        "alpha": alpha,
        "targets": _TARGETS,
        "tools": SFT_TOOLS,
    }


def read_adapter_config(directory):
    config = json.loads((Path(directory) / "adapter_config.json").read_text())
    if config.get("format") != _FORMAT or config.get("targets") != _TARGETS:
        raise ValueError("Unsupported Fast-RUA adapter format or attention projections")
    if config.get("tools") != SFT_TOOLS:
        raise ValueError("Expected the Fast-RUA Python tool schema")
    return config


def inject_lora(model, rank, alpha, state=None):
    """Validate every projection before mutation. Supplied weights are frozen for inference."""
    import torch

    from alohamini.policies.lora import LoRALinear

    if getattr(model, "is_quantized", False) or model.config.model_type != "qwen3_5":
        raise ValueError("Fast-RUA LoRA requires an unquantized Qwen3.5 model")
    if type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Expected positive LoRA rank and alpha")
    layers = model.config.text_config.layer_types
    targets = {}
    for i, kind in enumerate(layers):
        for projection in _TARGETS[kind]:
            name = f"model.language_model.layers.{i}.{projection}"
            base = model.get_submodule(name)
            if type(base) is not torch.nn.Linear or rank > min(base.weight.shape):
                raise ValueError(f"Invalid LoRA projection or rank for {name}")
            targets[name] = base
    if state is not None:
        expected = {}
        for name, base in targets.items():
            expected[name + ".lora_A"] = (rank, base.in_features)
            expected[name + ".lora_B"] = (base.out_features, rank)
        if state.keys() != expected.keys() or any(
            t.shape != expected[key] or t.dtype != torch.float32 or not torch.isfinite(t).all()
            for key, t in state.items()
        ):
            raise ValueError("Invalid Fast-RUA LoRA tensors")
    model.requires_grad_(False)
    adapters = {}
    for name, base in targets.items():
        layer = LoRALinear(base, rank, alpha)
        model.set_submodule(name, layer)
        for key in ("lora_A", "lora_B"):
            param = getattr(layer, key)
            full_name = name + "." + key
            if state is not None:
                param.requires_grad_(False).copy_(state[full_name])
            adapters[full_name] = param
    return adapters


def load_lora(model, adapter_dir, *, base_model=None):
    """Validate the local base and every residual tensor before replacing projections."""
    from safetensors.torch import load_file

    config = read_adapter_config(adapter_dir)
    root = base_model or model.name_or_path
    if not root or _base_files(root) != config.get("base_sha256"):
        raise ValueError("Fast-RUA adapter requires its original base model and processor")
    path = Path(adapter_dir) / "adapter.safetensors"
    if digest_file(path) != config["adapter_sha256"]:
        raise ValueError("Fast-RUA adapter checksum mismatch")
    inject_lora(model, config["rank"], config["alpha"], load_file(path))
    return model.eval()

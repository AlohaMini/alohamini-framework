"""Single-device, decision-supervised LoRA for local Qwen3.5 Fast-RUA checkpoints."""

import json
import math
import runpy
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from alohamini.datasets.experience.storage import atomic_json, digest_file
from alohamini.learning.weights import resolve_weights
from alohamini.policies.lora import LoRALinear

_FORMAT = "alohamini.fast_rua.lora.v1"
_TARGETS = {
    "full_attention": ["self_attn." + name for name in ("q_proj", "k_proj", "v_proj", "o_proj")],
    "linear_attention": ["linear_attn.in_proj_qkv", "linear_attn.out_proj"],
}
# Fast-RUA ff50c03 sft/scripts/export_episodes_to_sft.py. Keep the deployment prompt
# independent of the checkout and reject unrecognized tool descriptions at load time.
_TOOLS = [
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


def _adapter_config(directory):
    config = json.loads((Path(directory) / "adapter_config.json").read_text())
    if config.get("format") != _FORMAT or config.get("targets") != _TARGETS:
        raise ValueError("Unsupported Fast-RUA adapter format or attention projections")
    if config.get("tools") != _TOOLS:
        raise ValueError("Expected the Fast-RUA Python tool schema")
    return config


def adapter_tools(adapter_dir):
    """Return the decision-tool schema used during supervised fine-tuning."""
    return _adapter_config(adapter_dir)["tools"]


def _inject(model, rank, alpha, state=None):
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
    config = _adapter_config(adapter_dir)
    root = base_model or model.name_or_path
    if not root or _base_files(root) != config.get("base_sha256"):
        raise ValueError("Fast-RUA adapter requires its original base model and processor")
    path = Path(adapter_dir) / "adapter.safetensors"
    if digest_file(path) != config["adapter_sha256"]:
        raise ValueError("Fast-RUA adapter checksum mismatch")
    _inject(model, config["rank"], config["alpha"], load_file(path))
    return model.eval()


def _decisions(source, dataset, processor, max_length):
    sft = Path(source).expanduser() / "sft"
    decisions = runpy.run_path(str(sft / "data.py"))["Decisions"]
    collate = runpy.run_path(str(sft / "trainer_utils.py"))["collate"]
    loaders = []
    for split in ("train", "val"):
        rows = decisions(dataset / f"{split}.jsonl", processor, max_length)
        for index in range(len(rows)):
            row = rows.row(index)
            if row.get("tools") != _TOOLS:
                raise ValueError(f"{row['id']}: expected the Fast-RUA Python tool schema")
            target = row["messages"][-1]
            calls = target.get("tool_calls") or []
            function = calls[0].get("function", {}) if len(calls) == 1 else {}
            args = function.get("arguments", {})
            if (
                target.get("role") != "assistant"
                or len(calls) != 1
                or calls[0].get("type") != "function"
                or function.get("name") != "python"
                or not isinstance(args, dict)
                or set(args) != {"code"}
                or not isinstance(args["code"], str)
                or not args["code"].strip()
            ):
                raise ValueError(f"{row['id']}: expected a single python(code) target")
        loaders.append(DataLoader(rows, batch_size=1, shuffle=split == "train", collate_fn=collate))
    return loaders


def _loss(model, batch, device):
    # Match Fast-RUA AssistantTrainer. Project only predictions for the final answer,
    # and normalize by the total supervised tokens over the whole accumulation window.
    labels = batch["labels"][0, 1:]
    positions = torch.where(labels != -100)[0]
    if not positions.numel():
        raise ValueError("Fast-RUA decision has no supervised tokens")
    targets = labels[positions].to(device)
    inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
    logits = model(**inputs, use_cache=False, logits_to_keep=positions.to(device)).logits[0]

    def cross_entropy(values, tokens):
        return torch.nn.functional.cross_entropy(values.float(), tokens, reduction="sum")

    loss = sum(
        checkpoint(cross_entropy, values, tokens, use_reentrant=False)
        for values, tokens in zip(logits.split(128), targets.split(128), strict=True)
    )
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite Fast-RUA loss")
    return loss, targets.numel()


@torch.no_grad()
def _evaluate(model, batches, device):
    model.eval()
    total, count = 0.0, 0
    for batch in batches:
        loss, tokens = _loss(model, batch, device)
        total += loss.item()
        count += tokens
    return total / count


def train_lora(args):
    """Fit a local Fast-RUA adapter on one decision per microbatch."""
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    if min(args.steps, args.grad_accum, args.max_length) < 1 or args.eval_steps < 0:
        raise ValueError("Positive steps, accumulation and max length required. eval_steps >= 0")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Expected a positive finite learning rate")
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("Fast-RUA LoRA requires an available CUDA device")
        torch.cuda.set_device(device.index or 0)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("Fast-RUA LoRA requires BF16 support on CUDA")
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type != "cpu":
        raise ValueError("Use a single CUDA device or CPU for Fast-RUA LoRA")
    torch.manual_seed(args.seed)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base = Path(args.model).expanduser().resolve()
    dataset = Path(args.dataset).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty LoRA output directory: {output}")
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    train, val = _decisions(args.source, dataset, processor, args.max_length)
    config = {
        "format": _FORMAT,
        "base_model": base.name,
        "base_sha256": _base_files(base),
        "rank": args.rank,
        "alpha": args.alpha,
        "targets": _TARGETS,
        "tools": _TOOLS,
    }
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base,
        local_files_only=True,
        use_safetensors=True,
        dtype=dtype,
        device_map={"": device},
        attn_implementation="sdpa",
    )
    adapters = _inject(model, args.rank, args.alpha)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = list(adapters.values())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    summary = {
        "base_model": base.name,
        "dataset": str(dataset),
        "output_dir": str(output),
        "rank": args.rank,
        "alpha": args.alpha,
        "lr": args.lr,
        "seed": args.seed,
        "device": str(device),
        "dtype": str(dtype),
        "optimizer": "AdamW",
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "gradient_checkpointing": True,
        "batch_size": 1,
        "grad_accum": args.grad_accum,
        "max_length": args.max_length,
        "steps": args.steps,
        "eval_steps": args.eval_steps,
        "train_rows": len(train.dataset),
        "val_rows": len(val.dataset),
        "trainable_parameters": sum(p.numel() for p in params),
        "total_parameters": sum(p.numel() for p in model.parameters()),
    }
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    iterator = iter(train)
    with (output / "metrics.jsonl").open("x") as log:
        for step in range(1, args.steps + 1):
            model.train()
            model.model.visual.eval()
            optimizer.zero_grad(set_to_none=True)
            total, count = 0.0, 0
            for _ in range(args.grad_accum):
                batch = next(iterator, None)
                if batch is None:
                    iterator = iter(train)
                    batch = next(iterator)
                loss, tokens = _loss(model, batch, device)
                loss.backward()
                total += loss.item()
                count += tokens
            for param in params:
                if param.grad is not None:
                    param.grad.div_(count)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            row = {
                "step": step,
                "loss": total / count,
                "tokens": count,
                "grad_norm": norm.item(),
            }
            if step == args.steps or (args.eval_steps and step % args.eval_steps == 0):
                row["eval_loss"] = _evaluate(model, val, device)
            row["elapsed_s"] = time.monotonic() - start
            if device.type == "cuda":
                row["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
            line = json.dumps(row, allow_nan=False)
            print(line, file=log, flush=True)
            print(line, flush=True)
    path = output / "adapter.safetensors"
    save_file({key: p.detach().cpu() for key, p in adapters.items()}, path)
    atomic_json(output / "adapter_config.json", dict(config, adapter_sha256=digest_file(path)))
    summary.update(row)
    atomic_json(output / "summary.json", summary)
    return summary

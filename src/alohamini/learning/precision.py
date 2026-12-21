"""Trainable weight storage, independent of autocast compute precision."""

from contextlib import contextmanager

import torch

TRAINABLE_DTYPES = ("preserve", "float32")


def reduction_device(device):
    """Keep FP64 accounting on CPU for Metal, without changing loss weights."""
    device = torch.device(device)
    return torch.device("cpu") if device.type == "mps" else device


def synchronize_device(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def resolve_fsdp_gather_config(cfg, *, saved=False):
    """Resolve the FSDP gather mode for new runs and restore historical checkpoint semantics."""
    adaptations = (cfg.get("paper_preset") or {}).get("adaptations", {})
    legacy_suffix = (
        "; FSDP2 gathers at requested compute precision with FP32 gradient reduction"
        " and original-dtype optimizer shards"
    )
    note = adaptations.get("execution") if isinstance(adaptations, dict) else None
    if isinstance(note, str) and note.endswith(legacy_suffix):
        adaptations["execution"] = note.removesuffix(legacy_suffix)
        if cfg.get("distributed_backend") == "fsdp2":
            cfg.setdefault("fsdp_gather_dtype", "compute")
    # Checkpoints predating the explicit mode gathered at storage dtype.
    if cfg.get("distributed_backend") == "fsdp2":
        cfg.setdefault("fsdp_gather_dtype", "preserve" if saved or cfg.get("resume") else "compute")
    mode = cfg.get("fsdp_gather_dtype", "preserve")
    if mode not in ("compute", "preserve"):
        raise ValueError("fsdp_gather_dtype must be preserve or compute")
    if mode == "compute" and cfg.get("distributed_backend") != "fsdp2":
        raise ValueError("fsdp_gather_dtype=compute requires distributed_backend=fsdp2")
    sharded = cfg.get("distributed_backend") == "fsdp2"
    reduce_mode = cfg.get("fsdp_reduce_dtype", "float32")
    if reduce_mode not in ("float32", "compute"):
        raise ValueError("fsdp_reduce_dtype must be float32 or compute")
    if reduce_mode == "compute" and not sharded:
        raise ValueError("fsdp_reduce_dtype=compute requires distributed_backend=fsdp2")
    if sharded:
        cfg.setdefault("fsdp_reduce_dtype", "float32")
    reshard = cfg.get("fsdp_reshard_after_forward", True)
    if type(reshard) is not bool:
        raise ValueError("fsdp_reshard_after_forward must be a boolean")
    if not reshard and not sharded:
        raise ValueError("fsdp_reshard_after_forward=false requires distributed_backend=fsdp2")
    grad_sync = cfg.get("fsdp_grad_sync", "microbatch")
    if grad_sync not in ("microbatch", "step"):
        raise ValueError("fsdp_grad_sync must be microbatch or step")
    if grad_sync == "step" and not sharded:
        raise ValueError("fsdp_grad_sync=step requires distributed_backend=fsdp2")


def resolve_tf32(settings):
    """Keep legacy defaults while making the matmul/convolution policy explicit."""
    value = settings.get("tf32", not settings.get("cudnn_deterministic", False))
    if type(value) is not bool:
        raise ValueError("tf32 must be a boolean")
    return value


@contextmanager
def tf32_context(enabled):
    """Apply the same FP32 math policy to forward, backward and recomputation."""
    if type(enabled) is not bool:
        raise ValueError("tf32 must be a boolean")
    if not torch.backends.cuda.is_built():
        yield
        return
    matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = enabled
        torch.backends.cudnn.allow_tf32 = enabled
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn


def validate_trainable_dtype(value):
    if value not in TRAINABLE_DTYPES:
        raise ValueError("trainable_dtype must be preserve or float32")
    return value


def apply_trainable_dtype(model, value="preserve"):
    """Set parameter storage before loading weights and constructing the optimizer.

    FP32 trainable parameters are the optimizer's authoritative weights; autocast
    supplies lower-precision compute without a separate master-weight optimizer.
    Preserve parameter identity, tied weights, frozen weights and all buffers.
    """
    validate_trainable_dtype(value)
    if value == "float32":
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.requires_grad and parameter.is_floating_point():
                    parameter.data = parameter.data.to(dtype=torch.float32)
    model._trainable_dtype = value
    return model

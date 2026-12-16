"""Replicated module state shared by distributed evaluation and checkpoint export."""

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor


def named_persistent_buffers(model):
    seen = set()
    for prefix, module in model.named_modules():
        for name, value in module._buffers.items():
            if value is None or name in module._non_persistent_buffers_set or id(value) in seen:
                continue
            seen.add(id(value))
            yield f"{prefix}.{name}" if prefix else name, value


def _expanded_axes(value):
    return tuple(i for i, stride in enumerate(value.stride()) if stride == 0 and value.size(i) > 1)


def _agree_buffer_layouts(buffers, device, *, fallback=()):
    # Each rank must be able to represent the writer's distinct values. If only
    # the receiver aliases rows, silently copying the first row loses data.
    layouts = {}
    for name, value in buffers:
        if isinstance(value, DTensor):
            if not all(p.is_replicate() for p in value.placements):
                continue
            value = value.to_local()
        axes = _expanded_axes(value)
        if axes:
            layouts[name] = axes

    special = torch.tensor(int(bool(layouts or fallback)), dtype=torch.int32, device=device)
    dist.all_reduce(special, op=dist.ReduceOp.MAX)
    if not special.item():
        return set()
    peers = [None] * dist.get_world_size()
    dist.all_gather_object(peers, (layouts, fallback))
    expanded_names = set().union(*(layout for layout, _ in peers))
    for name in sorted(expanded_names):
        axes = [layout.get(name, ()) for layout, _ in peers]
        if len(set(axes)) != 1:
            raise ValueError(
                f"Buffer {name!r} has different expanded dimensions across ranks: {axes}"
            )
    return expanded_names.union(*(extra for _, extra in peers))


def copy_model_tensor_(target, source):
    """Copy into the original storage, writing expanded rows/columns only once."""
    if not isinstance(target, DTensor) and _expanded_axes(target):
        index = tuple(slice(0, 1) if stride == 0 else slice(None) for stride in target.stride())
        target[index].copy_(source[index])
    else:
        target.copy_(source)


@torch.no_grad()
def _broadcast_buffers(values, device):
    # Transmit bytes to preserve every dtype, including FP64 on an HCCL group.
    # Staging also allows a replicated CPU buffer to use the accelerator's group.
    budget = 16 << 20
    wire, copy_back = [], []
    used = 0

    def flush():
        if wire:
            dist._broadcast_coalesced(dist.group.WORLD, wire, budget, 0)
            for target, data in copy_back:
                received = data.to(target.device).view(target.dtype).view(target.shape)
                copy_model_tensor_(target, received)
            wire.clear()
            copy_back.clear()

    receiver = dist.get_rank() != 0
    for value in values:
        if isinstance(value, DTensor):
            # A sharded DTensor already represents one logical checkpoint tensor.
            # Broadcasting local shards over one another would destroy it.
            if not all(p.is_replicate() for p in value.placements):
                continue
            value = value.to_local()
        if value.numel() == 0:
            continue
        size = value.numel() * value.element_size()
        if used + size > budget:
            flush()
            used = 0
        data = value.detach().contiguous().reshape(-1).view(torch.uint8).to(device)
        wire.append(data)
        if receiver and (value.device != device or not value.is_contiguous()):
            copy_back.append((value, data))
        used += size
    flush()


def synchronize_persistent_buffers(model, device, *, ema=None):
    """Make replicated checkpoint state match the writer at evaluation/export boundaries."""
    ignored = getattr(model, "_ddp_params_and_buffers_to_ignore", ())
    buffers = []
    for name, value in named_persistent_buffers(model):
        if name not in ignored:
            buffers.append((name, value))
            if ema is not None:
                buffers.append((f"EMA {name}", ema.buffers[name]))
    _agree_buffer_layouts(buffers, device)
    _broadcast_buffers((value for _, value in buffers), device)


def prepare_ddp(model, optimizer, accelerator, device):
    """Keep native DDP synchronization except for buffers its backend cannot broadcast."""
    ignored = getattr(model, "_ddp_params_and_buffers_to_ignore", None)
    # In the trainer the model is already placed; a direct prepare() caller can
    # still pass an entire CPU model which Accelerate will move to its device.
    placed = any(p.device == device for p in model.parameters())
    buffers = [(n, b) for n, b in model.named_buffers() if n not in (ignored or ())]
    extra = {
        name for name, value in buffers if (placed and value.device != device)
        or (device.type == "npu" and value.dtype in (torch.float64, torch.complex128))
    }
    fallback = sorted(_agree_buffer_layouts(buffers, device, fallback=extra))
    if not fallback:
        return accelerator.prepare(model, optimizer, device_placement=[True, False])

    # DDP snapshots this list at construction for both init and pre-forward broadcasts.
    model._ddp_params_and_buffers_to_ignore = set(ignored or ()) | set(fallback)
    try:
        wrapped, optimizer = accelerator.prepare(model, optimizer, device_placement=[True, False])
    finally:
        if ignored is None:
            del model._ddp_params_and_buffers_to_ignore
        else:
            model._ddp_params_and_buffers_to_ignore = ignored

    def sync():
        _broadcast_buffers((model.get_buffer(name) for name in fallback), device)

    def before_forward(ddp, _inputs):
        if ddp.require_forward_param_sync and ddp.broadcast_buffers:
            sync()

    sync()
    wrapped.register_forward_pre_hook(before_forward)
    return wrapped, optimizer

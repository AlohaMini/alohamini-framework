"""FSDP2 placement for native policies, without algorithm-specific execution paths."""

import logging
from dataclasses import replace

import torch
from torch import nn


@torch.no_grad()
def sync_batch_norm_buffers(model, *, ema=None):
    """Use rank zero's BatchNorm running statistics for sharded evaluation and export."""
    import torch.distributed as dist
    from torch.distributed.fsdp import FSDPModule

    if not isinstance(model, FSDPModule) or dist.get_world_size() == 1:
        return
    groups = {}
    for prefix, module in model.named_modules():
        if not isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            continue
        if not module.track_running_stats:
            continue
        for name in ("running_mean", "running_var", "num_batches_tracked"):
            live = getattr(module, name)
            groups.setdefault((live.device, live.dtype), []).append(live)
            if ema is not None:
                shadow = ema.buffers[f"{prefix}.{name}" if prefix else name]
                groups.setdefault((shadow.device, shadow.dtype), []).append(shadow)
    for buffers in groups.values():
        flat = torch.cat([buffer.reshape(-1) for buffer in buffers])
        dist.broadcast(flat, src=0)
        if dist.get_rank() != 0:
            chunks = flat.split([buffer.numel() for buffer in buffers])
            for buffer, chunk in zip(buffers, chunks, strict=True):
                buffer.copy_(chunk.view_as(buffer))


def gathered_parameter_dtypes(model, param_dtype):
    """Yield parameters and their effective all-gather dtype before sharding."""
    fp32 = {
        id(p)
        for module in model.modules()
        if getattr(module, "_fsdp_keep_fp32", False)
        for p in module.parameters()
    }
    for parameter in model.parameters():
        if parameter.is_floating_point():
            dtype = torch.float32 if id(parameter) in fp32 else (param_dtype or parameter.dtype)
            yield parameter, dtype


def sharding_units(model, preferred=()):
    """Prefer declared blocks; otherwise shard called projections and normalizers.

    Functional transformer implementations may bypass decoder-layer.forward, so
    their Linear/Conv calls are valid boundaries even without block declarations.
    MultiheadAttention accesses out_proj.weight directly and must stay one unit.
    Shared parameters stay with their common ancestor (normally the policy root).
    A module that computes explicitly in FP32 can set _fsdp_keep_fp32 on its
    called forward boundary. Claim it before an enclosing compute-precision block.
    """
    primitive = (
        nn.Linear,
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.ConvTranspose1d,
        nn.ConvTranspose2d,
        nn.ConvTranspose3d,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.MultiheadAttention,
    )
    owners = {}
    for module in model.modules():
        for param in module.parameters(recurse=False):
            owners.setdefault(id(param), set()).add(module)
    claimed, units = set(), []

    def locally_owned(module):
        members = set(module.modules())
        parameters = [p for p in module.parameters() if id(p) not in claimed]
        return parameters, bool(parameters) and all(owners[id(p)] <= members for p in parameters)

    def eligible(module):
        parameters, owned = locally_owned(module)
        return owned and len({p.dtype for p in parameters if p.requires_grad}) <= 1

    def add(module):
        units.append(module)
        claimed.update(id(p) for p in module.parameters())

    fp32_units = set()
    for module in reversed(list(model.modules())):
        if module is model or not getattr(module, "_fsdp_keep_fp32", False):
            continue
        if not eligible(module):
            raise ValueError(
                f"FP32 FSDP2 unit {type(module).__name__} needs locally owned parameters "
                "with one trainable storage dtype"
            )
        add(module)
        fp32_units.add(module)

    def visit(module, *, allow_primitive=True, excluded_dtype=None):
        if module in fp32_units:
            return
        declared = type(module).__name__ in preferred
        atomic = isinstance(module, nn.MultiheadAttention)
        if module is not model and (declared or atomic) and eligible(module):
            add(module)
            return
        if module is not model and declared:
            parameters, owned = locally_owned(module)
            trainable = [p for p in parameters if p.requires_grad]
            dtypes = {p.dtype for p in trainable}
            if owned and len(dtypes) > 1:
                # Claim nested declared/atomic units (e.g. FP32 RMSNorm) first so
                # the enclosing block can stay one unit instead of shattering into
                # per-Linear primitives.
                for child in module.children():
                    visit(child, allow_primitive=False)
                if eligible(module):
                    add(module)
                    return
                parameters, owned = locally_owned(module)
                trainable = [p for p in parameters if p.requires_grad]
                dtypes = {p.dtype for p in trainable}
                if owned and len(dtypes) > 1:
                    counts = {}
                    for param in trainable:
                        counts[param.dtype] = counts.get(param.dtype, 0) + param.numel()
                    dominant = max(counts, key=counts.get)
                    for child in module.children():
                        visit(child, allow_primitive=True, excluded_dtype=dominant)
                    if eligible(module):
                        add(module)
                        return
        for child in module.children():
            visit(child, allow_primitive=allow_primitive, excluded_dtype=excluded_dtype)
        is_primitive = allow_primitive and isinstance(module, primitive)
        if module is not model and (declared or is_primitive):
            if excluded_dtype is not None and not declared:
                parameters, _ = locally_owned(module)
                trainable_dtypes = {p.dtype for p in parameters if p.requires_grad}
                if excluded_dtype in trainable_dtypes:
                    return
            if eligible(module):
                add(module)

    visit(model)
    remaining = [p for p in model.parameters() if id(p) not in claimed and p.requires_grad]
    if len({p.dtype for p in remaining}) > 1:
        raise ValueError(
            "FSDP2 root has mixed trainable dtypes; declare the called normalization/"
            "projection modules in fsdp_classes so each unit has one trainable dtype"
        )
    return units


def _configure_sequential_prefetch(model, declared_types, *, reshard_after_forward):
    """Overlap adjacent FSDP2 all-gathers across uniform sequential ModuleList stacks."""
    from torch.distributed.fsdp import FSDPModule

    for name, module in model.named_modules():
        if not isinstance(module, nn.ModuleList) or len(module) < 2:
            continue
        leaf = name.rsplit(".", 1)[-1].lower()
        if "expert" in leaf:
            continue
        items = list(module)
        types = [declared_types.get(id(item)) for item in items]
        if any(t is None for t in types) or len(set(types)) != 1:
            continue
        if not all(isinstance(item, FSDPModule) for item in items):
            continue
        for current, following in zip(items[:-1], items[1:], strict=True):
            current.set_modules_to_forward_prefetch([following])
            if reshard_after_forward:
                following.set_modules_to_backward_prefetch([current])


def prepare_sharded_model(
    model, optimizer, *, preferred=(), mp_policy=None, reshard_after_forward=True
):
    """Shard one CPU unit at a time and keep optimizer references and native dtypes."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.distributed.tensor import Shard

    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("Construct the FSDP2 model on CPU before preparing it")
    names = {id(p): name for name, p in model.named_parameters()}
    groups = [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    units = sharding_units(model, preferred)
    declared_types = {
        id(module): type(module).__name__ for module in units if type(module).__name__ in preferred
    }
    # fully_shard replaces Parameters with DTensors. Keeping the old Parameters
    # in optimizer groups retains their full CUDA storage until every unit has
    # been processed, defeating CPU-to-shard initialization for large models.
    # Rebind groups by name below, after all replacements are complete.
    if optimizer.state:
        raise ValueError("Prepare FSDP before initializing or restoring optimizer state")
    for group in optimizer.param_groups:
        group["params"] = []
    if mp_policy is None:
        mp_policy = MixedPrecisionPolicy(reduce_dtype=torch.float32, cast_forward_inputs=False)
    fp32_policy = replace(mp_policy, param_dtype=torch.float32)
    if getattr(model, "_fsdp_keep_fp32", False):
        mp_policy = fp32_policy
    world_size = torch.distributed.get_world_size()

    def placement(parameter):
        # A one-row embedding would leave empty dim-0 shards. Prefer an evenly
        # divisible dimension when available, including positional/camera tokens.
        if parameter.shape[0] < world_size:
            for dimension, size in enumerate(parameter.shape):
                if size >= world_size and size % world_size == 0:
                    return Shard(dimension)
        return Shard(0)

    for module in units:
        fully_shard(
            module,
            reshard_after_forward=reshard_after_forward,
            mp_policy=fp32_policy if getattr(module, "_fsdp_keep_fp32", False) else mp_policy,
            shard_placement_fn=placement,
        )
    fully_shard(
        model,
        reshard_after_forward=False,
        mp_policy=mp_policy,
        shard_placement_fn=placement,
    )
    _configure_sequential_prefetch(
        model, declared_types, reshard_after_forward=reshard_after_forward
    )
    # Parameters are already local CUDA shards. Run normal device hooks as well:
    # some policies own frozen runtime assets outside their registered state.
    model.to(device=torch.device("cuda", torch.cuda.current_device()))
    parameters = dict(model.named_parameters())
    for group, group_names in zip(optimizer.param_groups, groups, strict=True):
        group["params"] = [parameters[name] for name in group_names]
    logging.getLogger(__name__).info("FSDP2: %d compute units plus policy root", len(units))
    return model

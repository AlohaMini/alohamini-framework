"""Accelerate execution; checkpoints are taken only between complete updates."""

import importlib
import math
import os
from contextlib import nullcontext
from datetime import timedelta
from itertools import islice

import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.state import AcceleratorState, GradientState, PartialState
from accelerate.utils import (
    DistributedDataParallelKwargs,
    DistributedType,
    FullyShardedDataParallelPlugin,
    GradientAccumulationPlugin,
    InitProcessGroupKwargs,
    gather_object,
    patch_environment,
)
from packaging.version import Version

from alohamini.learning.data_index import batches_per_epoch
from alohamini.learning.metrics import MetricAccumulator, accumulation_dtype
from alohamini.learning.precision import reduction_device
from alohamini.learning.training_state import EpisodeAwareSampler


def validate_local_workers(processes, device):
    """Validate local launch capacity before creating run files or a process group."""
    if type(processes) is not int or processes < 1:
        raise ValueError("num_processes must be a positive integer")
    if str(device).split(":")[0] == "npu" and not hasattr(torch, "npu"):
        try:
            importlib.import_module("torch_npu")
        except ImportError as exc:
            raise RuntimeError(
                "Ascend training requires a matching torch_npu and CANN installation"
            ) from exc
    device = torch.device(device)
    if device.type == "mps":
        if processes != 1:
            raise ValueError("MPS training requires num_processes=1; DDP/FSDP2 require CUDA or CPU")
        if not torch.backends.mps.is_available():
            raise ValueError(
                "MPS unavailable: use native arm64 Python/PyTorch on a supported macOS "
                "and Metal GPU, or select policy.device=cpu explicitly"
            )
    if device.type in ("cuda", "npu"):
        runtime = torch.get_device_module(device)
        unit = "NPU" if device.type == "npu" else "GPU"
        available = runtime.device_count()
        if not runtime.is_available() or processes > available:
            raise ValueError(
                f"Requested {processes} {device.type.upper()} worker(s), "
                f"but only {available} {unit}(s) are visible; "
                f"distributed training requires one visible {unit} per local worker"
            )
        if processes == 1 and device.index is not None and device.index >= available:
            raise ValueError(f"Requested {device}, but only {available} {unit}(s) are visible")


class Execution:
    def __init__(
        self,
        device,
        precision="none",
        backend="ddp",
        *,
        fsdp_gather_dtype=None,
        fsdp_reduce_dtype="float32",
        fsdp_reshard_after_forward=True,
        fsdp_grad_sync="microbatch",
    ):
        if backend not in ("ddp", "fsdp2"):
            raise ValueError("distributed_backend must be ddp or fsdp2")
        self.sharded = backend == "fsdp2"
        if precision not in ("none", "bfloat16", "float16"):
            raise ValueError("mixed_precision must be none, bfloat16 or float16")
        if fsdp_gather_dtype is None:
            fsdp_gather_dtype = "compute" if self.sharded else "preserve"
        if fsdp_gather_dtype not in ("preserve", "compute"):
            raise ValueError("fsdp_gather_dtype must be preserve or compute")
        if fsdp_gather_dtype == "compute" and not self.sharded:
            raise ValueError("fsdp_gather_dtype=compute requires distributed_backend=fsdp2")
        if fsdp_reduce_dtype not in ("float32", "compute"):
            raise ValueError("fsdp_reduce_dtype must be float32 or compute")
        if fsdp_reduce_dtype == "compute" and not self.sharded:
            raise ValueError("fsdp_reduce_dtype=compute requires distributed_backend=fsdp2")
        if type(fsdp_reshard_after_forward) is not bool:
            raise ValueError("fsdp_reshard_after_forward must be a boolean")
        if not fsdp_reshard_after_forward and not self.sharded:
            raise ValueError("fsdp_reshard_after_forward=false requires distributed_backend=fsdp2")
        if fsdp_grad_sync not in ("microbatch", "step"):
            raise ValueError("fsdp_grad_sync must be microbatch or step")
        if fsdp_grad_sync == "step" and not self.sharded:
            raise ValueError("fsdp_grad_sync=step requires distributed_backend=fsdp2")
        self.fsdp_reshard_after_forward = fsdp_reshard_after_forward
        self.fsdp_grad_sync = fsdp_grad_sync
        for flag in (
            "ACCELERATE_USE_DEEPSPEED",
            "ACCELERATE_USE_MEGATRON_LM",
            "ACCELERATE_USE_PARALLELISM_CONFIG",
        ):
            if os.environ.get(flag, "false").lower() == "true":
                raise ValueError(
                    f"{flag} is not supported; use single-device, DDP or supported FSDP2 policies"
                )
        if os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true" and not self.sharded:
            raise ValueError("Use distributed_backend=fsdp2 to enable FSDP training")
        if self.sharded and (str(device).split(":")[0] != "cuda" or "LOCAL_RANK" not in os.environ):
            raise ValueError("FSDP2 requires CUDA and a torchrun launch; use --background")
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(self.world_size)))
        if torch.device(device).type == "mps" and self.world_size != 1:
            raise ValueError("MPS training requires WORLD_SIZE=1; distributed MPS is unsupported")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if not 0 <= self.rank < self.world_size or not 0 <= local_rank < self.local_world_size:
            raise ValueError("Invalid distributed rank configuration")
        validate_local_workers(self.local_world_size, device)
        self.device = torch.device(device)
        if self.device.type in ("cuda", "npu"):
            runtime = torch.get_device_module(self.device)
            if self.world_size > 1:
                self.device = torch.device(self.device.type, local_rank)
            elif self.device.index is None:
                self.device = torch.device(self.device.type, runtime.current_device())
            runtime.set_device(self.device)
        if precision == "float16" and self.device.type not in ("cuda", "mps"):
            raise ValueError("float16 training requires CUDA or MPS GradScaler")
        if (
            self.device.type == "mps"
            and precision == "bfloat16"
            and not torch.backends.mps.is_macos_or_newer(14, 0)
        ):
            raise ValueError("MPS bfloat16 requires macOS 14+; select mixed_precision=none")
        self.precision = precision
        self.owns_group = (self.world_size > 1 or self.sharded) and not dist.is_initialized()
        plugin = None
        if self.sharded:
            from torch.distributed.fsdp import MixedPrecisionPolicy

            compute_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(precision)
            param_dtype = compute_dtype if fsdp_gather_dtype == "compute" else None
            reduce_dtype = torch.float32 if fsdp_reduce_dtype == "float32" else compute_dtype
            self.fsdp_precision = MixedPrecisionPolicy(
                param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=False
            )
            plugin = FullyShardedDataParallelPlugin(
                fsdp_version=2,
                auto_wrap_policy="NO_WRAP",
                reshard_after_forward=self.fsdp_reshard_after_forward,
                cpu_offload=False,
                cpu_ram_efficient_loading=False,
                activation_checkpointing=False,
                mixed_precision_policy=self.fsdp_precision,
            )
        # Respect the explicit device, including cuda:N, instead of auto-selecting GPU 0.
        # Accelerate stores these process-wide. An embedded caller may have
        # constructed some of them before starting this training run.
        self._owned_states = [
            state for state in (GradientState, AcceleratorState, PartialState)
            if not state._shared_state
        ]
        with patch_environment(
            ACCELERATE_TORCH_DEVICE=str(self.device),
            ACCELERATE_USE_FSDP=str(self.sharded).lower(),
        ):
            self.accelerator = Accelerator(
                fsdp_plugin=plugin,
                cpu=self.device.type == "cpu",
                mixed_precision={"none": "no", "bfloat16": "bf16", "float16": "fp16"}[precision],
                # Losses already carry global valid-target/sample weights. Dividing
                # again by the number of microbatches would shrink the gradients.
                gradient_accumulation_plugin=GradientAccumulationPlugin(
                    num_steps=1, adjust_scheduler=False, sync_with_dataloader=False
                ),
                step_scheduler_with_optimizer=False,
                dynamo_backend="no",
                kwargs_handlers=[
                    DistributedDataParallelKwargs(find_unused_parameters=True),
                    InitProcessGroupKwargs(
                        backend=(
                            {"cuda": "nccl", "npu": "hccl"}.get(self.device.type, "gloo")
                            if self.world_size > 1 or self.sharded
                            else None
                        ),
                        timeout=timedelta(minutes=5),
                    ),
                ],
            )
        if (
            self.accelerator.distributed_type
            not in (
                (DistributedType.FSDP,)
                if self.sharded
                else (
                    DistributedType.NO,
                    DistributedType.MULTI_CPU,
                    DistributedType.MULTI_GPU,
                    DistributedType.MULTI_NPU,
                )
            )
            or self.accelerator.device != self.device
            or self.accelerator.num_processes != self.world_size
            or self.accelerator.process_index != self.rank
        ):
            raise ValueError(
                "Accelerate runtime differs from this run; start a fresh training process"
            )
        self.scaler = self.accelerator.scaler
        self._preparation_group = None

    @property
    def main(self):
        return self.accelerator.is_main_process

    def close(self):
        try:
            if self._preparation_group is not None:
                dist.destroy_process_group(self._preparation_group)
                self._preparation_group = None
            if self.owns_group:
                self.accelerator.end_training()
        finally:
            self.accelerator.free_memory()
            for state in self._owned_states:
                state._reset_state()
            self._owned_states.clear()

    def barrier(self):
        if self.accelerator.distributed_type == DistributedType.MULTI_CPU:
            # Accelerate 1.15 passes local rank as a GPU device ID even for Gloo.
            # On a CUDA-capable CPU-training host that can select a nonexistent GPU.
            dist.barrier()
        else:
            self.accelerator.wait_for_everyone()

    @torch.no_grad()
    def synchronize_evaluation_buffers(self, model):
        """Use the checkpoint writer's buffers for evaluation on every replica."""
        if self.world_size < 2:
            return
        from alohamini.learning.buffers import synchronize_persistent_buffers

        synchronize_persistent_buffers(model, self.device)

    def gather(self, value):
        return gather_object([value])

    def main_process_call(self, function, *, label, timeout_s=3600):
        """Run writer-only work once; share its CPU result or failure with every rank.

        Use a separate Gloo group: dataset scans can exceed the training group's
        five-minute timeout, and inspection reports/statistics need no GPU memory.
        Every rank must call this in the same order. Results are run-local only.
        The first call sets the preparation group's timeout for this run.
        """
        if type(timeout_s) is not int or timeout_s < 1:
            raise ValueError("dataset_preparation_timeout_s must be a positive integer")
        if self.world_size == 1:
            return function()
        if self._preparation_group is None:
            self._preparation_group = dist.new_group(
                backend="gloo", timeout=timedelta(seconds=timeout_s)
            )
        payload = [None]
        error = None
        if self.main:
            try:
                payload[0] = (True, function())
            except Exception as exc:
                error = exc
                payload[0] = (False, f"{type(exc).__name__}: {exc}")
        dist.broadcast_object_list(payload, src=0, group=self._preparation_group)
        success, value = payload[0]
        if not success:
            if error is not None:
                raise error
            raise RuntimeError(f"{label} failed on rank 0: {value}")
        return value

    def prepare(self, model, optimizer, *, gradient_accumulation_steps=None):
        if self.sharded:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                set_model_state_dict,
            )
            from torch.distributed.fsdp import register_fsdp_forward_method

            from alohamini.learning.sharding import gathered_parameter_dtypes, prepare_sharded_model
            from alohamini.policies.registry import algorithm

            reduce_dtype = self.fsdp_precision.reduce_dtype
            param_dtype = self.fsdp_precision.param_dtype
            if (
                self.fsdp_grad_sync == "step"
                and self.world_size > 1
                and gradient_accumulation_steps != 1
                and reduce_dtype is not None
                and Version(torch.__version__) < Version("2.15")
                and any(
                    p.requires_grad and dtype != reduce_dtype
                    for p, dtype in gathered_parameter_dtypes(model, param_dtype)
                )
            ):
                # Older FSDP2 combines accumulated and fresh gradients before casting
                # them, which fails when a parameter is first used on the final microbatch.
                raise ValueError(
                    "FSDP2 step gradient sync with different parameter and reduction dtypes "
                    "requires PyTorch 2.15 or newer; use fsdp_grad_sync=microbatch"
                )

            # All ranks construct on CPU; synchronize rank-zero initialization only
            # after sharding, without materializing the full model on a single GPU.
            initial = model.state_dict() if self.main else {}
            component = algorithm(model.name)
            model = prepare_sharded_model(
                model,
                optimizer,
                preferred=getattr(component, "fsdp_classes", ()),
                mp_policy=self.fsdp_precision,
                reshard_after_forward=self.fsdp_reshard_after_forward,
            )
            model, optimizer = self.accelerator.prepare(model, optimizer)
            set_model_state_dict(
                model,
                initial,
                options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
            )
            for method in ("predict_action_chunk", "predict_parameters"):
                if callable(getattr(model, method, None)):
                    register_fsdp_forward_method(model, method)
            return model, optimizer
        # RankBatchSampler already shards/resumes data. Scheduler steps are counted
        # in successful updates, not batches or ranks. Neither is prepared twice.
        # Optimizer.load_state_dict already places moments correctly and keeps
        # non-capturable Adam step counters on CPU, just like a fresh optimizer.
        if self.world_size > 1:
            from alohamini.learning.buffers import prepare_ddp

            return prepare_ddp(model, optimizer, self.accelerator, self.device)
        return self.accelerator.prepare(model, optimizer, device_placement=[True, False])

    def distributed_checkpoint(self, path, model, optimizer, *, load=False, ema=None):
        """Collective sharded model/optimizer I/O; platform RNG is saved separately."""
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_state_dict,
            set_model_state_dict,
            set_optimizer_state_dict,
        )

        raw_optimizer = optimizer.optimizer
        model_state, optimizer_state = get_state_dict(model, raw_optimizer)
        state = {"model": model_state, "optimizer": optimizer_state}
        if ema is not None:
            state["ema"] = ema.state_dict()
        if load:
            reader = dcp.FileSystemReader(path)
            metadata = reader.read_metadata()
            # Optimizers allocate slots lazily. Trainable parameters outside the
            # active loss graph legitimately have none (e.g. Flow's final VLM
            # output projections). A fresh get_state_dict initializes all slots;
            # load exactly the saved set and drop those dummy entries again.
            saved = {
                parts[2]
                for parts in metadata.planner_data.values()
                if tuple(parts[:2]) == ("optimizer", "state") and len(parts) > 2
            }
            slots = state["optimizer"]["state"]
            if not saved <= slots.keys():
                raise ValueError("Checkpoint optimizer parameters differ from the current model")
            state["optimizer"]["state"] = {name: slots[name] for name in slots if name in saved}
            dcp.load(state, storage_reader=reader)
            set_model_state_dict(model, state["model"])
            set_optimizer_state_dict(
                model,
                raw_optimizer,
                optim_state_dict=state["optimizer"],
                options=StateDictOptions(strict=False),
            )
            if ema is not None:
                ema.load_state_dict(state["ema"])
        else:
            dcp.save(state, checkpoint_id=path)

    def autocast(self):
        return self.accelerator.autocast()

    def update(
        self,
        model,
        batches,
        optimizer,
        clip,
        processor,
        *,
        reduction,
        metric_specs=(),
        ema=None,
        module_probe=None,
    ):
        """Execute algorithm-declared loss means over one global update window.

        The algorithm supplies each loss term's denominator and batch weight key.
        DDP/FSDP average gradients, hence the world-size factor. No activations
        are retained across microbatches and no loss-specific fields are assumed.
        """
        model.train()
        optimizer.zero_grad(set_to_none=True)
        local_counts = [reduction(batch) for batch in batches]
        keys = tuple(local_counts[0])
        if not keys or any(tuple(counts) != keys for counts in local_counts):
            raise ValueError("Loss reduction terms must be identical across microbatches")
        rows = [[counts[key] for key in keys] for counts in local_counts]
        if any(not math.isfinite(value) or value < 0 for row in rows for value in row):
            raise ValueError("Loss denominators must be finite and nonnegative")
        acc_device = reduction_device(self.device)
        acc_dtype = accumulation_dtype(self.device)
        if self.world_size == 1:
            totals_cpu = [sum(row[i] for row in rows) for i in range(len(keys))]
            if not any(total > 0 for total in totals_cpu):
                raise ValueError("At least one loss term needs a positive global denominator")
            weights = [
                [row[i] / totals_cpu[i] if totals_cpu[i] > 0 else 0.0 for i in range(len(keys))]
                for row in rows
            ]
        else:
            counts = torch.tensor(rows, device=acc_device, dtype=acc_dtype)
            totals = self.accelerator.reduce(counts.sum(0), reduction="sum")
            # An optional objective can have no valid targets in an update (e.g. a
            # frequency loss that excludes incomplete chunks). Its contribution is zero.
            ratios = self.world_size * counts / torch.where(totals > 0, totals, 1)
            totals_cpu, *weights = torch.cat((totals[None], ratios)).tolist()
            if not any(total > 0 for total in totals_cpu):
                raise ValueError("At least one loss term needs a positive global denominator")
        metrics = torch.zeros((), device=acc_device, dtype=acc_dtype)
        diagnostics = MetricAccumulator(metric_specs, device=self.device)
        finite = torch.ones((), device=acc_device, dtype=torch.int32)
        defer_fsdp_sync = (
            self.sharded
            and self.world_size > 1
            and self.fsdp_grad_sync == "step"
            and len(batches) > 1
        )
        raw_sharded = self.accelerator.unwrap_model(model) if defer_fsdp_sync else None
        try:
            for index, raw in enumerate(batches):
                batch = processor(raw)
                batch.update(zip(keys, weights[index], strict=True))
                is_last = index == len(batches) - 1
                if defer_fsdp_sync:
                    raw_sharded.set_requires_gradient_sync(is_last)
                    raw_sharded.set_is_last_backward(is_last)
                synchronize = (
                    nullcontext()
                    if is_last or self.world_size == 1 or self.sharded
                    else self.accelerator.no_sync(model)
                )
                with synchronize, self.autocast():
                    loss, outputs = model(batch)
                    diagnostics.add(outputs, raw, local_counts[index])
                    finite = finite & torch.isfinite(loss).to(acc_device, dtype=torch.int32)
                    metrics += loss.detach().to(acc_device, dtype=acc_dtype)
                    self.accelerator.backward(loss)
        finally:
            if defer_fsdp_sync:
                raw_sharded.set_requires_gradient_sync(True)
                raw_sharded.set_is_last_backward(True)
        # All entries are sums over the same ranks. Gradient norms have different
        # reduction semantics and are computed separately during clipping below.
        summary = torch.stack((metrics, finite.to(metrics.dtype)))
        report = torch.cat((summary[None], diagnostics.totals))
        if self.world_size > 1:
            report = self.accelerator.reduce(report, reduction="sum")
        (loss_sum, finite_ranks), *metric_rows = report.tolist()
        if finite_ranks != self.world_size:
            optimizer.zero_grad(set_to_none=True)
            raise RuntimeError("Non-finite loss; no optimizer step performed")
        if module_probe is not None:
            snapshots = module_probe.capture(self.scaler.get_scale() if self.scaler else 1.0)
        norm = self.accelerator.clip_grad_norm_(
            model.parameters(),
            clip if clip > 0 else float("inf"),
        )
        norm_value = norm.item()
        if self.scaler is None and not math.isfinite(norm_value):
            raise RuntimeError("Non-finite gradients; no optimizer step performed")
        optimizer.step()
        applied = not optimizer.step_was_skipped
        measurements = (
            module_probe.measure(snapshots) if module_probe is not None and applied else {}
        )
        optimizer.zero_grad(set_to_none=True)
        raw_model = self.accelerator.unwrap_model(model)
        if applied and callable(getattr(raw_model, "update", None)):
            raw_model.update()
        if applied and ema is not None:
            ema.update(raw_model)
        return dict(
            loss=loss_sum / self.world_size,
            grad_norm=norm_value if math.isfinite(norm_value) else None,
            lr=optimizer.param_groups[0]["lr"],
            optimizer_step=applied,
            **measurements,
            **diagnostics.summarize(metric_rows),
        )


class RankBatchSampler:
    """Deterministic epoch shuffling; resume by consumed batches, not worker prefetch.

    For DDP only, pad the final global batch by repeating its epoch's first
    samples (or drop it explicitly). Every rank has the same batch count.
    Single-process partial batches retain the previous trainer's behavior.
    """

    def __init__(self, size, batch_size, seed, rank=0, world_size=1, drop_last=False, consumed=0):
        self.size, self.batch_size = size, batch_size
        self.rank, self.world_size, self.drop_last = rank, world_size, drop_last
        self.sampler = EpisodeAwareSampler([0], [size], shuffle=True, seed=seed)
        self.batches = batches_per_epoch(size, batch_size, world_size, drop_last)
        self.epoch, self.offset = divmod(consumed, self.batches)

    def __len__(self):
        return self.batches

    def __iter__(self):
        self.sampler.set_epoch(self.epoch)
        order = iter(self.sampler)
        offset = self.offset
        self.epoch += 1
        self.offset = 0
        return self._batches(order, offset)

    def _batches(self, order, offset):
        """Retain the original shuffle while holding only one batch of Python indices."""
        width = self.batch_size * self.world_size
        prefix = []
        for number in range(self.batches):
            batch = list(islice(order, width))
            if not number:
                prefix = batch.copy()
            if self.world_size > 1 and not self.drop_last:
                missing = width - len(batch)
                batch.extend(prefix[i % len(prefix)] for i in range(missing))
            if number >= offset:
                start = self.rank * self.batch_size
                yield batch[start : start + self.batch_size]

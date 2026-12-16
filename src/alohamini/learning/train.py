# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local policy training, adapted from lerobot.scripts.lerobot_train.

Retains policy presets and epoch sampling, with shared optimizer creation,
Accelerate DDP/AMP, accumulation and resumable per-rank state. Dataset/policy factories
use AlohaMini interfaces; no Hub or robot connection.
"""

import json
import logging
import os
import random
import shlex
import subprocess
import sys
import time
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from pprint import pformat

if __name__ == "__main__":
    from alohamini.environment import runtime_environment

    # Report drift before importing the optional learning frameworks.
    with runtime_environment(["train", *sys.argv[1:]]):
        pass

import numpy as np
import torch
from accelerate import __version__ as accelerate_version

from alohamini.filesystem import lock_file
from alohamini.learning.action_fields import configure_action_fields
from alohamini.learning.checkpoint import (
    initialize_policy,
    read_checkpoint,
    validate_pretrained,
)
from alohamini.learning.data import AlohaMiniDataset, DatasetInspection
from alohamini.learning.data_fields import prepare_fields
from alohamini.learning.data_index import batches_per_epoch
from alohamini.learning.diagnostics import (
    BoundedJsonlWriter,
    FixedTrainSubset,
    ModuleUpdates,
    diagnostic_options,
    environment_fingerprint,
    trainability,
)
from alohamini.learning.ema import EMAManager, validate_ema_setup
from alohamini.learning.execution import Execution, RankBatchSampler, validate_local_workers
from alohamini.learning.loading import loader_options, make_loader, resolve_data_pipeline
from alohamini.learning.logging import (
    TrainingProgress,
    consumed_samples,
    format_big_number,
    log_stage,
    training_logging,
)
from alohamini.learning.metrics import MetricAccumulator, accumulation_dtype, format_metrics
from alohamini.learning.optim import make_optimizer_and_scheduler, resolve_optimization
from alohamini.learning.policy import (
    NativePolicy,
    make_policy,
    make_processor,
    predict_physical_batch,
)
from alohamini.learning.precision import (
    reduction_device,
    resolve_tf32,
    tf32_context,
    validate_trainable_dtype,
)
from alohamini.learning.resources import prepare_training
from alohamini.learning.statistics import sample_arguments, training_statistics, write_statistics
from alohamini.learning.streaming import StreamingBatchSampler
from alohamini.learning.train_config import resolve_dataset_options, validate_training_budget
from alohamini.learning.training_state import (
    load_training_checkpoint,
    restore_rng,
    rng_state,
    save_training_checkpoint,
)
from alohamini.learning.validation import (
    EvaluationBatchSampler,
    evaluate_loss,
    is_padding_batch,
    loss_denominators,
    timed_batches,
)
from alohamini.paths import WorkspacePaths
from alohamini.policies.registry import algorithm

# Keep the package logger when launched with ``python -m`` (__name__ == "__main__").
logger = logging.getLogger("alohamini.learning.train")


def launch_training(settings):
    """Launch a detached local trainer with exclusive config/log/PID files."""
    validate_training_budget(settings)
    diagnostic_options(settings)
    validate_ema_setup(settings)
    validate_trainable_dtype(settings.get("trainable_dtype", "preserve"))
    resolve_tf32(settings)
    paths = WorkspacePaths()
    processes = settings.get("num_processes", 1)
    validate_local_workers(processes, settings.get("device", "cuda"))
    settings = prepare_training(settings).settings
    if "num_epochs" in settings:
        settings.pop("steps", None)
    run = (
        Path(settings["output_dir"]).expanduser().resolve()
        if settings.get("output_dir")
        else paths.run(settings["run_name"])
    )
    if run.exists() and not settings.get("resume"):
        raise FileExistsError(run)
    settings["output_dir"] = str(run)
    directory = paths.logs / "training"
    directory.mkdir(parents=True, exist_ok=True)
    label = run.name + (f"_resume_{time.time_ns()}" if settings.get("resume") else "")
    config_path = directory / f"{label}.json"
    log_path = directory / f"{label}.log"
    pid_path = directory / f"{label}.pid"
    if any(p.exists() for p in (config_path, log_path, pid_path)):
        raise FileExistsError("Training launch files already exist; choose a new run_name")
    with config_path.open("x") as stream:
        json.dump(settings, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with log_path.open("xb") as stream:
        command = [sys.executable, "-u", "-m", "alohamini.learning.train"]
        if processes > 1 or settings.get("distributed_backend") == "fsdp2":
            command = [
                sys.executable,
                "-u",
                "-m",
                "torch.distributed.run",
                "--standalone",
                # This launcher starts local workers; use the loopback address
                # directly instead of resolving the machine hostname.
                "--local-addr=127.0.0.1",
                f"--nproc_per_node={processes}",
                "-m",
                "alohamini.learning.train",
            ]
        process = subprocess.Popen(
            [*command, "--config", str(config_path), "--foreground"],
            env={**os.environ, "ALOHAMINI_TRAIN_CONSOLE": log_path.name},
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    with pid_path.open("x") as stream:
        stream.write(f"{process.pid}\n")
    return {
        "pid": process.pid,
        "log": str(log_path),
        "pid_file": str(pid_path),
        "config": str(config_path),
        "output_dir": str(run),
        "checkpoint": str(run / "checkpoint"),
    }


def offline_evaluate(
    policy,
    samples,
    *,
    batch_size=8,
    num_workers=0,
    prefetch_factor=4,
    persistent_workers=True,
    log_freq=50,
    loader=None,
    reduce=None,
):
    """Physical-unit MAE per dimension, excluding padding; no robot connection.

    Predicts independent chunks, not a closed-loop task success rate. Execution
    scaling is included so reported outputs match the checkpoint's action meaning.
    """
    transform = getattr(samples, "field_transform", None)
    if transform is not None and (
        getattr(policy, "field_transform", None) is None
        or transform.configuration != policy.field_transform.configuration
    ):
        raise ValueError("Offline dataset field transforms differ from checkpoint")
    if (
        samples.info.get("robot_metadata") != policy.source.get("robot_metadata")
        or samples.info.get("training_only") != policy.source.get("training_only")
        or samples.info["features"]["action"] != policy.source["features"]["action"]
        or samples.state != policy.manifest["state"]
        or samples.cameras != policy.manifest["cameras"]
        or samples.image_size != tuple(policy.manifest["image_size"])
        or getattr(samples, "image_resize_mode", "stretch")
        != policy.manifest.get("image_resize_mode", "stretch")
        or getattr(samples, "image_pad_value", 0.0) != policy.manifest.get("image_pad_value", 0.0)
        or samples.info["fps"] != policy.fps
        or (samples.selection.feature if samples.selection else None)
        != policy.manifest["state_feature"]
        or (samples.selection.units if samples.selection else []) != policy.manifest["state_units"]
    ):
        raise ValueError("Offline dataset does not match checkpoint observation/action contract")
    from torch.distributed.fsdp import FSDPModule

    # Sharded collectives require version counters for gathered parameters.
    grad_context = torch.no_grad if isinstance(policy.model, FSDPModule) else torch.inference_mode
    policy.reset()

    def predict(batch):
        # Offline chunks are independent observations, not a shared task phase.
        policy.reset()
        with grad_context(), policy.inference_context():
            prepared = policy.processor(policy.fixed_input(batch))
            return policy.predict_prepared_actions(prepared).cpu()

    device = next(policy.model.parameters()).device
    if loader is None:
        loader = make_loader(
            samples,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            generator=torch.Generator().manual_seed(0),
        )
    return _offline_evaluate_chunks(
        samples,
        predict,
        policy.names,
        action_fields=getattr(policy, "action_fields", None),
        action_window=_evaluation_window(getattr(policy, "algorithm", None), policy.model),
        batch_size=batch_size,
        loader=loader,
        device=device,
        log_freq=log_freq,
        reduce=reduce,
    )


def _evaluation_window(component, model):
    select = getattr(component, "evaluation_action_slice", None)
    return select(model.config) if select else slice(None)


def _offline_evaluate_chunks(
    samples,
    predict,
    names,
    *,
    action_fields=None,
    action_window=slice(None),
    batch_size,
    loader=None,
    device="cpu",
    log_freq=50,
    reduce=None,
):
    """Aggregate physical-unit residuals over valid action targets and horizons."""
    total = None
    if action_fields is not None:
        if tuple(names) != action_fields.names:
            raise ValueError("Evaluation action order differs from checkpoint")
        names = action_fields.active_names
    offsets = samples.delta_indices.get("action")
    if offsets is not None:
        offsets = offsets[action_window]
    if loader is None:
        loader = make_loader(samples, device=device, batch_size=batch_size)
    batches = timed_batches(
        loader,
        device=device,
        label="Offline MAE",
        log_freq=log_freq,
        action_offsets=offsets,
        action_window=action_window,
    )
    for number, batch in enumerate(batches):
        mask = ~batch["action_is_pad"][:, action_window]
        if offsets is not None:
            mask = mask & (torch.tensor(offsets) >= 0)[None]
        predicted = predict(batch)
        targets = batch.get("_recorded_action", batch["action"])[:, action_window]
        if action_fields is not None:
            targets = action_fields.project(targets)
        if predicted.shape != targets.shape:
            raise ValueError("Evaluation chunk_size must match checkpoint")
        if total is None:
            # Residuals and prediction/target moments share the same valid steps and reduction.
            total = torch.zeros((mask.shape[1], 7 * len(names) + 1), dtype=torch.float64)
        if is_padding_batch(loader, number):
            continue
        prediction = predicted.double().masked_fill(~mask[..., None], 0)
        target = targets.double().masked_fill(~mask[..., None], 0)
        residual = prediction - target
        values = (
            residual.abs(), residual, residual.square(),
            prediction, prediction.square(), target, target.square(),
        )
        for column, value in zip(total[:, :-1].split(len(names), dim=1), values, strict=True):
            column.add_(value.sum(0))
        total[:, -1].add_(mask.sum(0))
    if total is None:
        raise ValueError("Evaluation requires at least one batch")
    if reduce is not None:
        total = reduce(
            total.to(reduction_device(device), dtype=accumulation_dtype(device)),
            reduction="sum",
        ).cpu()
    if not torch.isfinite(total).all():
        raise ValueError("Non-finite residual on a valid action")
    count = int(total[:, -1].sum())
    if not count:
        raise ValueError("Evaluation requires at least one valid action step")

    def channels(values):
        return dict(zip(names, values.tolist(), strict=True))

    absolute, signed, squared, pred, pred2, ref, ref2 = (
        total[:, :-1].sum(0) / count
    ).split(len(names))
    return {
        "valid_action_steps": count,
        "mae_by_action": channels(absolute),
        "bias_by_action": channels(signed),
        "rmse_by_action": channels(squared.sqrt()),
        "prediction_std_by_action": channels((pred2 - pred.square()).clamp_min(0).sqrt()),
        "target_std_by_action": channels((ref2 - ref.square()).clamp_min(0).sqrt()),
        "by_horizon": [
            {
                "index": i,
                "offset": int(offsets[i]) if offsets is not None else None,
                "valid_action_steps": int(row[-1]),
                "mae_by_action": channels(row[: len(names)] / row[-1]),
            }
            for i, row in enumerate(total)
            if row[-1] > 0
        ],
    }


def update_policy(model, batch, optimizer, grad_clip_norm, *, mixed_precision="none"):
    """Single-device branch of the original update_policy, without Accelerator."""
    start_time = time.perf_counter()
    model.train()
    autocast = (
        torch.autocast(next(model.parameters()).device.type, dtype=torch.bfloat16)
        if mixed_precision == "bfloat16"
        else nullcontext()
    )
    with autocast:
        loss, output_dict = model.forward(batch)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss; no optimizer step performed")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        grad_clip_norm if grad_clip_norm > 0 else float("inf"),
        error_if_nonfinite=True,
    )
    optimizer.step()
    optimizer.zero_grad()
    if callable(getattr(model, "update", None)):
        model.update()
    return {
        **{
            k: v.item() if isinstance(v, torch.Tensor) and v.ndim == 0 else v
            for k, v in (output_dict or {}).items()
        },
        "loss": loss.item(),
        "grad_norm": grad_norm.item(),
        "lr": optimizer.param_groups[0]["lr"],
        "update_s": time.perf_counter() - start_time,
    }


def train(settings, *, interaction=None, _torchrun_cli=False):
    validate_training_budget(settings)
    prepared = prepare_training(settings)
    settings = {
        key: value for key, value in prepared.settings.items() if key != "_resolved_weight_sources"
    }
    validate_trainable_dtype(settings.get("trainable_dtype", "preserve"))
    components = algorithm(settings.get("policy", "act"))
    settings = components.apply_preset(settings)
    validate_trainable_dtype(settings.setdefault("trainable_dtype", "preserve"))
    settings["tf32"] = resolve_tf32(settings)
    settings = resolve_dataset_options(resolve_data_pipeline(settings))
    validate_ema_setup(settings)
    if settings.get("deterministic_algorithms"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    backend = settings.get("distributed_backend", "ddp")
    execution = Execution(
        settings.get("device", "cuda"),
        settings.get("mixed_precision", "none"),
        backend,
        fsdp_gather_dtype=settings.get("fsdp_gather_dtype"),
        fsdp_reduce_dtype=settings.get("fsdp_reduce_dtype", "float32"),
        fsdp_reshard_after_forward=settings.get("fsdp_reshard_after_forward", True),
        fsdp_grad_sync=settings.get("fsdp_grad_sync", "microbatch"),
    )
    try:
        if settings.get("num_processes", execution.local_world_size) != execution.local_world_size:
            raise ValueError("Use --background or torchrun to launch the requested num_processes")
        if interaction is not None and execution.world_size != 1:
            raise ValueError("桌面交互训练只支持本机单进程")
        with training_logging(execution.main, training=True), tf32_context(settings["tf32"]):
            logger.info("%s", pformat(settings))
            logger.info("Logs will be saved locally.")
            checkpoint = _train(settings, execution, interaction=interaction, prepared=prepared)
    except BaseException:
        # A failed standalone torchrun worker must exit promptly so the launcher
        # can terminate peers. Embedded callers retain their process and must
        # coordinate failure across ranks before attempting another run.
        if execution.world_size == 1 or not _torchrun_cli:
            try:
                execution.close()
            except Exception:
                logger.exception("Failed to clean up training after a worker error")
        raise
    execution.close()
    return checkpoint


def _train(settings, execution, *, interaction=None, prepared=None):
    """Local offline training with periodic, fully resumable checkpoints."""
    components = (
        prepared.component if prepared is not None else algorithm(settings.get("policy", "act"))
    )
    cfg = components.apply_preset(settings)
    ema_config = validate_ema_setup(cfg)
    probe_every, modules, ref_count = diagnostic_options(cfg)
    cfg["ema"] = asdict(ema_config)
    cfg.setdefault("distributed_backend", "ddp")
    trainable_dtype = validate_trainable_dtype(cfg.setdefault("trainable_dtype", "preserve"))
    precision = cfg.get("mixed_precision", "none")
    accumulation = cfg.setdefault("gradient_accumulation_steps", 1)
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer")
    cfg["world_size"] = execution.world_size
    epochs = cfg.get("num_epochs")
    steps, batch_size = cfg.get("steps", 1000), cfg.get("batch_size", 8)
    if type(steps) is not int or steps < 1 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("steps and batch_size must be positive integers")
    seed = cfg.get("seed", 42)
    random.seed(seed + execution.rank)
    np.random.seed(seed + execution.rank)
    torch.manual_seed(seed + execution.rank)
    torch.set_num_threads(cfg.get("cpu_threads", 4))
    device = str(execution.device)
    construction_device = "cpu" if execution.sharded else device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this environment; select cpu explicitly if needed")
    deterministic = cfg.get("cudnn_deterministic", False)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(cfg.get("deterministic_algorithms", False))
    save_freq = cfg.get("save_freq", 20_000)
    keep = cfg.get("keep_last_checkpoints")
    if keep is not None and (type(keep) is not int or keep < 1):
        raise ValueError("keep_last_checkpoints must be a positive integer or null")
    log_freq = cfg.get("log_freq", cfg.get("log_every", 200))
    eval_steps = cfg.get("eval_steps", 0)
    eval_batch_size = cfg.get("eval_batch_size", batch_size)
    eval_log_freq = cfg.get("eval_log_freq", 50)
    for key, number, minimum in (
        ("save_freq", save_freq, 1),
        ("log_freq", log_freq, 0),
        ("eval_steps", eval_steps, 0),
        ("num_workers", cfg.get("num_workers", 0), 0),
        ("eval_batch_size", eval_batch_size, 1),
        ("eval_log_freq", eval_log_freq, 1),
    ):
        if type(number) is not int or number < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    options = deepcopy(
        prepared.options
        if prepared is not None and prepared.options is not None
        else components.options(cfg, device)
    )
    # Resolve rank-local requests while preserving adapters that deliberately
    # construct on CPU before strict initialization and device placement.
    if options.get("device") == cfg.get("device", "cuda"):
        options["device"] = device
    if cfg.get("resume"):
        # Defaults can evolve between runs. Recover the effective model/window
        # before building the dataset, while retaining explicit overrides for validation.
        _, saved_manifest = read_checkpoint(Path(cfg["_checkpoint"]) / "pretrained_model")
        options = {**saved_manifest["config"], **options}
    args, train_episodes, val_episodes = sample_arguments(cfg, components, options)
    root, state = Path(args["root"]), args["state"]
    if eval_steps and not val_episodes:
        raise ValueError("--eval_steps requires held-out --dataset.eval_episodes")
    logger.info("Creating dataset")
    preparation_timeout = cfg.setdefault("dataset_preparation_timeout_s", 3600)

    def inspect_dataset():
        inspection = DatasetInspection()
        if execution.world_size > 1:
            with log_stage(f"Inspecting dataset on rank 0: {root}"):
                inspection.check(root, allow_unused_video_tail=args["allow_unannotated"])
        return inspection

    inspection = execution.main_process_call(
        inspect_dataset, label="Dataset inspection", timeout_s=preparation_timeout
    )
    with log_stage(f"Creating training dataset ({len(train_episodes)} episodes)"):
        samples = AlohaMiniDataset(**args, episodes=train_episodes, inspection=inspection)
    validation = None
    if val_episodes:
        with log_stage(f"Creating validation dataset ({len(val_episodes)} episodes)"):
            validation = AlohaMiniDataset(**args, episodes=val_episodes, inspection=inspection)
    samples = prepare_fields(samples, cfg, components, options=options)
    if validation is not None:
        validation = prepare_fields(validation, cfg, components, options=options)
    batch_count = batches_per_epoch(
        len(samples), batch_size, execution.world_size, cfg.get("drop_last", False)
    )
    if epochs is not None:
        steps = epochs * ((batch_count + accumulation - 1) // accumulation)
        cfg["steps"] = steps
        logger.info(
            "%d epochs, %d batches per rank per epoch, %d optimizer updates (accumulation %d)",
            epochs,
            batch_count,
            steps,
            accumulation,
        )
    pretrained_manifest = validate_pretrained(cfg, samples)
    configure_action_fields(
        samples, components, options, cfg,
        checkpoint=saved_manifest if cfg.get("resume") else pretrained_manifest,
    )
    if validation is not None:
        validation.action_fields = samples.action_fields
    if not cfg.get("resume") and hasattr(components, "prepare_options"):
        components.prepare_options(options, samples)
    output = (
        Path(cfg["output_dir"]).expanduser().resolve()
        if cfg.get("output_dir")
        else WorkspacePaths().run(cfg["run_name"])
    )
    policy_config = components.config_class(**options)
    if not cfg.get("resume") and hasattr(components, "prepare_options"):
        # Resume must validate the same resolved discrete coordinates/weights,
        # including groups that intentionally omit these non-regression axes.
        cfg["model"] = asdict(policy_config)
    cfg = resolve_optimization(cfg, policy_config)
    cfg.update(
        output_dir=str(output),
        dataset=str(root),
        state=state,
        steps=steps,
        batch_size=batch_size,
        train_episodes=train_episodes,
        val_episodes=val_episodes,
        seed=seed,
        device=cfg.get("device", "cuda"),
    )
    logger.debug("Resolved training configuration:\n%s", pformat(cfg))
    logger.debug("Policy configuration:\n%s", pformat(policy_config))
    logger.debug(
        "Dataset: %s; training frames=%d samples=%d window_excluded=%d episodes=%d; "
        "validation samples=%d episodes=%d",
        root,
        len(samples.rows),
        len(samples),
        samples.excluded,
        len(train_episodes),
        len(validation) if validation is not None else 0,
        len(val_episodes),
    )
    logger.debug(
        "Device=%s precision=%s backend=%s steps=%d; effective batch size: %d x %d x %d = %d "
        "(per rank x ranks x accumulation)",
        device,
        precision,
        cfg["distributed_backend"],
        steps,
        batch_size,
        execution.world_size,
        accumulation,
        batch_size * execution.world_size * accumulation,
    )
    if execution.main and not cfg.get("resume"):
        output.mkdir(parents=True, exist_ok=False)
    execution.barrier()
    with (output / "training.lock").open("a+b") if execution.main else nullcontext() as run_lock:
        try:
            if execution.main:
                lock_file(run_lock)
        except BlockingIOError as exc:
            raise RuntimeError("Another trainer is using this output directory") from exc
        if interaction is not None:
            interaction.preparing(output, cfg)
        logger.info("Creating policy")
        resume_state = None
        if cfg.get("resume"):
            logger.debug("Loading checkpoint: %s", cfg["_checkpoint"])
            checkpoint_path, manifest, resume_state = load_training_checkpoint(
                cfg["_checkpoint"], cfg, samples, validation
            )
            if samples.info.get("training_only"):
                # load_training_checkpoint already verified dataset fingerprints,
                # feature contracts and the complete resume configuration.
                model_path = checkpoint_path / "pretrained_model"
                restored_options = components.checkpoint_options(
                    model_path, manifest["config"], construction_device, None, "checkpoint"
                )
                stats = manifest["stats"]
                model = make_policy(
                    cfg["policy"], restored_options, stats, trainable_dtype=trainable_dtype
                )
                components.load(model_path, model)
                model.to(construction_device)
                processor = make_processor(
                    model, stats, device, data_fields=manifest.get("data_fields"),
                    action_fields=samples.action_fields,
                )
            else:
                policy = NativePolicy(
                    checkpoint_path / "pretrained_model",
                    device=construction_device,
                    offline=True,
                )
                model, processor, stats = policy.model, policy.processor, manifest["stats"]
                del policy
            if execution.sharded:
                processor = make_processor(
                    model, stats, device, data_fields=manifest.get("data_fields"),
                    action_fields=samples.action_fields,
                )
        else:
            with log_stage(
                "Loading normalization statistics"
                if cfg.get("stats") or cfg.get("normalization") == "checkpoint"
                else "Computing normalization statistics"
            ):
                artifact = execution.main_process_call(
                    lambda: training_statistics(
                        components,
                        samples,
                        options,
                        cfg.get("policy", "act"),
                        cfg.get("stats"),
                        checkpoint=pretrained_manifest
                        if cfg.get("normalization") == "checkpoint"
                        else None,
                    ),
                    label="Normalization statistics",
                    timeout_s=preparation_timeout,
                )
                if not execution.main:
                    # Each rank verifies its own data/selection contract before reuse.
                    training_statistics(
                        components, samples, options, cfg.get("policy", "act"), artifact=artifact
                    )
            stats = artifact["stats"]
            if execution.main:
                write_statistics(output / "statistics.json", artifact)
            asset_preparation = getattr(components, "prepare_training_assets", None)
            if asset_preparation is not None:
                options = execution.main_process_call(
                    lambda: asset_preparation(
                        options, samples, stats, validation_samples=validation
                    ),
                    label="Preparing policy assets",
                    timeout_s=preparation_timeout,
                )
                # Resolve assets once; keep exact paths, fitting reports and protocol on resume.
                policy_config = components.config_class(**options)
                cfg["model"] = asdict(policy_config)
            with log_stage("Creating policy and processors"):
                # Some policies place weights in their constructor. FSDP2 moves
                # each CPU unit to its local shard; processors still use the GPU.
                build_options = options
                if execution.sharded and "device" in options:
                    build_options = {**options, "device": construction_device}
                model = make_policy(
                    cfg.get("policy", "act"), build_options, stats, trainable_dtype=trainable_dtype
                )
                if not execution.sharded:
                    model = model.to(device)
                if cfg.get("pretrained_path"):
                    logger.debug("Loading initial policy weights: %s", cfg["pretrained_path"])
                initialize_policy(components, model, cfg)
                processor = make_processor(
                    model, stats, device, data_fields=cfg.get("data"),
                    action_fields=samples.action_fields,
                )
        attempt = time.time_ns()
        config_name = (
            "train.json"
            if resume_state is None
            else f"resume-{resume_state['step']}-{attempt}.json"
        )
        if execution.main:
            with (output / config_name).open("x") as stream:
                json.dump(cfg, stream, ensure_ascii=False, indent=2)
            if prepared is not None:
                suffix = "" if resume_state is None else f"-from-{resume_state['step']}-{attempt}"
                (output / f"metrics{suffix}-resources.json").write_text(
                    json.dumps(prepared.report, ensure_ascii=False, indent=2) + "\n"
                )
        fsdp_runtime = {}
        if execution.sharded:
            from alohamini.learning.sharding import gathered_parameter_dtypes

            gather_dtype = execution.fsdp_precision.param_dtype
            gathered = {
                str(dtype).removeprefix("torch.")
                for _, dtype in gathered_parameter_dtypes(model, gather_dtype)
            }
            reduce_dtype = execution.fsdp_precision.reduce_dtype
            reduced = {
                str(reduce_dtype or p.dtype).removeprefix("torch.")
                for p in model.parameters()
                if p.is_floating_point() and p.requires_grad
            }
            fsdp_runtime["fsdp_gather_dtypes"] = sorted(gathered)
            fsdp_runtime["fsdp_reduce_dtypes"] = sorted(reduced)
            fsdp_runtime["fsdp_reshard_after_forward"] = execution.fsdp_reshard_after_forward
            fsdp_runtime["fsdp_grad_sync"] = execution.fsdp_grad_sync
            logger.info(
                "FSDP2 gathered weight dtype(s): %s; reduce dtype(s): %s; "
                "reshard_after_forward=%s; grad_sync=%s",
                ", ".join(sorted(gathered)),
                ", ".join(sorted(reduced)),
                execution.fsdp_reshard_after_forward,
                execution.fsdp_grad_sync,
            )
        logger.info("Creating optimizer and scheduler")
        logger.info(
            "Trainable weight storage: %s; compute mixed_precision: %s", trainable_dtype, precision
        )
        optimizer, scheduler = make_optimizer_and_scheduler(cfg, model)
        logger.info("Output dir: %s", output)
        logger.info("cfg.steps=%d (%s)", steps, format_big_number(steps))
        logger.info("dataset.num_frames=%d (%s)", len(samples), format_big_number(len(samples)))
        logger.info("dataset.num_episodes=%d", len(train_episodes))
        effective_batch_size = batch_size * execution.world_size * accumulation
        if accumulation == 1:
            logger.info(
                "Effective batch size: %d x %d = %d",
                batch_size,
                execution.world_size,
                effective_batch_size,
            )
        else:
            logger.info(
                "Effective batch size: %d x %d x %d = %d",
                batch_size,
                execution.world_size,
                accumulation,
                effective_batch_size,
            )
        if execution.main:
            flags = trainability(model)
            learnable = flags["trainable"]
            total = learnable + flags["frozen"]
            logger.info("num_learnable_params=%d (%s)", learnable, format_big_number(learnable))
            logger.info("num_total_params=%d (%s)", total, format_big_number(total))
        start_step = 0
        consumed = 0
        if resume_state:
            if not execution.sharded:
                optimizer.load_state_dict(resume_state["optimizer"])
            start_step = resume_state["step"]
            if scheduler:
                scheduler.load_state_dict(resume_state["scheduler"])
            consumed = resume_state.get("consumed_batches", start_step)
            if execution.scaler is not None and resume_state.get("scaler"):
                execution.scaler.load_state_dict(resume_state["scaler"])
        sampler_type = RankBatchSampler
        population, sampler_options = len(samples), {}
        if cfg["dataset_streaming"]:
            sampler_type = StreamingBatchSampler
            population, sampler_options = samples, {"pool_size": cfg["streaming_episode_pool_size"]}
            logger.info(
                "Streaming local samples: episode_pool_size=%d; bounded episode mixing; "
                "ordered validation retained",
                cfg["streaming_episode_pool_size"],
            )
        elif cfg.get("episode_pools"):
            from alohamini.learning.episode_mixture import EqualPoolBatchSampler

            sampler_type = EqualPoolBatchSampler
            population, sampler_options = samples, {"pools": cfg["episode_pools"]}
        sampler = sampler_type(
            population,
            batch_size,
            seed,
            execution.rank,
            execution.world_size,
            cfg.get("drop_last", False),
            consumed,
            **sampler_options,
        )
        if resume_state:
            logger.debug("Resuming at step %d; consumed microbatches=%d", start_step, consumed)
        metric_specs = components.metric_specs(model.config)
        counter_factory = getattr(components, "make_loss_counter", None)
        loss_counts = (
            counter_factory(model.config, stats) if counter_factory else components.loss_counts
        )
        progress = TrainingProgress(
            execution,
            frames=(
                consumed_samples(sampler, sampler.batches) if epochs is not None else len(samples)
            ),
            episodes=len(train_episodes),
            steps=steps,
            samples=consumed_samples(sampler, consumed),
            initial_step=start_step,
            metric_specs=metric_specs,
        )
        workers = cfg.get("num_workers", 0)
        logger.debug("Creating dataloader: workers=%d batch_size=%d", workers, batch_size)
        loader_generator = torch.Generator().manual_seed(seed + execution.rank)
        local_resume = None
        if resume_state and "ranks" in resume_state:
            local_resume = resume_state["ranks"][execution.rank]
            loader_generator.set_state(local_resume["loader_epoch_rng"])
        loader_epoch_rng = loader_generator.get_state()
        loader = make_loader(
            samples,
            device=device,
            batch_sampler=sampler,
            **loader_options(cfg),
            generator=loader_generator,
        )
        eval_loader = eval_totals = ref_loader = ref_totals = None
        if validation is not None:
            logger.debug(
                "Creating reusable evaluation loader: batch_size=%d settings=%s",
                eval_batch_size,
                loader_options(cfg, evaluation=True),
            )
            eval_loader = make_loader(
                validation,
                device=device,
                batch_sampler=EvaluationBatchSampler(
                    len(validation),
                    eval_batch_size,
                    rank=execution.rank,
                    world_size=execution.world_size,
                ),
                **loader_options(cfg, evaluation=True),
                generator=torch.Generator().manual_seed(seed),
            )
            if eval_steps:
                eval_totals = execution.main_process_call(
                    lambda: loss_denominators(validation, loss_counts),
                    label="Validation denominators",
                )
                logger.debug("Validation loss reduction: algorithm denominators %s", eval_totals)
            if ref_count:
                reference = FixedTrainSubset(samples, ref_count)
                ref_totals = execution.main_process_call(
                    lambda: loss_denominators(reference, loss_counts),
                    label="Reference denominators",
                )
                ref_loader = make_loader(
                    reference,
                    device=device,
                    **loader_options(cfg, evaluation=True),
                    batch_sampler=EvaluationBatchSampler(
                        len(reference),
                        eval_batch_size,
                        rank=execution.rank,
                        world_size=execution.world_size,
                    ),
                    generator=torch.Generator().manual_seed(seed),
                )
        with log_stage("Preparing execution backend"):
            wrapped, optimizer = execution.prepare(
                model, optimizer, gradient_accumulation_steps=accumulation
            )
        module_probe = ModuleUpdates(model, modules) if modules else None
        needs_ema = execution.main or execution.sharded or (
            validation is not None and ema_config.use_for_eval
        )
        ema = EMAManager(model, ema_config) if ema_config.enable and needs_ema else None
        eval_reduce = execution.accelerator.reduce if execution.world_size > 1 else None
        if ema is not None:
            if resume_state and not execution.sharded:
                ema.load_state_dict(resume_state["ema"])
            logger.info(
                "Trainer EMA: %d updates; FP32 trainable parameters; copied buffers; eval=%s",
                ema.num_updates,
                ema_config.use_for_eval,
            )
        if resume_state and execution.sharded:
            execution.distributed_checkpoint(
                checkpoint_path / "distributed", wrapped, optimizer, load=True, ema=ema
            )
        raw_model = execution.accelerator.unwrap_model(wrapped)
        if not execution.sharded and callable(getattr(raw_model, "prepare_runtime_cache", None)):
            tasks = sorted(
                {
                    row["task"]
                    for dataset in (samples, validation)
                    if dataset is not None and getattr(dataset, "include_task", False)
                    for row in dataset.rows
                    if isinstance(row.get("task"), str) and row["task"].strip()
                }
            )
            if tasks:
                with log_stage(f"Precomputing frozen text features ({len(tasks)} unique tasks)"):
                    with torch.no_grad(), execution.autocast():
                        cached = raw_model.prepare_runtime_cache(
                            tasks, batch_size=min(batch_size, 8)
                        )
                    logger.info("Cached %d frozen text feature entries", cached)
        with log_stage("Starting dataloader workers"):
            iterator = iter(loader)
        if (
            local_resume
            and "loader_next_rng" in local_resume
            and (consumed % sampler.batches or (workers and cfg.get("persistent_workers", True)))
        ):
            loader_generator.set_state(local_resume["loader_next_rng"])
        if resume_state:
            restore_rng(local_resume["rng"] if local_resume else resume_state["rng"])
        optimizer.zero_grad()
        training = {
            "seed": seed,
            "train_episodes": train_episodes,
            "val_episodes": val_episodes,
            "overfit_smoke": cfg.get("overfit_smoke", False),
            "dataset": str(samples.root),
            "samples": len(samples),
            "excluded_samples": samples.excluded,
            "torch": str(torch.__version__),
            "execution_backend": "accelerate",
            **fsdp_runtime,
            "distributed_backend": cfg["distributed_backend"],
            "accelerate": accelerate_version,
            "mixed_precision": precision,
            "tf32": cfg["tf32"],
            "trainable_dtype": trainable_dtype,
            "world_size": execution.world_size,
            "gradient_accumulation_steps": accumulation,
            "dataset_streaming": cfg["dataset_streaming"],
            "streaming_episode_pool_size": (
                cfg["streaming_episode_pool_size"] if cfg["dataset_streaming"] else None
            ),
            "dataset_cache_size_mb": cfg["dataset_cache_size_mb"],
            "dataset_cache_block_rows": cfg["dataset_cache_block_rows"],
            "optimizer": cfg["optimizer"],
            "scheduler": cfg["scheduler"],
            "paper_preset": cfg.get("paper_preset"),
            "ema": cfg["ema"],
        }
        if validation:
            training["validation_table_sha256"] = validation.table_sha256
        for key in ("episode_selection", "episode_pools"):
            if key in cfg:
                training[key] = cfg[key]
        if execution.main and not validation:
            logger.warning("No held-out episodes: training loss does not measure generalization.")
        metrics_name = (
            "metrics.jsonl" if not resume_state else f"metrics-from-{start_step}-{attempt}.jsonl"
        )
        events_name = (
            "events.jsonl" if not resume_state else f"events-from-{start_step}-{attempt}.jsonl"
        )
        if execution.main:
            fingerprint = environment_fingerprint()
            schema = {
                "version": 1,
                "training_console": "mean of successful global optimizer steps in log window",
                "training_jsonl": "one successful global optimizer step per record",
                "validation": "dataset means using each declared denominator",
                "loss": "original differentiable objective; separately weighted terms",
                "components": [spec.schema() for spec in metric_specs],
                "runtime": {
                    "trainable_parameters": learnable,
                    "total_parameters": total,
                    "trainability": flags,
                    "training_samples": len(samples),
                    "excluded_samples": samples.excluded,
                    "validation_samples": len(validation) if validation is not None else 0,
                    "effective_batch_size": effective_batch_size,
                    **fsdp_runtime,
                    "torch": str(torch.__version__),
                    "accelerate": accelerate_version,
                    "python": fingerprint["python"],
                    "git_commit": fingerprint["git_commit"],
                    "git_dirty": fingerprint["git_dirty"],
                    "optimizer_groups": [
                        {
                            k: v
                            for k, v in group.items()
                            if k != "params"
                            and isinstance(v, (int, float, bool, str, tuple, type(None)))
                        }
                        for group in optimizer.param_groups
                    ],
                },
            }
            if console := os.environ.get("ALOHAMINI_TRAIN_CONSOLE"):
                schema["console_log"] = console
            (output / metrics_name.replace(".jsonl", "-schema.json")).write_text(
                json.dumps(schema, indent=2) + "\n"
            )
        warmup_steps = int((cfg.get("scheduler") or {}).get("warmup_steps") or 0)
        with (
            progress.track(),
            BoundedJsonlWriter(output / metrics_name)
            if execution.main
            else nullcontext() as stream,
            BoundedJsonlWriter(output / ("validation-" + metrics_name))
            if execution.main and validation
            else nullcontext() as validation_stream,
            BoundedJsonlWriter(output / events_name)
            if execution.main
            else nullcontext() as events_stream,
        ):
            logger.debug("Per-update metrics: %s", output / metrics_name)
            logger.info(
                "Start offline training on a fixed dataset, with effective batch size: %d",
                effective_batch_size,
            )
            step = start_step
            skipped = 0
            skipped_total = 0
            loop_started = time.perf_counter()
            if interaction is not None:
                interaction.update(step, steps)
            if events_stream:
                events_stream.write(
                    {
                        "type": "resume" if resume_state else "start",
                        "step": start_step,
                        "elapsed_s": 0.0,
                        "event_time_s": time.time(),
                        "target_steps": steps,
                    }
                )
            while step < steps:
                started = time.perf_counter()
                previous_consumed = consumed
                batches = []
                microbatches = accumulation
                if epochs is not None:
                    microbatches = min(accumulation, sampler.batches - consumed % sampler.batches)
                for _ in range(microbatches):
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        loader_epoch_rng = loader_generator.get_state()
                        iterator = iter(loader)
                        batch = next(iterator)
                    batches.append(batch)
                    consumed += 1
                data_s = time.perf_counter() - started
                if execution.device.type in ("cuda", "npu"):
                    torch.get_device_module(execution.device).reset_peak_memory_stats(
                        execution.device
                    )
                while True:
                    update = execution.update(
                        wrapped,
                        batches,
                        optimizer,
                        cfg["optimizer"]["grad_clip_norm"],
                        processor,
                        reduction=loss_counts,
                        metric_specs=metric_specs,
                        ema=ema,
                        module_probe=(
                            module_probe
                            if execution.main and probe_every and (step + 1) % probe_every == 0
                            else None
                        ),
                    )
                    if not update["optimizer_step"]:
                        skipped += 1
                        skipped_total += 1
                        if execution.main:
                            logger.warning(
                                "AMP overflow: skipped update; scale=%s",
                                execution.scaler.get_scale(),
                            )
                            if events_stream:
                                events_stream.write(
                                    {
                                        "type": "amp_overflow",
                                        "step": step,
                                        "elapsed_s": time.perf_counter() - loop_started,
                                        "event_time_s": time.time(),
                                        "skipped_total": skipped_total,
                                    }
                                )
                        if skipped >= 20:
                            raise RuntimeError(
                                "20 consecutive AMP overflows; check data/model precision"
                            )
                        if epochs is not None:
                            continue
                    break
                if not update["optimizer_step"]:
                    continue
                skipped = 0
                step += 1
                update_s = time.perf_counter() - started - data_s
                step_s = data_s + update_s
                record = {
                    "step": step,
                    "dataloading_s": data_s,
                    **update,
                    "update_s": update_s,
                    "step_s": step_s,
                }
                if execution.device.type in ("cuda", "npu"):
                    record["gpu_mem_gb"] = (
                        torch.get_device_module(execution.device)
                        .max_memory_allocated(execution.device) / 1024**3
                    )
                count = consumed_samples(sampler, consumed)
                window_count = count - consumed_samples(sampler, previous_consumed)
                if stream:
                    record.update(
                        samples=count,
                        elapsed_s=time.perf_counter() - loop_started,
                        event_time_s=time.time(),
                        skipped_updates=skipped_total,
                        nonfinite_count=int(record["grad_norm"] is None),
                        samples_per_s=window_count / step_s if step_s > 0 else 0.0,
                    )
                    clip = cfg["optimizer"]["grad_clip_norm"]
                    if clip > 0 and record["grad_norm"] is not None:
                        record["grad_clipped"] = int(record["grad_norm"] > clip)
                    if len(optimizer.param_groups) > 1:
                        record["lr_groups"] = {
                            str(i): group["lr"] for i, group in enumerate(optimizer.param_groups)
                        }
                progress.samples = count - window_count
                progress.update(record, window_count)
                if interaction is not None:
                    interaction.update(step, steps, loss=record["loss"])
                if scheduler:
                    scheduler.step()
                if stream:
                    stream.write(record)
                if events_stream and warmup_steps > 0 and step == warmup_steps:
                    events_stream.write(
                        {
                            "type": "warmup_end",
                            "step": step,
                            "elapsed_s": record["elapsed_s"],
                            "event_time_s": record["event_time_s"],
                            "lr": record["lr"],
                        }
                    )
                if log_freq > 0 and step % log_freq == 0:
                    progress.log(step)
                if validation and eval_steps and step % eval_steps == 0:
                    # Evaluation must not perturb dropout/CVAE RNG for subsequent updates.
                    rng = rng_state(device)
                    try:
                        if execution.main:
                            logger.info(
                                "Validating %d samples: %d batches per rank, "
                                "%d ranks, batch_size=%d",
                                len(validation),
                                len(eval_loader),
                                execution.world_size,
                                eval_batch_size,
                            )
                        model.eval()
                        eval_metrics = MetricAccumulator(metric_specs, device=device, phase="eval")
                        use_ema = ema is not None and ema_config.use_for_eval
                        with (
                            ema.average_parameters(model) if use_ema else nullcontext(),
                            torch.no_grad(),
                            execution.autocast(),
                        ):
                            execution.synchronize_evaluation_buffers(model)
                            eval_loss = evaluate_loss(
                                model,
                                processor,
                                eval_loader,
                                loss_counts,
                                eval_totals,
                                device=device,
                                log_freq=eval_log_freq,
                                metrics=eval_metrics,
                                reduce=eval_reduce,
                            )
                            paired = {}
                            if ref_loader is not None:
                                train_eval = evaluate_loss(
                                    model,
                                    processor,
                                    ref_loader,
                                    loss_counts,
                                    ref_totals,
                                    device=device,
                                    log_freq=eval_log_freq,
                                    reduce=eval_reduce,
                                )
                                paired = {
                                    "train_eval_loss": train_eval,
                                    "generalization_gap": eval_loss - train_eval,
                                    "train_eval_samples": len(reference),
                                }
                        metric_result = eval_metrics.result(reduce=eval_reduce)
                        if execution.main:
                            evaluation = {
                                "step": step,
                                "samples": count,
                                "elapsed_s": time.perf_counter() - loop_started,
                                "event_time_s": time.time(),
                                "loss": eval_loss,
                                "weights": "ema" if use_ema else "online",
                                **paired,
                                **metric_result,
                            }
                            validation_stream.write(evaluation)
                            validation_stream.flush()
                            if events_stream:
                                events_stream.write(
                                    {
                                        "type": "validation",
                                        "step": step,
                                        "elapsed_s": evaluation["elapsed_s"],
                                        "event_time_s": evaluation["event_time_s"],
                                        "loss": eval_loss,
                                        "weights": evaluation["weights"],
                                    }
                                )
                            logger.info(
                                "step %d: eval_loss=%.4f%s",
                                step,
                                eval_loss,
                                format_metrics(evaluation["metrics"], metric_specs),
                            )
                    finally:
                        restore_rng(rng)
                pausing = interaction is not None and interaction.cancelled.is_set()
                if step % save_freq == 0 or step == steps or pausing:
                    if interaction is not None:
                        interaction.saving()
                    logger.info("Checkpoint policy after step %d", step)
                    # Snapshot consumed work, not sampler prefetch; keep one RNG per rank.
                    ranks = execution.gather(
                        dict(
                            rng=rng_state(device),
                            loader_epoch_rng=(
                                loader_epoch_rng
                                if consumed % sampler.batches
                                else loader_generator.get_state()
                            ),
                            loader_next_rng=loader_generator.get_state(),
                        )
                    )
                    saved = save_training_checkpoint(
                        output,
                        step,
                        cfg,
                        model,
                        optimizer,
                        stats,
                        samples,
                        {**training, "steps": step},
                        scheduler=scheduler,
                        execution=execution,
                        ema=ema,
                        execution_state=dict(
                            ranks=ranks,
                            consumed_batches=consumed,
                            scaler=execution.scaler.state_dict() if execution.scaler else {},
                        ),
                    )
                    if execution.main:
                        logger.debug("Saved checkpoint: %s", saved)
                        if interaction is not None:
                            interaction.saved(saved / "pretrained_model", step)
                        if stream:
                            stream.flush()
                        if events_stream:
                            events_stream.write(
                                {
                                    "type": "checkpoint",
                                    "step": step,
                                    "elapsed_s": time.perf_counter() - loop_started,
                                    "event_time_s": time.time(),
                                }
                            )
                            events_stream.flush()
                if pausing:
                    if events_stream:
                        events_stream.write(
                            {
                                "type": "complete",
                                "step": step,
                                "elapsed_s": time.perf_counter() - loop_started,
                                "event_time_s": time.time(),
                            }
                        )
                        events_stream.flush()
                    interaction.complete("paused" if step < steps else "succeeded")
                    return output / "checkpoint"
            if events_stream:
                events_stream.write(
                    {
                        "type": "complete",
                        "step": step,
                        "elapsed_s": time.perf_counter() - loop_started,
                        "event_time_s": time.time(),
                    }
                )
        checkpoint = output / "checkpoint"
        eval_checkpoint = (
            output / "checkpoint-ema"
            if ema_config.enable and ema_config.use_for_eval
            else checkpoint
        )
        action_evaluation = getattr(components, "supports_action_prediction", lambda config: True)(
            model.config
        )
        if validation:
            logger.debug("Running final offline evaluation")
        if validation and action_evaluation:
            # The final checkpoint already owns the resumable optimizer and online
            # weights. Release training-only state before allocating inference caches.
            optimizer.state.clear()
            del wrapped, optimizer, scheduler, resume_state
            execution.accelerator.free_memory()
            if ema is not None and ema_config.use_for_eval:
                ema.copy_to(model)
            del ema
            model.eval()
            execution.synchronize_evaluation_buffers(model)
            if samples.info.get("training_only"):
                # Unannotated datasets can have policy-specific features without
                # a deployment contract. Evaluate these through the tensor API.

                def predict(batch):
                    model.reset()
                    with torch.no_grad(), execution.autocast():
                        return predict_physical_batch(
                            components, model, processor, processor(batch),
                            validation.info["fps"], validation.action_fields,
                        ).cpu()

                metrics = _offline_evaluate_chunks(
                    validation,
                    predict,
                    validation.info["features"]["action"]["names"],
                    action_fields=samples.action_fields,
                    action_window=_evaluation_window(components, model),
                    batch_size=eval_batch_size,
                    loader=eval_loader,
                    device=device,
                    log_freq=eval_log_freq,
                    reduce=eval_reduce,
                )
            else:
                # Apply the published contract, including fixed coordinates, to
                # the same live online/EMA parameters used on the writer rank.
                policy = NativePolicy(
                    eval_checkpoint,
                    device=device,
                    offline=True,
                    _evaluation_components=(model, processor),
                )
                metrics = offline_evaluate(
                    policy,
                    validation,
                    batch_size=eval_batch_size,
                    loader=eval_loader,
                    log_freq=eval_log_freq,
                    reduce=eval_reduce,
                )
            if execution.main:
                metrics["weights"] = "ema" if eval_checkpoint != checkpoint else "online"
                (output / "offline-evaluation.json").write_text(
                    json.dumps(metrics, indent=2) + "\n"
                )
                logger.debug("Final offline evaluation: %s", json.dumps(metrics))
        elif execution.main:
            logger.debug("No held-out evaluation or generalization claim.")
        if execution.main:
            logger.info("End of training")
        execution.barrier()
        if interaction is not None:
            interaction.complete("succeeded")
        return checkpoint


def main(argv=None):
    from alohamini.environment import runtime_environment
    from alohamini.learning.train_config import parse_training_args

    argv = sys.argv[1:] if argv is None else argv
    with runtime_environment(["train", *argv]):
        cfg, background = parse_training_args(argv)
        if background:
            job = launch_training(cfg)
            print(json.dumps(job, ensure_ascii=False, indent=2))
            print("tail -f", shlex.quote(job["log"]))
            print("alohamini train monitor --runs-dir", shlex.quote(job["output_dir"]))
        else:
            train(cfg, _torchrun_cli=torch.distributed.is_torchelastic_launched())
    return 0


if __name__ == "__main__":
    main()

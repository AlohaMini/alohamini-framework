"""Command-line configuration for local policy training."""

import argparse
import json
import os
from dataclasses import fields
from pathlib import Path

from alohamini._validation import finite_number
from alohamini.learning.checkpoint import resolve_pretrained
from alohamini.learning.ema import EMAConfig, validate_ema_setup
from alohamini.learning.loading import resolve_data_pipeline
from alohamini.learning.precision import TRAINABLE_DTYPES, resolve_tf32, validate_trainable_dtype
from alohamini.policies.configuration import ALL_MODEL_DTYPES
from alohamini.policies.registry import ALGORITHMS, algorithm


def resolve_dataset_options(cfg):
    """Validate flat local-dataset options, including defaults for old runs."""
    cfg = dict(cfg)
    for name, default in (
        ("dataset_streaming", False),
        ("dataset_cache_size_mb", 64),
        ("dataset_cache_dir", None),
        ("streaming_episode_pool_size", 8),
        ("dataset_cache_block_rows", 128),
    ):
        cfg.setdefault(name, default)
    if type(cfg["dataset_streaming"]) is not bool:
        raise ValueError("dataset_streaming must be a boolean")
    finite_number(cfg["dataset_cache_size_mb"], "dataset_cache_size_mb")
    if cfg["dataset_cache_size_mb"] <= 0:
        raise ValueError("dataset_cache_size_mb must be positive")
    cache_dir = cfg["dataset_cache_dir"]
    if cache_dir is not None and (not isinstance(cache_dir, str) or not cache_dir.strip()):
        raise ValueError("dataset_cache_dir must be a nonempty path string or null")
    for name in ("streaming_episode_pool_size", "dataset_cache_block_rows"):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    selection_keys = ("selection_file", "replay_episodes", "episode_pools", "episode_selection")
    if any(key in cfg for key in selection_keys):
        from alohamini.datasets.selection import resolve_episode_selection

        if not cfg.get("dataset"):
            raise ValueError("--dataset.root is required for episode selection")
        resolve_episode_selection(cfg)
    return cfg


def boolean(value):
    if value.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError("Expected true or false")
    return value.lower() == "true"


def value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def validate_training_budget(settings):
    epochs = settings.get("num_epochs")
    if epochs is None:
        return
    if type(epochs) is not int or epochs < 1:
        raise ValueError("num_epochs must be a positive integer")
    if settings.get("steps") is not None and not settings.get("resume"):
        raise ValueError("Choose steps or num_epochs")


def parse_training_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Local policy training on LeRobot v3 and AlohaMini datasets",
        epilog="Online SAC: alohamini train sac. RLT: alohamini train rlt {token,ac,gate}. "
        "Live metrics: alohamini train monitor.",
    )
    parser.add_argument("--config", "--config_path", type=Path)
    parser.add_argument("--dataset.root", dest="dataset")
    parser.add_argument(
        "--dataset.streaming",
        dest="dataset_streaming",
        type=boolean,
        help="Use bounded episode-pool sampling for local file-backed training data",
    )
    parser.add_argument(
        "--dataset.cache_size_mb",
        dest="dataset_cache_size_mb",
        type=float,
        help="Decoded numeric/diagnostic cache in MiB per Dataset per process (default: 64)",
    )
    parser.add_argument(
        "--dataset.cache_dir",
        dest="dataset_cache_dir",
        help="Temporary dataset cache directory (default: workspace/cache/datasets)",
    )
    parser.add_argument(
        "--dataset.streaming_episode_pool_size", dest="streaming_episode_pool_size", type=int
    )
    parser.add_argument("--dataset.cache_block_rows", dest="dataset_cache_block_rows", type=int)
    parser.add_argument(
        "--dataset.allow_unannotated",
        dest="allow_unannotated",
        type=boolean,
        help="Allow original LeRobot v3 without Host metadata; "
        "preserve recorded state/action units",
    )
    parser.add_argument(
        "--dataset.repo_id", dest="dataset_repo_id", help="Local label only; never downloads"
    )
    parser.add_argument("--dataset.episodes", dest="train_episodes", type=json.loads)
    parser.add_argument(
        "--dataset.selection", dest="selection_file",
        help="Episode report produced by alohamini dataset select score",
    )
    parser.add_argument(
        "--dataset.replay_episodes", dest="replay_episodes", type=json.loads,
        help="Draw half the training windows from these episodes and half from the selection",
    )
    parser.add_argument("--dataset.eval_episodes", dest="val_episodes", type=json.loads)
    parser.add_argument("--policy.type", dest="policy", choices=tuple(ALGORITHMS))
    parser.add_argument(
        "--policy.path",
        dest="pretrained_path",
        help="Native checkpoint model directory or algorithm-specific local base weights",
    )
    parser.add_argument("--policy.device", dest="device")
    parser.add_argument("--policy.push_to_hub", type=boolean)
    parser.add_argument("--wandb.enable", type=boolean)
    parser.add_argument("--output_dir")
    parser.add_argument("--run_name")
    parser.add_argument(
        "--action",
        help="Actions in recorded order. Use auto, all or comma-separated groups/names.",
    )
    parser.add_argument(
        "--state",
        help="Select input fields with auto (dataset metadata), none, or comma-separated groups. "
        "Omit to follow the policy preset.",
    )
    parser.add_argument(
        "--data.state_representation",
        choices=("recorded", "tcp"),
        default=argparse.SUPPRESS,
        help="Keep selected coordinates (recorded) or convert arm joint positions to TCP poses",
    )
    parser.add_argument(
        "--data.action_representation",
        choices=("recorded", "joint_delta", "tcp_absolute", "tcp_delta"),
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--data.tcp_delta_frame", choices=("base", "tool"), default=argparse.SUPPRESS
    )
    parser.add_argument("--data.joint_delta_fields", type=json.loads, default=argparse.SUPPRESS)
    for name in ("reference_pose", "path", "spec"):
        parser.add_argument(f"--data.kinematics.{name}", default=argparse.SUPPRESS)
    parser.add_argument(
        "--data.rotation_representation",
        choices=("rotvec", "rotation_6d", "rotation_6d_columns"),
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--stats", help="Prepared policy statistics JSON; omitted: fit once before training"
    )
    parser.add_argument("--normalization", choices=("dataset", "checkpoint"))
    parser.add_argument("--mixed_precision", choices=("none", "bfloat16", "float16"))
    parser.add_argument("--tf32", type=boolean, help="TF32 for FP32 CUDA matmul and convolution")
    parser.add_argument(
        "--trainable_dtype",
        choices=TRAINABLE_DTYPES,
        help="Trainable storage, independent of mixed_precision (default: policy preset)",
    )
    parser.add_argument("--distributed_backend", choices=("ddp", "fsdp2"))
    parser.add_argument(
        "--fsdp_gather_dtype", choices=("preserve", "compute"),
        help="Advanced FSDP2 override: follow mixed_precision (default) or preserve storage dtype",
    )
    parser.add_argument(
        "--fsdp_reduce_dtype", choices=("float32", "compute"),
        help="Advanced FSDP2 gradient reduction dtype: float32 (default) or follow mixed_precision",
    )
    parser.add_argument(
        "--fsdp_reshard_after_forward", type=boolean,
        help=(
            "Reshard FSDP2 units after forward (default: true; "
            "false keeps gathered weights until backward)"
        ),
    )
    parser.add_argument(
        "--fsdp_grad_sync", choices=("microbatch", "step"),
        help="FSDP2 gradient sync cadence during accumulation: microbatch (default) or step",
    )
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, help="Total optimizer updates")
    budget.add_argument("--num_epochs", type=int, help="Complete passes over the selected samples")
    parser.add_argument("--fps", type=int, help="Trajectory FPS (default: recorded)")
    parser.add_argument("--downsample_rate", type=int, help="Stride between eligible window starts")
    parser.add_argument("--drop_last", type=boolean)
    parser.add_argument(
        "--fixed-dimensions", nargs="+",
        help="Additional fixed action fields or groups: arm_left, arm_right, base, lift_axis",
    )
    parser.add_argument("--cameras", type=json.loads)
    parser.add_argument("--image_size", type=json.loads)
    parser.add_argument("--image_resize_mode", choices=("stretch", "pad"))
    parser.add_argument("--image_pad_value", type=float)
    parser.add_argument("--video_backend", choices=("pyav", "torchcodec"))
    parser.add_argument("--return_uint8", type=boolean)
    parser.add_argument(
        "--dataloader_multiprocessing_context", choices=("spawn", "forkserver", "fork")
    )
    for name in (
        "batch_size",
        "save_freq",
        "keep_last_checkpoints",
        "log_freq",
        "eval_steps",
        "eval_batch_size",
        "eval_num_workers",
        "eval_prefetch_factor",
        "eval_log_freq",
        "video_cache_size",
        "camera_workers",
        "num_workers",
        "prefetch_factor",
        "seed",
        "cpu_threads",
        "gradient_accumulation_steps",
        "num_processes",
        "dataset_preparation_timeout_s",
    ):
        parser.add_argument(f"--{name}", type=int)
    for name, value_type, description in (
        ("lr", float, "Main base learning rate"),
        ("lr_backbone", float, "Absolute base learning rate for the trainable visual backbone"),
        ("chunk_size", int, "Actions per predicted chunk or plan"),
        ("backbone", str, "Visual backbone model name or path"),
        ("nheads", int, "Attention heads in the configurable Transformer stack"),
        ("enc_layers", int, "Encoder depth"),
        ("dec_layers", int, "Decoder or action-expert depth"),
        ("kl_weight", float, "KL loss coefficient for policies with a KL objective"),
    ):
        parser.add_argument(
            f"--{name}", type=value_type, help=description, default=argparse.SUPPRESS
        )
    for name in (
        "type",
        "lr",
        "lr_backbone",
        "weight_decay",
        "betas",
        "eps",
        "grad_clip_norm",
        "momentum",
        "dampening",
        "nesterov",
    ):
        parser.add_argument(f"--optimizer.{name}", type=value, default=argparse.SUPPRESS)
    for name in ("type", "warmup_steps", "decay_steps", "decay_lr", "start_step", "before_start"):
        parser.add_argument(f"--scheduler.{name}", type=value, default=argparse.SUPPRESS)
    for field in fields(EMAConfig):
        parser.add_argument(f"--ema.{field.name}", type=value, default=argparse.SUPPRESS)
    parser.add_argument("--diagnostics.modules", type=json.loads, default=argparse.SUPPRESS)
    for name in ("update_every", "train_eval_samples"):
        parser.add_argument(f"--diagnostics.{name}", type=int, default=argparse.SUPPRESS)
    for name in ("resume", "cudnn_deterministic", "persistent_workers", "deterministic_algorithms"):
        parser.add_argument(f"--{name}", type=boolean)
    parser.add_argument("--eval_persistent_workers", type=boolean)
    launch = parser.add_mutually_exclusive_group()
    launch.add_argument(
        "--background",
        dest="background",
        action="store_true",
        default=None,
        help="Detach with dedicated log and PID files (default)",
    )
    launch.add_argument(
        "--foreground",
        dest="background",
        action="store_false",
        help="Run in the current process and display training output directly",
    )
    parser.add_argument(
        "--policy.dtype", choices=ALL_MODEL_DTYPES, default=argparse.SUPPRESS,
        help="Model weight dtype (supported values and default depend on the policy)",
    )
    model_fields = {f.name for name in ALGORITHMS for f in fields(algorithm(name).config_class)} - {
        "input_features",
        "output_features",
        "normalization_mapping",
        "dtype",
        "torch_dtype",
        "backbone_dtype",
        "device",
    }
    for name in sorted(model_fields):
        parser.add_argument(f"--policy.{name}", type=value, default=argparse.SUPPRESS)
    args = vars(parser.parse_args(argv))
    config_path = args.pop("config")
    background = args.pop("background")
    if background is None:
        # External torchrun already owns the worker lifecycle; never detach each rank.
        background = "LOCAL_RANK" not in os.environ
    elif background and "LOCAL_RANK" in os.environ:
        parser.error("torchrun workers must run in the foreground; omit --background")
    for name in ("policy.push_to_hub", "wandb.enable"):
        if args.pop(name):
            parser.error(f"--{name}=true is not supported by the local trainer")
    cfg = json.loads(config_path.expanduser().read_text()) if config_path else {}
    if not isinstance(cfg, dict):
        parser.error("Training config must be a JSON object")
    if args["num_epochs"] is not None:
        cfg.pop("steps", None)
    elif args["steps"] is not None:
        cfg.pop("num_epochs", None)
    model = dict(cfg.get("model", {}))
    for name, setting in args.items():
        if name.startswith("policy."):
            model[name.removeprefix("policy.")] = setting
        elif name.startswith("data."):
            parts = name.split(".")[1:]
            section = cfg.setdefault("data", {})
            for part in parts[:-1]:
                section = section.setdefault(part, {})
            section[parts[-1]] = setting
        elif name.startswith(("optimizer.", "scheduler.", "ema.", "diagnostics.")):
            section, key = name.split(".", 1)
            cfg[section] = {**(cfg.get(section) or {}), key: setting}
        elif setting is not None:
            cfg[name] = setting
    cfg["model"] = model
    try:
        validate_training_budget(cfg)
    except ValueError as exc:
        parser.error(str(exc))
    for name in ("fps", "downsample_rate"):
        if name in cfg and (type(cfg[name]) is not int or cfg[name] < 1):
            parser.error(f"{name} must be a positive integer")
    cfg = resolve_pretrained(cfg, cli_keys={k for k, v in args.items() if v is not None})
    validate_trainable_dtype(cfg.get("trainable_dtype", "preserve"))
    cfg = algorithm(cfg.get("policy", "act")).apply_preset(cfg)
    validate_trainable_dtype(cfg.setdefault("trainable_dtype", "preserve"))
    cfg["tf32"] = resolve_tf32(cfg)
    validate_ema_setup(cfg)
    defaults = dict(
        policy="act",
        device="cuda",
        state="auto",
        steps=100_000,
        batch_size=8,
        save_freq=20_000,
        log_freq=200,
        seed=1000,
        num_workers=4,
        prefetch_factor=4,
        persistent_workers=True,
    )
    for name, setting in defaults.items():
        cfg.setdefault(name, setting)
    try:
        cfg = resolve_dataset_options(cfg)
    except ValueError as exc:
        parser.error(str(exc))
    if not cfg.get("dataset"):
        parser.error("--dataset.root (or dataset in --config) is required")
    if not cfg.get("output_dir") and not cfg.get("run_name"):
        parser.error("--output_dir or --run_name is required")
    if cfg.get("resume"):
        if config_path is not None and config_path.name == "train_config.json":
            cfg["_checkpoint"] = str(config_path.expanduser().resolve().parent.parent)
        elif not cfg.get("_checkpoint"):
            parser.error(
                "Resume requires --config_path=<checkpoint>/pretrained_model/train_config.json"
            )
    if "num_epochs" in cfg:
        cfg.pop("steps", None)
    return resolve_data_pipeline(cfg), background

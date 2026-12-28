"""Manifest loading/saving, immutable per-run config snapshots, and task reset-pose builders."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .checkpoints import _coerce_ensemble_coeff
from .dataset_metrics import DemoReference
from .session import EvalIdentity, _json_safe, _sanitize_slug
from .suite import TASKS

_OVERRIDE_KEYS = (
    "n_action_steps",
    "temporal_ensemble_coeff",
    "fixed_dimensions",
    "fixed_dataset",
    "fixed_current",
    "calibration_mode",
    "goal_images",
    "time_scale",
    "language_replan_interval_s",
)


def _infer_manifest_model_name(manifest_file: Path, explicit_name: object) -> str:
    if isinstance(explicit_name, str) and explicit_name.strip():
        return explicit_name.strip()
    stem = manifest_file.stem
    if stem.lower() in ("run_manifest", "manifest", "run"):
        parent = manifest_file.parent.name
        if parent.startswith("bench_") and len(parent) > 6:
            return parent[6:]
        if parent and parent.lower() not in ("logs", "benchmark2pro"):
            return parent
        return "policy"
    return stem or "policy"


def _discover_saved_manifests(logs_root: Path, *, max_items: int = 4) -> list[dict]:
    """Discover previously saved run_manifest.json files under workspace logs/."""
    if not logs_root.is_dir():
        return []
    patterns = ("*/run_manifest.json", "benchmark2pro/*/run_manifest.json")
    found: list[dict] = []
    seen: set[Path] = set()
    for pat in patterns:
        try:
            matches = list(logs_root.glob(pat))
        except OSError:
            continue
        for p in matches:
            try:
                resolved = p.resolve()
                if resolved in seen or not resolved.is_file():
                    continue
                data = json.loads(resolved.read_text(encoding="utf-8"))
                tasks_map = data.get("tasks")
                if not isinstance(tasks_map, Mapping) or not tasks_map:
                    continue
                task_ids = sorted(str(k).upper() for k in tasks_map if str(k).upper() in TASKS)
                if not task_ids:
                    continue
                seen.add(resolved)
                try:
                    label = str(resolved.relative_to(logs_root.resolve()))
                except ValueError:
                    label = str(resolved)
                found.append(
                    {
                        "path": resolved,
                        "label": label,
                        "model_name": data.get("model_name"),
                        "tasks": task_ids,
                        "mtime": resolved.stat().st_mtime,
                    }
                )
            except Exception:
                continue
    found.sort(key=lambda item: item["mtime"], reverse=True)
    return found[:max_items]


def _save_generated_manifest(
    out_root: Path,
    *,
    model_name: str,
    defaults: Mapping[str, object] | None,
    task_entries: Mapping[str, Mapping[str, object]],
) -> Path:
    """Save a reusable per-task manifest without leaking stale defaults onto new entries.

    Any untouched tasks already present in an existing ``run_manifest.json`` retain their
    prior effective settings (materialized from previous top-level ``defaults``), while
    newly written tasks and top-level ``defaults`` reflect strictly the current run.
    """
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "run_manifest.json"
    prev_defaults: dict[str, object] = {}
    existing_tasks: dict[str, dict[str, object]] = {}
    if manifest_path.is_file():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("defaults"), Mapping):
                prev_defaults = dict(prev["defaults"])
            if isinstance(prev.get("tasks"), Mapping):
                for k, v in prev["tasks"].items():
                    if isinstance(v, Mapping):
                        existing_tasks[str(k).upper()] = dict(v)
        except Exception:
            pass

    updated_keys = {str(k).upper() for k in task_entries}
    has_untouched = any(other_tid not in updated_keys for other_tid in existing_tasks)

    # Materialize prior top-level defaults onto untouched existing tasks before replacing defaults.
    if prev_defaults and has_untouched:
        for other_tid, other_entry in existing_tasks.items():
            if other_tid in updated_keys:
                continue
            for dk, dv in prev_defaults.items():
                other_entry.setdefault(dk, dv)

    current_defaults: dict[str, object] = {}
    if defaults:
        for k, v in defaults.items():
            if v is None and k != "temporal_ensemble_coeff":
                continue
            current_defaults[str(k)] = _json_safe(v)

    for tid, spec in task_entries.items():
        clean_entry = {str(k): _json_safe(v) for k, v in spec.items()}
        if has_untouched and current_defaults:
            # Partial update into an existing multi-task manifest: attach current overrides
            # directly to updated tasks and omit top-level defaults so neither old nor new
            # defaults leak across tasks.
            for dk, dv in current_defaults.items():
                clean_entry.setdefault(dk, dv)
        existing_tasks[str(tid).upper()] = clean_entry

    payload: dict[str, object] = {"model_name": model_name}
    if current_defaults and not has_untouched:
        payload["defaults"] = current_defaults
    payload["tasks"] = existing_tasks
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest_path


def _save_run_config(
    out_root: Path,
    *,
    stamp: str,
    model_name: str,
    task_identities: Mapping[str, EvalIdentity],
    defaults: Mapping[str, object] | None,
    execution_summary: Mapping[str, object] | None,
    tasks: Sequence[str],
    tiers: Sequence[str],
    repeats: int,
    order: str,
    auto_reset: bool,
    card_ids: Sequence[str] | None = None,
    policy_source_label: str | None = None,
    policy_specs: Mapping[str, str] | None = None,
    init_pose_override: Mapping[str, Mapping[str, float]] | None = None,
    manifest_initial_poses: Mapping[str, Mapping[str, float]] | None = None,
    target_path: Path | None = None,
) -> Path:
    """Write an immutable per-run reproducible configuration snapshot under run_configs/."""
    if target_path is not None:
        cfg_path = target_path
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        cfg_dir = out_root / "run_configs"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        primary_eid = next(
            (ident.eval_id for ident in task_identities.values() if ident.eval_id), None
        )
        suffix = f"_{_sanitize_slug(primary_eid)}" if primary_eid else ""
        stem = f"run_{stamp}{suffix}"
        cfg_path = cfg_dir / f"{stem}.json"
        counter = 2
        while cfg_path.exists():
            cfg_path = cfg_dir / f"{stem}_{counter}.json"
            counter += 1
    clean_defaults: dict[str, object] = {}
    if defaults:
        for k, v in defaults.items():
            if v is None and k != "temporal_ensemble_coeff":
                continue
            clean_defaults[str(k)] = _json_safe(v)
    payload: dict[str, object] = {
        "schema_version": 1,
        "timestamp": stamp,
        "model_name": model_name,
        "tasks": list(tasks),
        "tiers": list(tiers),
        "repeats": int(repeats),
        "order": order,
        "auto_reset": bool(auto_reset),
        "defaults": clean_defaults,
        "execution": _json_safe(execution_summary) if execution_summary else None,
        "identities": {
            tid: {
                "eval_id": ident.eval_id,
                "weight_variant": ident.weight_variant,
                "checkpoint_step": ident.checkpoint_step,
                "checkpoint_path": ident.checkpoint_path,
                "inference_summary": ident.inference_summary,
                "effective_config": _json_safe(ident.effective_config),
            }
            for tid, ident in sorted(task_identities.items())
        },
    }
    if card_ids is not None:
        payload["card_ids"] = list(card_ids)
    if policy_source_label:
        payload["policy_source"] = str(policy_source_label)
    if policy_specs:
        payload["policy_specs"] = {str(k): str(v) for k, v in sorted(policy_specs.items())}
    if init_pose_override:
        payload["init_pose_override"] = _json_safe(init_pose_override)
    if manifest_initial_poses:
        payload["manifest_initial_poses"] = _json_safe(manifest_initial_poses)
    cfg_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def _validate_pose_dict(pose: Mapping, *, allowed_dims: set[str], context: str) -> dict[str, float]:
    """Validate canonical pose dimension names, finite values, and zero base velocities."""
    velocities = {"x.vel", "y.vel", "theta.vel"}
    cleaned: dict[str, float] = {}
    for raw_k, raw_v in pose.items():
        k = str(raw_k)
        if k not in allowed_dims:
            raise ValueError(f"Unknown pose dimension {k!r} in {context}")
        v = float(raw_v)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite pose value for {k!r} in {context}: {raw_v!r}")
        if k in velocities and v != 0.0:
            raise ValueError(f"Initial base velocity {k!r} must be 0.0 in {context}, got {v!r}")
        cleaned[k] = v
    return cleaned


def _parse_init_pose_override(
    init_pose_path: str | Path | Mapping | None,
    *,
    robot_model: str = "alohamini2pro",
) -> dict[str, dict[str, float]] | None:
    """Parse --benchmark-init-pose JSON file/string/dict into validated per-task or '*' pose map."""
    if init_pose_path is None:
        return None
    from alohamini.fixed import dimensions

    allowed_dims = set(dimensions(["arm_left", "arm_right", "base", "lift_axis"], robot_model))
    if isinstance(init_pose_path, Mapping):
        raw = dict(init_pose_path)
    else:
        text = str(init_pose_path).strip()
        if text.startswith("{"):
            raw = json.loads(text)
        else:
            raw = json.loads(Path(text).expanduser().read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("--benchmark-init-pose must be a non-empty JSON object")
    if all(isinstance(v, Mapping) for v in raw.values()):
        result: dict[str, dict[str, float]] = {}
        for tid, pose in raw.items():
            key = str(tid).upper()
            if key != "*" and key not in TASKS:
                raise ValueError(f"Unknown task_id {tid!r} in --benchmark-init-pose")
            result[key] = _validate_pose_dict(
                pose, allowed_dims=allowed_dims, context=f"--benchmark-init-pose[{key}]"
            )
        return result
    return {
        "*": _validate_pose_dict(raw, allowed_dims=allowed_dims, context="--benchmark-init-pose")
    }


def _clamp_reset_target(name: str, value: float, live_metadata: Mapping | None) -> float:
    """Keep dataset/custom reset targets strictly inside live Host safe bounds."""
    if name in ("x.vel", "y.vel", "theta.vel"):
        return 0.0
    if not isinstance(live_metadata, Mapping):
        return float(value)
    if name == "lift_axis.height_mm":
        lift = live_metadata.get("lift_axis")
        if isinstance(lift, Mapping) and "soft_min_mm" in lift and "soft_max_mm" in lift:
            return max(float(lift["soft_min_mm"]), min(float(lift["soft_max_mm"]), float(value)))
        return max(0.0, min(600.0, float(value)))
    motors = live_metadata.get("motors")
    if isinstance(motors, Mapping):
        motor_key = name.removesuffix(".pos")
        motor_meta = motors.get(motor_key)
        if isinstance(motor_meta, Mapping):
            norm = motor_meta.get("normalization")
            if norm == "range_0_100":
                return max(0.0, min(100.0, float(value)))
            if norm == "range_m100_100":
                return max(-100.0, min(100.0, float(value)))
    return float(value)


def _build_task_reset_config(
    task_id: str,
    startup_reset_config: Mapping | None,
    robot_model: str,
    *,
    refs: Mapping[str, DemoReference],
    init_pose_override: Mapping[str, Mapping[str, float]] | None,
    manifest_initial_poses: Mapping[str, Mapping[str, float]] | None,
    policy_fixed_config: Mapping | None,
    live_metadata: Mapping | None,
) -> tuple[dict | None, str]:
    """Build validated 18-DoF v1 reset config (arms + lift + base vel=0) for the active task."""
    from alohamini.fixed import dimensions, validate

    allowed_dims = set(dimensions(["arm_left", "arm_right", "base", "lift_axis"], robot_model))
    base_targets: dict[str, float] = {}
    source_label = "启动待机姿态"
    source_key = "benchmark2pro_startup_pose"

    if startup_reset_config and isinstance(startup_reset_config.get("targets"), Mapping):
        for k, v in startup_reset_config["targets"].items():
            if k in allowed_dims:
                base_targets[k] = _clamp_reset_target(k, float(v), live_metadata)

    ref = refs.get(task_id)
    if ref is not None and ref.initial_pose:
        for k, v in ref.initial_pose.items():
            if k in allowed_dims:
                base_targets[k] = _clamp_reset_target(k, float(v), live_metadata)
        source_label = f"{task_id} 数据集初始姿态 ({ref.dataset_name or ref.dataset_root})"
        source_key = f"benchmark2pro_dataset_initial_pose:{task_id}"

    if manifest_initial_poses and task_id in manifest_initial_poses:
        for k, v in manifest_initial_poses[task_id].items():
            if k in allowed_dims:
                base_targets[k] = _clamp_reset_target(k, float(v), live_metadata)
        source_label = f"{task_id} 清单自定义初始姿态"
        source_key = f"benchmark2pro_manifest_initial_pose:{task_id}"

    if init_pose_override:
        override_pose = init_pose_override.get(task_id) or init_pose_override.get("*")
        if override_pose:
            for k, v in override_pose.items():
                if k in allowed_dims:
                    base_targets[k] = _clamp_reset_target(k, float(v), live_metadata)
            source_label = f"{task_id} 自定义初始姿态 (--benchmark-init-pose)"
            source_key = f"benchmark2pro_custom_initial_pose:{task_id}"

    # Respect static policy fixed targets (e.g. --fixed-dimensions) so reset aligns with FixedGuard.
    # Unbound --fixed-current dimensions are bound AFTER this reset completes!
    if isinstance(policy_fixed_config, Mapping) and isinstance(
        policy_fixed_config.get("targets"), Mapping
    ):
        for k, v in policy_fixed_config["targets"].items():
            if k in allowed_dims:
                base_targets[k] = _clamp_reset_target(k, float(v), live_metadata)

    # Always hold base velocities at 0.0 during pre-episode reset so wheels are completely still.
    for vel_dim in ("x.vel", "y.vel", "theta.vel"):
        if vel_dim in allowed_dims:
            base_targets[vel_dim] = 0.0

    if not base_targets:
        return None, source_label
    config = {"version": 1, "targets": base_targets, "source": source_key}
    validate(config, robot_model)
    return config, source_label


def load_benchmark_manifest(
    manifest_path: str | Path,
    *,
    checkpoint_factory_builder: Callable[..., Callable] | None = None,
    robot_model: str = "alohamini2pro",
    has_checkpoint_cli_options: bool = False,
    resolve_policy_factory: Callable | None = None,
) -> dict:
    """Load per-task checkpoint/policy manifest JSON for single-task model switching."""
    from alohamini.fixed import dimensions

    if resolve_policy_factory is None:
        from . import runner as _runner

        resolve_policy_factory = _runner._resolve_policy_factory

    path = Path(manifest_path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Benchmark manifest must be a JSON object: {path}")
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, Mapping) or not raw_tasks:
        raise ValueError(f"Benchmark manifest requires a non-empty 'tasks' mapping: {path}")

    allowed_dims = set(dimensions(["arm_left", "arm_right", "base", "lift_axis"], robot_model))
    defaults = data.get("defaults") if isinstance(data.get("defaults"), Mapping) else {}
    task_factories: dict[str, Callable] = {}
    task_initial_poses: dict[str, dict[str, float]] = {}
    task_checkpoint_paths: dict[str, Path] = {}
    task_checkpoint_display_paths: dict[str, Path] = {}
    task_policy_specs: dict[str, str] = {}
    task_overrides: dict[str, dict[str, object]] = {}

    def _resolve_rel(raw_p: str) -> str:
        p = Path(str(raw_p)).expanduser()
        return str(p if p.is_absolute() else (path.parent / p).resolve())

    def _pin_rel(raw_p: str) -> tuple[Path, Path]:
        p = Path(str(raw_p)).expanduser()
        display_p = p if p.is_absolute() else (path.parent / p)
        try:
            pinned_p = display_p.resolve()
        except OSError:
            pinned_p = display_p
        return pinned_p, display_p

    for raw_tid, entry in raw_tasks.items():
        tid = str(raw_tid).upper()
        if tid not in TASKS:
            raise ValueError(f"Unknown task_id {raw_tid!r} in manifest {path}")
        if not isinstance(entry, Mapping):
            raise ValueError(f"Manifest entry for {tid} must be an object")
        merged = {**defaults, **entry}
        if isinstance(merged.get("initial_pose"), Mapping):
            task_initial_poses[tid] = _validate_pose_dict(
                merged["initial_pose"],
                allowed_dims=allowed_dims,
                context=f"manifest[{tid}].initial_pose",
            )
        ckpt = merged.get("checkpoint") or merged.get("policy_path")
        pol_spec = merged.get("policy") or merged.get("policy_factory")
        if ckpt and pol_spec:
            raise ValueError(f"Manifest task {tid} cannot specify both checkpoint and policy")
        if ckpt:
            if checkpoint_factory_builder is None:
                raise ValueError(f"Checkpoint loading is unavailable for manifest task {tid}")
            pinned_ckpt, display_ckpt = _pin_rel(str(ckpt))
            ckpt_overrides: dict[str, object] = {}
            for k in _OVERRIDE_KEYS:
                if k not in merged:
                    continue
                val = merged[k]
                if k == "temporal_ensemble_coeff":
                    ckpt_overrides[k] = _coerce_ensemble_coeff(val)
                elif k == "calibration_mode":
                    if val is not None:
                        ckpt_overrides[k] = str(val)
                elif k == "fixed_dataset":
                    if val is not None:
                        ckpt_overrides[k] = _resolve_rel(str(val))
                elif k == "goal_images":
                    if isinstance(val, Mapping):
                        ckpt_overrides[k] = {
                            str(cam): _resolve_rel(str(img_p)) for cam, img_p in val.items()
                        }
                    elif val is not None:
                        raise ValueError(f"Manifest task {tid} goal_images must be an object")
                elif val is not None:
                    ckpt_overrides[k] = val
            task_factories[tid] = checkpoint_factory_builder(
                str(pinned_ckpt),
                ckpt_device=merged.get("device"),
                ckpt_overrides=ckpt_overrides,
            )
            task_checkpoint_paths[tid] = pinned_ckpt
            task_checkpoint_display_paths[tid] = display_ckpt
            task_overrides[tid] = dict(ckpt_overrides)
        elif pol_spec:
            if has_checkpoint_cli_options:
                raise ValueError(
                    f"Manifest task {tid} uses external policy {pol_spec!r}, which cannot be "
                    "combined with checkpoint-only CLI options (--device/--fixed-*/--policy.*)"
                )
            task_factories[tid] = resolve_policy_factory(pol_spec)
            task_policy_specs[tid] = str(pol_spec)
        else:
            raise ValueError(f"Manifest task {tid} must specify 'checkpoint' or 'policy'")

    return {
        "model_name": data.get("model_name"),
        "task_policy_factories": task_factories,
        "task_initial_poses": task_initial_poses,
        "task_checkpoint_paths": task_checkpoint_paths,
        "task_checkpoint_display_paths": task_checkpoint_display_paths,
        "task_policy_specs": task_policy_specs,
        "task_overrides": task_overrides,
    }

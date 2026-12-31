"""Live `--benchmark2pro` runner and offline saved-dataset benchmark scorer."""

from __future__ import annotations

import gc
import importlib
import json
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path

from .checkpoints import (
    _coerce_ensemble_coeff,
    _discover_local_checkpoints,
    _extract_checkpoint_step,
    _filter_checkpoints_for_tasks,
    _format_ckpt_tag,
    _format_inference_summary,
    _group_datasets,
    _infer_task_hint,
    _is_ema_name,
    _normalize_dataset_name,
    _parse_inference_override_input,
    _read_checkpoint_kind,
    _read_checkpoint_meta,
    _read_dataset_tasks,
    _resolve_checkpoint_dir,
    infer_default_model_name,
)
from .dataset_metrics import (
    DemoReference,
    extract_episode_metrics,
    load_builtin_demo_refs,
    load_demo_refs,
)
from .excel_export import write_summary_xlsx
from .manifest import (
    _build_task_reset_config,
    _clamp_reset_target,
    _discover_saved_manifests,
    _infer_manifest_model_name,
    _parse_init_pose_override,
    _save_generated_manifest,
    _save_run_config,
    _validate_pose_dict,
    load_benchmark_manifest,
)
from .scoring import (
    WHITEBOARD_SUCCESS_THRESHOLD,
    EpisodeOutcome,
    EpisodeScore,
    aggregate_results,
    load_results_jsonl,
    parse_operator_tag,
    render_summary_markdown,
    score_episode,
    write_results_jsonl,
    write_summary_csv,
)
from .session import (
    EvalIdentity,
    _build_schedule,
    _json_safe,
    _pending_key,
    _record_key,
    _sanitize_slug,
    _upsert_pending,
    _upsert_record,
    _write_pending_jsonl,
    compute_eval_identity,
    default_output_dir_slug,
)
from .suite import (
    BENCHMARK2PRO_VERSION,
    TASKS,
    BenchmarkCard,
    default_cards,
    filter_cards,
    get_card,
    load_suite,
)
from .wizard import (
    _prompt_episode_judgment,
    _prompt_model_name,
    _prompt_output_dir,
    _prompt_policy_selection,
    _prompt_repeats,
    _prompt_resume_if_needed,
    _prompt_task_scope,
    _prompt_tier_scope,
    _StartupAborted,
    _step_badge,
)

# Preserve explicit backwards-compatible exports for external callers and unit tests.
__all__ = [
    "EvalIdentity",
    "_StartupAborted",
    "_EpisodeHotkeyWatcher",
    "_build_schedule",
    "_build_task_reset_config",
    "_capture_initial_reset_config",
    "_capture_live_camera_bgr",
    "_clamp_reset_target",
    "_coerce_ensemble_coeff",
    "_discover_local_checkpoints",
    "_discover_saved_manifests",
    "_extract_checkpoint_step",
    "_filter_checkpoints_for_tasks",
    "_format_ckpt_tag",
    "_format_inference_summary",
    "_group_datasets",
    "_infer_manifest_model_name",
    "_infer_task_hint",
    "_json_safe",
    "_load_and_validate_policy",
    "_merge_demo_refs",
    "_normalize_dataset_name",
    "_parse_inference_override_input",
    "_parse_init_pose_override",
    "_parse_roi",
    "_pending_key",
    "_policy_checkpoint_label",
    "_prompt_episode_judgment",
    "_prompt_model_name",
    "_prompt_output_dir",
    "_prompt_policy_selection",
    "_prompt_repeats",
    "_prompt_resume_if_needed",
    "_prompt_task_scope",
    "_prompt_tier_scope",
    "_read_checkpoint_kind",
    "_read_checkpoint_meta",
    "_read_dataset_tasks",
    "_read_fresh_snapshot",
    "_record_key",
    "_release_policy_holder",
    "_reset_robot_to_initial",
    "_resolve_checkpoint_dir",
    "_resolve_policy_factory",
    "_sanitize_slug",
    "_save_generated_manifest",
    "_save_run_config",
    "_set_policy_task",
    "_step_badge",
    "_upsert_pending",
    "_upsert_record",
    "_validate_pose_dict",
    "_write_pending_jsonl",
    "backfill_result",
    "compute_eval_identity",
    "default_output_dir_slug",
    "infer_default_model_name",
    "load_benchmark_manifest",
    "parse_operator_tag",
    "run_benchmark2pro",
    "score_saved_dataset",
]


def _set_policy_task(policy, prompt: str) -> None:
    """Propagate per-card prompt to a policy or wrapper without triggering lazy __getattr__."""
    visited: set[int] = set()
    queue: list[tuple[object, int]] = [(policy, 0)]
    while queue:
        obj, depth = queue.pop(0)
        if obj is None or id(obj) in visited or depth > 4:
            continue
        visited.add(id(obj))
        inst_dict = getattr(obj, "__dict__", None)
        if isinstance(inst_dict, dict):
            if "task" in inst_dict:
                try:
                    obj.task = prompt
                except Exception:
                    pass
            for attr in ("policy", "_policy", "wrapped", "_wrapped"):
                child = inst_dict.get(attr)
                if child is not None:
                    queue.append((child, depth + 1))


def _resolve_policy_factory(policy_factory):
    if callable(policy_factory):
        return policy_factory
    module, separator, name = str(policy_factory).partition(":")
    if not separator or not module or not name.isidentifier():
        raise ValueError("--policy must be an importable module:factory")
    factory = getattr(importlib.import_module(module), name, None)
    if not callable(factory):
        raise ValueError("Policy factory is not callable")
    return factory


def _parse_roi(roi_str: str | None) -> tuple[int, int, int, int] | None:
    if not roi_str:
        return None
    parts = [int(p.strip()) for p in roi_str.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected ROI as 'x,y,w,h', got {roi_str!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def _merge_demo_refs(refs_path: str | Path | None) -> dict[str, DemoReference]:
    """Load frozen built-in official demo_refs_v1.json and overlay optional user override."""
    refs = load_builtin_demo_refs()
    if refs_path is not None:
        refs.update(load_demo_refs(refs_path))
    return refs


class _EpisodeHotkeyWatcher:
    """Non-blocking POSIX TTY hotkey watcher for live early task completion / safety stop."""

    def __init__(self, stop_event: threading.Event, *, enabled: bool = True):
        self.stop_event = stop_event
        self.enabled = enabled
        self.reason: str | None = None  # "done" | "safety" | None
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self._fd: int | None = None
        self._old_settings = None

    def __enter__(self) -> _EpisodeHotkeyWatcher:
        if not self.enabled:
            return self
        try:
            if not sys.stdin or not sys.stdin.isatty():
                return self
            import select
            import termios
            import tty

            self._fd = sys.stdin.fileno()
            self._old_settings = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)

            def _watch():
                while not self._done.is_set() and not self.stop_event.is_set():
                    try:
                        ready, _, _ = select.select([self._fd], [], [], 0.05)
                    except Exception:
                        break
                    if not ready:
                        continue
                    try:
                        ch = sys.stdin.read(1)
                    except Exception:
                        break
                    if ch in ("\n", "\r", " "):
                        self.reason = "done"
                        self.stop_event.set()
                        break
                    if ch.lower() == "x" or ch == "\x1b":
                        self.reason = "safety"
                        self.stop_event.set()
                        break

            self._thread = threading.Thread(target=_watch, daemon=True, name="Benchmark2ProHotkey")
            self._thread.start()
        except Exception:
            self._restore()
        return self

    def _restore(self) -> None:
        if self._fd is not None and self._old_settings is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass
            self._old_settings = None

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=0.3)
        self._restore()
        return False


def _read_fresh_snapshot(client, robot_model: str, *, timeout_s: float = 5.0):
    """Fetch a fresh controllable Host snapshot with bounded retry (mirrors evaluation.py)."""
    from alohamini.apps.evaluation import EvaluationGuard
    from alohamini.errors import ResponseTimeoutError

    guard = EvaluationGuard(client, robot_model)
    deadline = time.monotonic() + timeout_s
    read_fn = getattr(client, "refresh", client.read)
    last_snap = None
    while True:
        try:
            snap = read_fn()
            guard.check(snap)
            if guard.ready:
                return snap
            last_snap = snap
        except ResponseTimeoutError:
            pass
        if time.monotonic() >= deadline:
            if last_snap is not None:
                return last_snap
            raise ResponseTimeoutError("No fresh Host feedback available")
        time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))


def _capture_live_camera_bgr(client, camera: str | None, *, timeout_s: float = 1.5) -> tuple | None:
    """Capture a fresh live BGR frame (waking Host JPEG encoders after state-only reset)."""
    try:
        import cv2
        import numpy as np

        from alohamini.errors import ResponseTimeoutError

        from .vision import _pick_camera_name

        read_fn = getattr(client, "refresh", None) or client.read
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                snap = read_fn(include_images=True)
            except ResponseTimeoutError:
                snap = None
            images = getattr(snap, "images", None) if snap is not None else None
            if isinstance(images, Mapping) and images:
                chosen = _pick_camera_name(list(images), camera)
                raw = images[chosen]
                if isinstance(raw, (bytes, bytearray, memoryview)):
                    from alohamini.datasets.images import decode_host_image

                    arr = decode_host_image(bytes(raw))
                else:
                    arr = np.asarray(raw)
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    # Host snapshots decode to RGB; OpenCV expects BGR.
                    bgr = cv2.cvtColor(arr[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
                    return bgr, chosen
            if time.monotonic() >= deadline:
                return None
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    except Exception:
        return None


def _capture_initial_reset_config(snapshot, robot_model: str) -> dict | None:
    """Capture full 18-DoF pose (arms + lift + base vel=0) as a validated v1 reset config."""
    from alohamini.fixed import capture, dimensions

    payload = snapshot.payload
    dims = dimensions(["arm_left", "arm_right", "base", "lift_axis"], robot_model)
    selected = [name for name in dims if name in payload]
    if not selected:
        return None
    config = capture(snapshot, selected)
    config["source"] = "benchmark2pro_startup_pose"
    return config


def _policy_checkpoint_label(policy) -> str | None:
    for attr in ("checkpoint", "checkpoint_path"):
        val = getattr(policy, attr, None)
        if isinstance(val, (str, Path)):
            return str(val)
    return None


def _release_policy_holder(holder: list) -> None:
    """Close active policy, clear reference, and reclaim GPU VRAM before loading next task."""
    policy = holder[0] if holder else None
    if holder:
        holder[0] = None
    if policy is None:
        return
    if getattr(policy, "asynchronous", False) is True:
        try:
            policy.close()
        except Exception:
            pass
    del policy
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_and_validate_policy(factory, *, fps: int):
    policy = factory()
    if getattr(policy, "tcp_reference_actions", False) is True:
        from alohamini.learning.trajectory_execution import prepare_execution

        policy = prepare_execution(policy, control_fps=fps)
    if not all(callable(getattr(policy, m, None)) for m in ("reset", "select_action")):
        raise ValueError("Policy must provide reset() and select_action(snapshot)")
    if not isinstance(getattr(policy, "robot_metadata", None), Mapping):
        raise ValueError("Policy must declare its trained robot_metadata")
    return policy


def _reset_robot_to_initial(
    client, robot_model: str, reset_config: Mapping | None, expected_metadata: Mapping
) -> bool:
    """Smoothly restore arms and lift to recorded initial ready pose via fixed.restore."""
    if not reset_config:
        return False
    from alohamini.apps.teleoperation import stop_owned_robot
    from alohamini.fixed import restore

    identity = None
    try:
        identity = restore(
            client,
            robot_model,
            dict(reset_config),
            timeout_s=60.0,
            expected_metadata=expected_metadata,
        )
        return True
    except Exception as exc:
        print(f"[RESET] 自动平滑复位未完成（{exc}），请手动确认机械臂回到起始位。", file=sys.stderr)
        return False
    finally:
        try:
            stop_owned_robot(client, robot_model, identity)
        except Exception:
            pass


def run_benchmark2pro(
    host: str,
    robot_model: str,
    *,
    policy_factory=None,
    task_policy_factories: Mapping[str, Callable] | None = None,
    manifest_initial_poses: Mapping[str, Mapping[str, float]] | None = None,
    checkpoint_factory_builder: Callable[..., Callable] | None = None,
    manifest_defaults: Mapping[str, object] | None = None,
    has_checkpoint_cli_options: bool = False,
    policy_hint: str | None = None,
    primary_checkpoint_path: str | Path | None = None,
    primary_checkpoint_display_path: str | Path | None = None,
    primary_policy_spec: str | None = None,
    task_checkpoint_paths: Mapping[str, str | Path] | None = None,
    task_checkpoint_display_paths: Mapping[str, str | Path] | None = None,
    task_policy_specs: Mapping[str, str] | None = None,
    task_manifest_overrides: Mapping[str, Mapping[str, object]] | None = None,
    execution_summary: Mapping[str, object] | None = None,
    interactive_setup: bool = False,
    prompt_model_name: bool = False,
    prompt_tiers: bool = False,
    prompt_output_dir: bool = False,
    resume_explicit: bool = False,
    fps: int = 30,
    reset_time_s: float = 0.0,
    dataset_name: str | None = None,
    model_name: str = "policy",
    suite_path: str | Path | None = None,
    tasks: Sequence[str] | None = None,
    tiers: Sequence[str] | None = None,
    card_ids: Sequence[str] | None = None,
    include_semantic: bool = True,
    desktop_only: bool = False,
    repeats: int | None = 1,
    order: str = "card",
    auto_reset: bool = True,
    init_pose_path: str | Path | Mapping | None = None,
    refs_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    whiteboard_camera: str | None = None,
    whiteboard_roi: str | None = None,
    non_interactive: bool = False,
    input_fn: Callable[[str], str] | None = None,
    judge_fn: Callable[[BenchmarkCard, object, float | None], dict] | None = None,
    resume: bool = False,
) -> dict:
    """Execute the frozen benchmark2pro card sequence on a live robot (or mocked HostClient).

    Key field-tested ergonomics:
    - Built-in official T_demo/L_demo + dataset frame-0 initial_pose (demo_refs_v1.json) are
      auto-loaded; every episode (starting from Episode 1) resets smoothly BEFORE inference starts.
    - Exact episode wall clock starts inside `run_evaluation()` right after preparation & reset,
      so pre-episode fixed.restore() never inflates real_time, E_time, or EPH.
    - Separates display `model_name` from evaluation identity (`eval_id`) covering checkpoint
      version, EMA flag, step, and effective inference config so variants never collide in resume,
      JSONL upsert, or aggregated reports.
    - Interactive runs support a unified step-by-step startup wizard, immutable per-run config
      snapshots (`run_configs/`), and fill-in-the-blank episode judgment.
    """
    from alohamini.analysis.provenance import capture_policy, write_evaluation
    from alohamini.apps.evaluation import (
        EvaluationGuard,
        _bind_calibration,
        _capture_current_targets,
        _log_fixed_targets,
        run_evaluation,
    )
    from alohamini.apps.replay import check_calibration
    from alohamini.client import HostClient
    from alohamini.datasets.record import LocalDataset, preserve_dataset
    from alohamini.paths import WorkspacePaths

    if repeats is not None and repeats < 1:
        raise ValueError("--benchmark-repeats must be >= 1")
    if order not in ("card", "round"):
        raise ValueError(f"--benchmark-order must be 'card' or 'round', got {order!r}")
    if input_fn is None:
        input_fn = input
    can_prompt_policy = interactive_setup and not non_interactive
    if policy_factory is None and not task_policy_factories and not can_prompt_policy:
        raise ValueError("Provide policy_factory or task_policy_factories")

    cards = load_suite(suite_path) if suite_path is not None else default_cards()
    refs = _merge_demo_refs(refs_path)
    roi_tuple = _parse_roi(whiteboard_roi)
    init_pose_override = _parse_init_pose_override(init_pose_path, robot_model=robot_model)
    ws_paths = WorkspacePaths()

    default_factory = (
        _resolve_policy_factory(policy_factory) if policy_factory is not None else None
    )
    per_task_factories: dict[str, Callable] = {
        str(k).upper(): _resolve_policy_factory(v) for k, v in (task_policy_factories or {}).items()
    }
    active_manifest_poses: dict[str, dict[str, float]] = {
        str(k).upper(): dict(v) for k, v in (manifest_initial_poses or {}).items()
    }

    chosen_tasks = list(tasks) if tasks is not None else None
    chosen_tiers = list(tiers) if tiers is not None else None
    chosen_include_semantic = bool(include_semantic)
    chosen_desktop = bool(desktop_only)
    chosen_model_name = model_name
    chosen_output_dir = output_dir
    output_dir_custom = output_dir is not None
    chosen_resume = bool(resume)
    generated_manifest_entries: dict[str, dict[str, str]] | None = None

    def _pin_path(raw_p: str | Path) -> tuple[Path, Path]:
        disp = Path(raw_p).expanduser()
        try:
            pinned = disp.resolve()
        except OSError:
            pinned = disp
        return pinned, disp

    active_ckpt_path: Path | None = None
    active_ckpt_display_path: Path | None = None
    if primary_checkpoint_path is not None:
        active_ckpt_path, inferred_disp = _pin_path(primary_checkpoint_path)
        active_ckpt_display_path = (
            Path(primary_checkpoint_display_path).expanduser()
            if primary_checkpoint_display_path is not None
            else inferred_disp
        )
    active_policy_spec: str | None = (
        primary_policy_spec
        if primary_policy_spec is not None
        else (policy_factory if isinstance(policy_factory, str) else None)
    )
    active_task_ckpts: dict[str, Path] = {}
    active_task_ckpt_display_paths: dict[str, Path] = {}
    for k, v in (task_checkpoint_paths or {}).items():
        tid_u = str(k).upper()
        pinned_t, disp_t = _pin_path(v)
        active_task_ckpts[tid_u] = pinned_t
        active_task_ckpt_display_paths[tid_u] = disp_t
    for k, v in (task_checkpoint_display_paths or {}).items():
        active_task_ckpt_display_paths[str(k).upper()] = Path(v).expanduser()
    active_task_policy_specs: dict[str, str] = {
        str(k).upper(): str(v) for k, v in (task_policy_specs or {}).items()
    }
    for k, v in (task_policy_factories or {}).items():
        if isinstance(v, str):
            active_task_policy_specs.setdefault(str(k).upper(), v)
    active_task_overrides: dict[str, dict[str, object]] = {
        str(k).upper(): dict(v) for k, v in (task_manifest_overrides or {}).items()
    }
    loaded_external_manifest = bool(task_policy_factories)
    effective_overrides: dict[str, object] = dict(manifest_defaults or {})
    policy_source_label = policy_hint or (
        f"按任务 {len(per_task_factories)} 个权重" if per_task_factories else "自定义策略"
    )

    if (
        chosen_tasks is None
        and card_ids is None
        and not chosen_desktop
        and suite_path is None
        and default_factory is None
        and per_task_factories
    ):
        # Manifest-only run defaults to the tasks declared in the manifest.
        chosen_tasks = sorted(per_task_factories)

    # Validate explicit card/suite/task/tier CLI filters early before asking wizard prompts.
    if card_ids is not None or suite_path is not None:
        pre_matched = filter_cards(
            cards,
            tasks=chosen_tasks,
            tiers=chosen_tiers,
            card_ids=card_ids,
            include_semantic=chosen_include_semantic,
            desktop_only=chosen_desktop,
        )
        if not pre_matched:
            raise ValueError("No benchmark2pro cards matched the requested filters")

    with ExitStack() as cleanup:
        policy_holder: list = [None]
        cleanup.callback(lambda: _release_policy_holder(policy_holder))
        active_policy_task: str | None = None
        active_policy_factory: Callable | None = None

        # For non-wizard runs with one shared policy, keep pre-loading before prompts so
        # direct programmatic callers retain policy.task hint and immediate validation.
        if not interactive_setup and default_factory is not None and not per_task_factories:
            policy_holder[0] = _load_and_validate_policy(default_factory, fps=fps)
            active_policy_factory = default_factory
            if active_ckpt_path is None:
                lbl = _policy_checkpoint_label(policy_holder[0])
                if lbl:
                    active_ckpt_path, active_ckpt_display_path = _pin_path(lbl)

        wizard_step = 0
        wizard_header_printed = False

        def _next_wizard_prefix() -> str:
            nonlocal wizard_step, wizard_header_printed
            if not interactive_setup:
                return ""
            if not wizard_header_printed:
                print(
                    "\n============================================================\n"
                    "【AlohaMini-Bench 启动配置】按步选择，直接回车采用默认项，输入 q 退出\n"
                    "============================================================",
                    flush=True,
                )
                wizard_header_printed = True
            badge = _step_badge(wizard_step)
            wizard_step += 1
            return f"{badge} "

        try:
            # Step 1: Task scope
            if (
                not non_interactive
                and chosen_tasks is None
                and card_ids is None
                and not chosen_desktop
                and suite_path is None
            ):
                hint = _infer_task_hint(
                    policy_holder[0],
                    chosen_model_name,
                    extra_hint=policy_hint,
                )
                chosen_tasks, chosen_desktop = _prompt_task_scope(
                    input_fn,
                    suggested_task=hint,
                    step_prefix=_next_wizard_prefix(),
                    allow_quit=interactive_setup,
                )

            # Determine active task IDs for policy & tier prompts
            if card_ids is not None or suite_path is not None:
                scoped_cards = filter_cards(
                    cards,
                    tasks=chosen_tasks,
                    tiers=chosen_tiers,
                    card_ids=card_ids,
                    include_semantic=chosen_include_semantic,
                    desktop_only=chosen_desktop,
                )
                effective_tasks = list(dict.fromkeys(c.task_id for c in scoped_cards))
            elif chosen_tasks is not None:
                effective_tasks = list(chosen_tasks)
            elif chosen_desktop:
                effective_tasks = [tid for tid, spec in TASKS.items() if spec.desktop]
            else:
                effective_tasks = sorted(TASKS)

            # Step 2: Policy / checkpoint selection (when omitted on CLI)
            if can_prompt_policy and default_factory is None and not per_task_factories:
                picked = _prompt_policy_selection(
                    input_fn,
                    selected_tasks=effective_tasks,
                    checkpoint_factory_builder=checkpoint_factory_builder,
                    robot_model=robot_model,
                    runs_root=ws_paths.runs,
                    logs_root=ws_paths.logs,
                    refs=refs,
                    has_checkpoint_cli_options=has_checkpoint_cli_options,
                    require_all_tasks=(card_ids is not None),
                    step_prefix=_next_wizard_prefix(),
                    resolve_policy_factory=_resolve_policy_factory,
                )
                default_factory = picked["default_factory"]
                per_task_factories = dict(picked["per_task_factories"])
                active_manifest_poses.update(picked["manifest_initial_poses"])
                policy_source_label = picked["source_label"]
                generated_manifest_entries = picked["generated_manifest_entries"]
                if picked.get("selected_checkpoint_path") is not None:
                    active_ckpt_path, inferred_disp = _pin_path(picked["selected_checkpoint_path"])
                    raw_disp = picked.get("selected_checkpoint_display_path")
                    active_ckpt_display_path = (
                        Path(raw_disp).expanduser() if raw_disp is not None else inferred_disp
                    )
                if picked.get("selected_policy_spec") is not None:
                    active_policy_spec = str(picked["selected_policy_spec"])
                if picked.get("per_task_checkpoint_paths"):
                    active_task_ckpts = {}
                    active_task_ckpt_display_paths = {}
                    raw_disp_map = picked.get("per_task_checkpoint_display_paths") or {}
                    for k, v in picked["per_task_checkpoint_paths"].items():
                        tid_u = str(k).upper()
                        pinned_t, disp_t = _pin_path(v)
                        active_task_ckpts[tid_u] = pinned_t
                        raw_t_disp = raw_disp_map.get(k) or raw_disp_map.get(tid_u)
                        active_task_ckpt_display_paths[tid_u] = (
                            Path(raw_t_disp).expanduser() if raw_t_disp is not None else disp_t
                        )
                if picked.get("per_task_policy_specs"):
                    active_task_policy_specs = {
                        str(k).upper(): str(v) for k, v in picked["per_task_policy_specs"].items()
                    }
                if picked.get("per_task_overrides"):
                    active_task_overrides = {
                        str(k).upper(): dict(v) for k, v in picked["per_task_overrides"].items()
                    }
                loaded_external_manifest = bool(
                    per_task_factories and not generated_manifest_entries
                )
                if prompt_model_name and picked.get("inferred_model_name"):
                    chosen_model_name = str(picked["inferred_model_name"])
                if picked.get("manifest_tasks") is not None:
                    m_tasks = list(picked["manifest_tasks"])
                    if card_ids is None:
                        chosen_tasks = [t for t in effective_tasks if t in m_tasks]
                        chosen_desktop = False
                        if chosen_tasks != effective_tasks:
                            print(
                                f"  [BENCH] 已按权重覆盖范围调整本次任务为: "
                                f"{', '.join(chosen_tasks)}",
                                flush=True,
                            )
                        effective_tasks = list(chosen_tasks)

            # Step 3: Difficulty tier / semantic card selection
            if (
                interactive_setup
                and not non_interactive
                and prompt_tiers
                and chosen_tiers is None
                and card_ids is None
                and suite_path is None
            ):
                task_cards = filter_cards(
                    cards,
                    tasks=chosen_tasks,
                    include_semantic=chosen_include_semantic,
                    desktop_only=chosen_desktop,
                )
                has_semantic = chosen_include_semantic and any(c.language_only for c in task_cards)
                chosen_tiers, chosen_include_semantic = _prompt_tier_scope(
                    input_fn,
                    has_semantic=has_semantic,
                    step_prefix=_next_wizard_prefix(),
                )

            selected_cards = filter_cards(
                cards,
                tasks=chosen_tasks,
                tiers=chosen_tiers,
                card_ids=card_ids,
                include_semantic=chosen_include_semantic,
                desktop_only=chosen_desktop,
            )
            if not selected_cards:
                raise ValueError("No benchmark2pro cards matched the requested filters")

            # Step 4: Repeat count K
            if repeats is None:
                repeats = (
                    1
                    if non_interactive
                    else _prompt_repeats(
                        input_fn,
                        step_prefix=_next_wizard_prefix(),
                        allow_quit=interactive_setup,
                    )
                )

            # Verify every selected task has a policy factory before connecting to hardware.
            for card in selected_cards:
                if card.task_id not in per_task_factories and default_factory is None:
                    raise ValueError(
                        f"No checkpoint/policy configured for task {card.task_id} in manifest"
                    )

            active_tids = list(dict.fromkeys(c.task_id for c in selected_cards))
            schedule = _build_schedule(selected_cards, repeats=repeats, order=order)
            stamp = time.strftime("%Y%m%d_%H%M%S")

            def _task_source_paths(tid: str) -> tuple[Path | None, Path | None, str | None]:
                if tid in per_task_factories:
                    return (
                        active_task_ckpts.get(tid),
                        active_task_ckpt_display_paths.get(tid),
                        active_task_policy_specs.get(tid),
                    )
                return active_ckpt_path, active_ckpt_display_path, active_policy_spec

            def _compute_task_identities() -> dict[str, EvalIdentity]:
                identities: dict[str, EvalIdentity] = {}
                for tid in active_tids:
                    ckpt_p, disp_p, pol_spec = _task_source_paths(tid)
                    merged_ov = {**effective_overrides, **active_task_overrides.get(tid, {})}
                    identities[tid] = compute_eval_identity(
                        checkpoint_path=ckpt_p,
                        display_path=disp_p,
                        policy_spec=pol_spec,
                        overrides=merged_ov or None,
                        execution_summary=execution_summary,
                    )
                return identities

            task_identities = _compute_task_identities()

            def _resolve_out_root() -> Path:
                if chosen_output_dir is not None:
                    return Path(chosen_output_dir).expanduser().resolve()
                if interactive_setup and not non_interactive and prompt_output_dir:
                    slug = default_output_dir_slug(chosen_model_name, task_identities)
                    return (ws_paths.logs / slug).resolve()
                return (
                    ws_paths.logs / "benchmark2pro" / f"{_sanitize_slug(chosen_model_name)}_{stamp}"
                )

            def _inspect_out_root(target_dir: Path) -> tuple[list[EpisodeScore], list[dict], int]:
                res_p = target_dir / "results.jsonl"
                ex_recs: list[EpisodeScore] = load_results_jsonl(res_p) if res_p.is_file() else []
                pend_list: list[dict] = []
                pend_p = target_dir / "pending_annotations.jsonl"
                if pend_p.is_file():
                    for raw_ln in pend_p.read_text(encoding="utf-8").splitlines():
                        raw_ln = raw_ln.strip()
                        if raw_ln:
                            pend_list = _upsert_pending(pend_list, json.loads(raw_ln))
                ex_keys: set[tuple[str, str, int, str]] = {_record_key(r) for r in ex_recs} | {
                    _pending_key(entry) for entry in pend_list
                }
                ov_cnt = sum(
                    1
                    for card, r_idx in schedule
                    if (
                        chosen_model_name,
                        task_identities[card.task_id].eval_id or "",
                        r_idx,
                        card.card_id,
                    )
                    in ex_keys
                )
                return ex_recs, pend_list, ov_cnt

            out_root = _resolve_out_root()
            existing_records, pending_entries, overlap_count = _inspect_out_root(out_root)
            if (
                interactive_setup
                and not non_interactive
                and not resume_explicit
                and not chosen_resume
                and overlap_count > 0
            ):
                chosen_resume = _prompt_resume_if_needed(
                    input_fn,
                    overlap_count=overlap_count,
                    total_planned=len(schedule),
                    out_root=out_root,
                )

            def _compute_remaining(
                ex_recs: list[EpisodeScore], pend_list: list[dict], use_resume: bool
            ) -> list[tuple[BenchmarkCard, int]]:
                if not use_resume:
                    return list(schedule)
                ex_keys = {_record_key(r) for r in ex_recs} | {
                    _pending_key(entry) for entry in pend_list
                }
                return [
                    (card, r_idx)
                    for card, r_idx in schedule
                    if (
                        chosen_model_name,
                        task_identities[card.task_id].eval_id or "",
                        r_idx,
                        card.card_id,
                    )
                    not in ex_keys
                ]

            remaining_schedule = _compute_remaining(
                existing_records, pending_entries, chosen_resume
            )

            # Plan summary + inline edit ('e') for name / output dir / inference overrides.
            if interactive_setup and not non_interactive:
                while True:
                    primary_meta = None
                    meta_ckpts: list[Path] = []
                    if (
                        active_ckpt_path is not None
                        and (active_ckpt_path / "policy.json").is_file()
                    ):
                        primary_meta = _read_checkpoint_meta(
                            active_ckpt_path, is_ema=_is_ema_name(active_ckpt_path.name)
                        )
                        meta_ckpts.append(active_ckpt_path)
                    elif active_task_ckpts:
                        for tid in active_tids:
                            p = active_task_ckpts.get(tid)
                            if p is not None and (p / "policy.json").is_file():
                                meta_ckpts.append(p)
                        if len(meta_ckpts) == 1:
                            primary_meta = _read_checkpoint_meta(
                                meta_ckpts[0], is_ema=_is_ema_name(meta_ckpts[0].name)
                            )

                    meta_badge = _format_ckpt_tag(primary_meta) if primary_meta else ""
                    if active_task_overrides:
                        per_t_parts: list[str] = []
                        for tid in active_tids[:3]:
                            t_p = active_task_ckpts.get(tid)
                            t_meta = (
                                _read_checkpoint_meta(t_p, is_ema=_is_ema_name(t_p.name))
                                if t_p is not None and (t_p / "policy.json").is_file()
                                else None
                            )
                            t_ov = {**effective_overrides, **active_task_overrides.get(tid, {})}
                            t_sum = _format_inference_summary(t_meta, t_ov, execution_summary)
                            per_t_parts.append(f"{tid}: {t_sum}")
                        infer_line = " ; ".join(per_t_parts) + (
                            " ; ..." if len(active_tids) > 3 else ""
                        )
                    else:
                        infer_line = _format_inference_summary(
                            primary_meta, effective_overrides, execution_summary
                        )
                    trained_tasks: list[str] = []
                    for cp in meta_ckpts[:2]:
                        ds_name_meta = _read_checkpoint_meta(cp).get("dataset")
                        for t_str in _read_dataset_tasks(
                            str(ds_name_meta) if ds_name_meta else None, ws_paths.datasets
                        ):
                            if t_str not in trained_tasks:
                                trained_tasks.append(t_str)

                    plan_tasks = ", ".join(active_tids)
                    plan_tiers = ", ".join(dict.fromkeys(c.tier for c in selected_cards))
                    resume_note = (
                        f"（续测跳过已完成 {len(schedule) - len(remaining_schedule)} 轮，"
                        f"待测 {len(remaining_schedule)} 轮）"
                        if chosen_resume and len(remaining_schedule) < len(schedule)
                        else ""
                    )
                    reset_summary = (
                        "开启（每回合推理前归位 18 维初始姿态）" if auto_reset else "关闭"
                    )
                    unique_eids = list(
                        dict.fromkeys(
                            ident.eval_id
                            for ident in task_identities.values()
                            if ident.eval_id is not None
                        )
                    )
                    plan_lines = [
                        "\n------------------------------------------------------------",
                        "【本次评测计划】",
                        f"  策略名称: {chosen_model_name}{meta_badge}",
                        f"  权重来源: {policy_source_label}",
                        f"  推理参数: {infer_line}",
                    ]
                    if unique_eids:
                        eid_disp = (
                            unique_eids[0]
                            if len(unique_eids) == 1
                            else f"{unique_eids[0]} 等 {len(unique_eids)} 项"
                        )
                        plan_lines.append(f"  评测标识: {eid_disp}")
                    if trained_tasks:
                        vocab_disp = " | ".join(trained_tasks[:6]) + (
                            " | ..." if len(trained_tasks) > 6 else ""
                        )
                        plan_lines.append(f"  训练词表: {vocab_disp}")
                        card_prompts_low = {c.prompt.strip().lower() for c in selected_cards}
                        trained_low = {t.strip().lower() for t in trained_tasks}
                        if not (card_prompts_low <= trained_low):
                            plan_lines.append(
                                "  [提示] 题卡指令与训练词表句式不同，"
                                "开跑前请按每卡【现场布置】核对实物颜色。"
                            )
                    plan_lines.extend(
                        [
                            f"  任务范围: {plan_tasks} | 档位: {plan_tiers}",
                            f"  评测规模: {len(selected_cards)} 张题卡 × {repeats} 轮 = "
                            f"{len(schedule)} 回合{resume_note}",
                            f"  自动复位: {reset_summary}",
                            f"  输出目录: {out_root}",
                            "------------------------------------------------------------",
                        ]
                    )
                    print("\n".join(plan_lines), flush=True)

                    if (
                        wizard_step == 0 and not prompt_model_name and not prompt_output_dir
                    ) or not remaining_schedule:
                        break
                    confirm = (
                        input_fn(
                            "确认开始并连接机器人？"
                            "[直接回车/y 开始，e 修改名称/输出/推理参数，n/q 取消]: "
                        )
                        .strip()
                        .lower()
                    )
                    if confirm in ("", "y", "yes"):
                        break
                    if confirm in ("q", "n", "no"):
                        raise _StartupAborted()
                    if confirm in ("e", "edit"):
                        prev_model = chosen_model_name
                        prev_out = out_root
                        prev_identities = dict(task_identities)
                        chosen_model_name = _prompt_model_name(
                            input_fn, default_name=chosen_model_name, step_prefix="  "
                        )
                        if not output_dir_custom and chosen_model_name != prev_model:
                            chosen_output_dir = None
                        new_out = _prompt_output_dir(
                            input_fn,
                            default_dir=_resolve_out_root(),
                            step_prefix="  ",
                        )
                        if new_out != _resolve_out_root():
                            chosen_output_dir = new_out
                            output_dir_custom = True
                        can_edit_infer = bool(
                            checkpoint_factory_builder is not None
                            and not loaded_external_manifest
                            and (active_ckpt_path is not None or active_task_ckpts)
                        )
                        if can_edit_infer:
                            from alohamini.fixed import dimensions

                            while True:
                                ov_raw = input_fn(
                                    "  推理覆盖（如 n_action_steps=20 te=none "
                                    "fixed=base fixed_current=arm_right；回车保持）: "
                                ).strip()
                                if not ov_raw:
                                    break
                                if ov_raw.lower() == "q":
                                    raise _StartupAborted()
                                try:
                                    new_ov = _parse_inference_override_input(
                                        ov_raw, robot_model=robot_model
                                    )
                                    cand_overrides = {**effective_overrides, **new_ov}
                                    # Validate fixed / fixed_current disjointness before commit.
                                    fd_sel = cand_overrides.get("fixed_dimensions")
                                    fc_sel = cand_overrides.get("fixed_current")
                                    fd_dims = (
                                        set(dimensions(fd_sel, robot_model)) if fd_sel else set()
                                    )
                                    fc_dims = (
                                        set(dimensions(fc_sel, robot_model)) if fc_sel else set()
                                    )
                                    overlap_dims = sorted(fd_dims & fc_dims)
                                    if overlap_dims:
                                        raise ValueError(
                                            "fixed 与 fixed_current 不能重叠: "
                                            f"{', '.join(overlap_dims)}"
                                        )
                                    cand_dev = cand_overrides.get("device")
                                    cand_ckpt_ov = {
                                        k: v for k, v in cand_overrides.items() if k != "device"
                                    }
                                    if active_ckpt_path is not None:
                                        cand_default = checkpoint_factory_builder(
                                            str(active_ckpt_path),
                                            ckpt_device=cand_dev,
                                            ckpt_overrides=cand_ckpt_ov,
                                        )
                                        default_factory = cand_default
                                    elif active_task_ckpts:
                                        cand_per_task: dict[str, Callable] = {}
                                        for tid, ck_p in active_task_ckpts.items():
                                            cand_per_task[tid] = checkpoint_factory_builder(
                                                str(ck_p),
                                                ckpt_device=cand_dev,
                                                ckpt_overrides=cand_ckpt_ov,
                                            )
                                        per_task_factories.update(cand_per_task)
                                    effective_overrides = cand_overrides
                                    break
                                except Exception as exc:
                                    print(f"    参数有误: {exc}", flush=True)
                        elif loaded_external_manifest:
                            print(
                                "  （已加载外部多任务清单；如需修改逐任务推理参数，"
                                "请编辑清单 JSON）",
                                flush=True,
                            )

                        task_identities = _compute_task_identities()
                        out_root = _resolve_out_root()
                        if (
                            out_root != prev_out
                            or chosen_model_name != prev_model
                            or task_identities != prev_identities
                        ):
                            existing_records, pending_entries, overlap_count = _inspect_out_root(
                                out_root
                            )
                            chosen_resume = bool(resume)
                            if not resume_explicit and not chosen_resume and overlap_count > 0:
                                chosen_resume = _prompt_resume_if_needed(
                                    input_fn,
                                    overlap_count=overlap_count,
                                    total_planned=len(schedule),
                                    out_root=out_root,
                                )
                            remaining_schedule = _compute_remaining(
                                existing_records, pending_entries, chosen_resume
                            )
                        continue
                    print("输入无效，请按回车/y 开始，e 修改设置，或 n/q 取消。", flush=True)
        except _StartupAborted:
            print("[BENCH] 已取消本次评测，未连接机器人。", flush=True)
            return {
                "aborted": True,
                "output_dir": None,
                "dataset_root": None,
                "results_jsonl": None,
                "pending_annotations_jsonl": None,
                "run_config_json": None,
                "summary_csv": None,
                "summary_md": None,
                "summary_xlsx": None,
                "trial_count": 0,
                "pending_count": 0,
                "summary": None,
            }

        results_path = out_root / "results.jsonl"
        pending_path = out_root / "pending_annotations.jsonl"
        model_name = chosen_model_name
        manifest_initial_poses = active_manifest_poses
        out_root.mkdir(parents=True, exist_ok=True)

        records: list[EpisodeScore] = list(existing_records)
        if not remaining_schedule:
            # Never overwrite run_manifest.json or write empty run_configs on a 0-trial resume.
            if interactive_setup and not non_interactive:
                print(
                    f"[BENCH] 所选 {len(schedule)} 轮题卡均已完成，直接刷新汇总报表。",
                    flush=True,
                )
            summary = aggregate_results(records, cards=cards)
            md = render_summary_markdown(summary)
            (out_root / "summary.md").write_text(md, encoding="utf-8")
            xlsx_path = write_summary_xlsx(records, out_root / "summary.xlsx", cards=cards)
            return {
                "output_dir": str(out_root),
                "dataset_root": None,
                "results_jsonl": str(results_path),
                "pending_annotations_jsonl": str(pending_path) if pending_entries else None,
                "run_config_json": None,
                "summary_csv": str(out_root / "summary.csv"),
                "summary_md": str(out_root / "summary.md"),
                "summary_xlsx": str(xlsx_path),
                "trial_count": len(records),
                "pending_count": len(pending_entries),
                "summary": summary,
            }

        ds_name = dataset_name or f"benchmark2pro_{stamp}"
        ds_path = WorkspacePaths().dataset(ds_name)
        if ds_path.exists():
            raise FileExistsError(f"Benchmark evaluation dataset already exists: {ds_path}")

        verified_tasks: set[str] = set()

        def _verify_loaded_policy_identity(task_id: str, loaded_policy) -> bool:
            """Re-verify loaded policy checkpoint against planned identity to prevent drift.

            Returns True if task_identities changed.
            """
            verified_tasks.add(task_id)
            loaded_lbl = _policy_checkpoint_label(loaded_policy)
            if not loaded_lbl:
                return False
            loaded_pinned, _ = _pin_path(loaded_lbl)
            planned = task_identities.get(task_id)
            _, planned_disp, pol_spec = _task_source_paths(task_id)
            use_disp = (
                planned_disp
                if (planned is not None and planned.checkpoint_path == str(loaded_pinned))
                else loaded_pinned
            )
            merged_ov = {**effective_overrides, **active_task_overrides.get(task_id, {})}
            verified = compute_eval_identity(
                checkpoint_path=loaded_pinned,
                display_path=use_disp,
                policy_spec=pol_spec,
                overrides=merged_ov or None,
                execution_summary=execution_summary,
            )
            if planned is not None and planned.eval_id == verified.eval_id:
                return False
            if (
                planned is not None
                and planned.eval_id is not None
                and planned.checkpoint_path is not None
            ):
                print(
                    f"[WARN] {task_id} 实际加载权重身份与计划不同 "
                    f"({planned.eval_id} -> {verified.eval_id})，已按实际加载权重记录结果。",
                    file=sys.stderr,
                    flush=True,
                )
            task_identities[task_id] = verified
            if task_id in per_task_factories:
                active_task_ckpts[task_id] = loaded_pinned
                if use_disp == loaded_pinned:
                    active_task_ckpt_display_paths[task_id] = loaded_pinned
            else:
                # Propagate verified checkpoint to every task sharing default_factory.
                for tid_other in active_tids:
                    if tid_other == task_id or tid_other in per_task_factories:
                        continue
                    verified_tasks.add(tid_other)
                    other_ov = {
                        **effective_overrides,
                        **active_task_overrides.get(tid_other, {}),
                    }
                    _, other_disp, other_spec = _task_source_paths(tid_other)
                    other_planned = task_identities.get(tid_other)
                    other_use_disp = (
                        other_disp
                        if (
                            other_planned is not None
                            and other_planned.checkpoint_path == str(loaded_pinned)
                        )
                        else loaded_pinned
                    )
                    task_identities[tid_other] = compute_eval_identity(
                        checkpoint_path=loaded_pinned,
                        display_path=other_use_disp,
                        policy_spec=other_spec,
                        overrides=other_ov or None,
                        execution_summary=execution_summary,
                    )
            return True

        # Load the first REMAINING task's policy BEFORE connecting to Host so bad paths fail safely.
        first_task = remaining_schedule[0][0].task_id
        if policy_holder[0] is None:
            first_factory = per_task_factories.get(first_task) or default_factory
            policy_holder[0] = _load_and_validate_policy(first_factory, fps=fps)
            active_policy_task = first_task
            active_policy_factory = first_factory
        if _verify_loaded_policy_identity(first_task, policy_holder[0]) and chosen_resume:
            # Re-filter remaining schedule against the verified loaded eval_id before connecting.
            remaining_schedule = _compute_remaining(
                existing_records, pending_entries, chosen_resume
            )
            if not remaining_schedule:
                summary = aggregate_results(records, cards=cards)
                md = render_summary_markdown(summary)
                (out_root / "summary.md").write_text(md, encoding="utf-8")
                xlsx_path = write_summary_xlsx(records, out_root / "summary.xlsx", cards=cards)
                return {
                    "output_dir": str(out_root),
                    "dataset_root": None,
                    "results_jsonl": str(results_path),
                    "pending_annotations_jsonl": str(pending_path) if pending_entries else None,
                    "run_config_json": None,
                    "summary_csv": str(out_root / "summary.csv"),
                    "summary_md": str(out_root / "summary.md"),
                    "summary_xlsx": str(xlsx_path),
                    "trial_count": len(records),
                    "pending_count": len(pending_entries),
                    "summary": summary,
                }

        evaluation_context = capture_policy(policy_holder[0])
        manifest_entries: list[dict] = []

        client = cleanup.enter_context(
            HostClient(
                host,
                expected_model=robot_model,
                timeout_s=0.2,
                request_window=3,
                prefetch_before_decode=True,
            )
        )
        initial = client.connect_control()
        EvaluationGuard(client, robot_model).check(initial)
        _bind_calibration(policy_holder[0], initial)
        check_calibration(policy_holder[0].robot_metadata, initial)

        # Persist config snapshot and reusable manifest only after startup & Host checks pass.
        all_policy_specs: dict[str, str] = {}
        for tid in active_tids:
            _, _, ps = _task_source_paths(tid)
            if ps:
                all_policy_specs[tid] = ps

        def _write_run_config_snapshot(*, target: Path | None = None) -> Path:
            return _save_run_config(
                out_root,
                stamp=stamp,
                model_name=model_name,
                task_identities=task_identities,
                defaults=effective_overrides or manifest_defaults,
                execution_summary=execution_summary,
                tasks=active_tids,
                tiers=list(dict.fromkeys(c.tier for c in selected_cards)),
                repeats=repeats,
                order=order,
                auto_reset=auto_reset,
                card_ids=[c.card_id for c in selected_cards],
                policy_source_label=policy_source_label,
                policy_specs=all_policy_specs or None,
                init_pose_override=init_pose_override,
                manifest_initial_poses=manifest_initial_poses or None,
                target_path=target,
            )

        run_config_path = _write_run_config_snapshot()
        if generated_manifest_entries:
            saved_manifest = _save_generated_manifest(
                out_root,
                model_name=model_name,
                defaults=effective_overrides or manifest_defaults,
                task_entries=generated_manifest_entries,
            )
            print(
                f"[BENCH] 已自动保存多权重清单: {saved_manifest} "
                "（下次可直接用 --benchmark-manifest 复用）",
                flush=True,
            )
        # When auto_reset=True, defer _capture_current_targets until AFTER the task's reset so
        # --fixed-current locks onto the reset dataset pose instead of a stale startup pose!
        if not auto_reset:
            _capture_current_targets(policy_holder[0], initial, client.client_id)
        startup_reset_config = (
            _capture_initial_reset_config(initial, robot_model) if auto_reset else None
        )
        live_metadata = initial.payload["_robot_metadata"]
        fixed_config = getattr(policy_holder[0], "fixed_dimensions", None)
        if not isinstance(fixed_config, Mapping):
            fixed_config = None
        if not auto_reset:
            _log_fixed_targets(policy_holder[0], fixed_config)
        fixed_current_captured = not auto_reset

        # Only embed fixed_dimensions in dataset metadata when one shared policy covers all tasks.
        ds_fixed = (
            fixed_config if (fixed_config and not per_task_factories and not auto_reset) else None
        )
        dataset = LocalDataset(
            ds_path,
            fps=fps,
            task=remaining_schedule[0][0].prompt,
            robot_metadata=live_metadata,
            **({"fixed_dimensions": ds_fixed} if ds_fixed else {}),
        )
        cleanup.enter_context(preserve_dataset(dataset))
        if not per_task_factories:
            write_evaluation(
                ds_path,
                policy_holder[0],
                evaluation_context,
                fps=fps,
                task=f"{BENCHMARK2PRO_VERSION}:{model_name}",
                num_episodes=len(remaining_schedule),
            )
        else:
            eval_meta_path = ds_path / "meta" / "evaluation.json"
            eval_meta_path.parent.mkdir(parents=True, exist_ok=True)
            eval_meta_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "format": "alohamini-evaluation",
                        "version": 1,
                        "status": "multi_policy_manifest",
                        "checkpoint": None,
                        "model_name": model_name,
                        "fps": fps,
                        "task": f"{BENCHMARK2PRO_VERSION}:{model_name}",
                        "num_episodes": len(remaining_schedule),
                        "manifest_tasks": sorted(per_task_factories),
                        "note": (
                            "Per-episode policy provenance is recorded in meta/benchmark2pro.json"
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        stop_requested = False
        prev_task_id: str | None = None
        policy = None
        for card, round_idx in remaining_schedule:
            if stop_requested:
                break

            # Pause cleanly when switching between different physical workcells/tasks interactively.
            if not non_interactive and prev_task_id is not None and card.task_id != prev_task_id:
                switch = (
                    input_fn(
                        f"\n--- 即将从 {prev_task_id} 切换到下一任务 {card.task_id}"
                        f" ({TASKS[card.task_id].name_zh}) ---\n"
                        "换好工位后按 Enter 继续，输入 q 保存当前结果并结束: "
                    )
                    .strip()
                    .lower()
                )
                if switch == "q":
                    break
            prev_task_id = card.task_id

            # Hot-swap per-task checkpoint when running with --benchmark-manifest.
            if per_task_factories:
                next_factory = per_task_factories.get(card.task_id) or default_factory
                if next_factory is not active_policy_factory:
                    print(
                        f"[MODEL] 正在释放 {active_policy_task} 模型显存并加载 "
                        f"{card.task_id} 策略...",
                        flush=True,
                    )
                    policy = None
                    _release_policy_holder(policy_holder)
                    policy_holder[0] = _load_and_validate_policy(next_factory, fps=fps)
                    active_policy_factory = next_factory
                    active_policy_task = card.task_id
                    if _verify_loaded_policy_identity(card.task_id, policy_holder[0]):
                        _write_run_config_snapshot(target=run_config_path)
                    fresh_snap = _read_fresh_snapshot(client, robot_model)
                    _bind_calibration(policy_holder[0], fresh_snap)
                    check_calibration(policy_holder[0].robot_metadata, fresh_snap)
                    if not auto_reset:
                        _capture_current_targets(policy_holder[0], fresh_snap, client.client_id)
                        fixed_current_captured = True
                    else:
                        fixed_current_captured = False
                    fixed_config = getattr(policy_holder[0], "fixed_dimensions", None)
                    if not isinstance(fixed_config, Mapping):
                        fixed_config = None
                    if not auto_reset:
                        _log_fixed_targets(policy_holder[0], fixed_config)
                else:
                    active_policy_task = card.task_id
                    if card.task_id not in verified_tasks:
                        if _verify_loaded_policy_identity(card.task_id, policy_holder[0]):
                            _write_run_config_snapshot(target=run_config_path)

            policy = policy_holder[0]
            card_ident = task_identities.get(card.task_id)
            if chosen_resume:
                completed_keys = {_record_key(r) for r in records} | {
                    _pending_key(entry) for entry in pending_entries
                }
                if (
                    model_name,
                    (card_ident.eval_id if card_ident is not None else "") or "",
                    round_idx,
                    card.card_id,
                ) in completed_keys:
                    continue
            task_reset_config, reset_source_label = (
                _build_task_reset_config(
                    card.task_id,
                    startup_reset_config,
                    robot_model,
                    refs=refs,
                    init_pose_override=init_pose_override,
                    manifest_initial_poses=manifest_initial_poses,
                    policy_fixed_config=fixed_config,
                    live_metadata=live_metadata,
                )
                if auto_reset
                else (None, "")
            )

            while True:
                ref = refs.get(card.task_id)
                l_demo = ref.median_l_demo if ref is not None else None
                l_demo_label = f"{l_demo:.2f}" if l_demo is not None else "待标定(保守回退)"
                print(
                    f"\n=== [{BENCHMARK2PRO_VERSION}] {card.card_id} | Round {round_idx}/{repeats} "
                    f"({card.task_id}/{card.tier}, H_max={card.h_max_s:.0f}s,"
                    f" L_demo={l_demo_label}) ===\n"
                    f"  【现场布置】{card.setup_zh}\n"
                    f"  【下发指令】{card.prompt}",
                    flush=True,
                )
                if not non_interactive:
                    reset_note = (
                        f"（将先平滑复位至 {reset_source_label}，完成后再开启推理；"
                        if auto_reset and task_reset_config
                        else "（"
                    )
                    ready = (
                        input_fn(f"摆好场景并确认安全后按 Enter 开始{reset_note}s 跳过，q 退出）: ")
                        .strip()
                        .lower()
                    )
                    if ready == "q":
                        stop_requested = True
                        break
                    if ready == "s":
                        break

                # ALWAYS reset to the task's 18-DoF initial pose BEFORE inference starts!
                skip_card = False
                if auto_reset and task_reset_config:
                    while True:
                        print(
                            f"[RESET] 正在平滑复位至 {reset_source_label}"
                            "（复位完成后再开启推理）...",
                            flush=True,
                        )
                        reset_ok = _reset_robot_to_initial(
                            client, robot_model, task_reset_config, live_metadata
                        )
                        if reset_ok:
                            print("[RESET] 复位完成，即将开启本回合推理。", flush=True)
                            break
                        if non_interactive:
                            raise RuntimeError(
                                f"Auto-reset failed before {card.card_id}; "
                                "refusing to start inference from unverified pose."
                            )
                        choice = (
                            input_fn(
                                "[RESET] 自动复位未完成：输入 r 重试复位，"
                                "手动归位后按 Enter 继续，s 跳过本卡，q 保存退出: "
                            )
                            .strip()
                            .lower()
                        )
                        if choice == "r":
                            continue
                        if choice == "q":
                            stop_requested = True
                            skip_card = True
                            break
                        if choice == "s":
                            skip_card = True
                            break
                        break
                    if skip_card:
                        break
                    # Bind --fixed-current AFTER reset so FixedGuard locks onto the reset pose!
                    if not fixed_current_captured:
                        post_reset_snap = _read_fresh_snapshot(client, robot_model)
                        _capture_current_targets(policy, post_reset_snap, client.client_id)
                        fixed_config = getattr(policy, "fixed_dimensions", None)
                        if not isinstance(fixed_config, Mapping):
                            fixed_config = None
                        _log_fixed_targets(policy, fixed_config)
                        fixed_current_captured = True

                _set_policy_task(policy, card.prompt)
                if hasattr(dataset, "_writer"):
                    dataset._writer.task = card.prompt
                else:
                    dataset.task = card.prompt
                episode_index = dataset.num_episodes
                live_before = (
                    _capture_live_camera_bgr(client, whiteboard_camera)
                    if card.requires_whiteboard_cv
                    else None
                )
                dataset.begin_episode()

                stop_event = threading.Event()
                early_reason: str | None = None
                eval_started: list[float] = []
                eval_ended: list[float] = []
                if not non_interactive:
                    print(
                        "[运行中] 完成后按 Enter/Space（或 Ctrl+C）精确停表；"
                        "遇安全事故按 x 急停...",
                        flush=True,
                    )
                wall_start = time.monotonic()
                count = 0
                with _EpisodeHotkeyWatcher(stop_event, enabled=not non_interactive) as watcher:
                    try:
                        count = run_evaluation(
                            client,
                            policy,
                            robot_model,
                            fps=fps,
                            duration_s=card.h_max_s,
                            dataset=dataset,
                            stop_event=stop_event,
                            on_episode_start=eval_started.append,
                            on_episode_end=eval_ended.append,
                        )
                    except KeyboardInterrupt:
                        if non_interactive or not eval_started:
                            raise
                        early_reason = "done"
                    else:
                        early_reason = watcher.reason
                effective_start = eval_started[-1] if eval_started else wall_start
                effective_end = eval_ended[-1] if eval_ended else time.monotonic()
                wall_elapsed = max(0.0, effective_end - effective_start)
                dataset.save_episode()
                recorded_ep_idx: int | None = (
                    episode_index if dataset.num_episodes > episode_index else None
                )
                stop_tag = (
                    "人工提前完赛停表"
                    if early_reason == "done"
                    else ("安全急停" if early_reason == "safety" else "到达时限自动结束")
                )
                ep_label = f"{recorded_ep_idx:06d}" if recorded_ep_idx is not None else "0帧未落盘"
                print(
                    f"[BENCH] Episode {ep_label} 结束（{stop_tag}）: "
                    f"{count} commands, real_time={wall_elapsed:.2f}s",
                    flush=True,
                )

                # Extract Parquet trajectory, frame count, and automatic gripper retries.
                metrics = None
                if recorded_ep_idx is not None:
                    try:
                        metrics = extract_episode_metrics(
                            ds_path,
                            recorded_ep_idx,
                            task_id=card.task_id,
                            target_count=card.target_count,
                            robot_model=robot_model,
                        )
                    except Exception:
                        metrics = None

                # Drop-frame-proof live timing: use real monotonic wall clock (clamped to H_max).
                t_actual = round(min(card.h_max_s, wall_elapsed), 3)
                frame_count = None if metrics is None else metrics.frame_count
                frame_dur = None if metrics is None else metrics.frame_duration_s
                eff_fps = (
                    round(frame_count / wall_elapsed, 2)
                    if frame_count is not None and wall_elapsed > 0.05
                    else (None if metrics is None else metrics.effective_fps)
                )
                if frame_dur is not None and wall_elapsed > 1.0 and frame_dur < 0.85 * wall_elapsed:
                    print(
                        f"[WARN] 检测到录制掉帧（实测 {wall_elapsed:.2f}s，"
                        f"录制 {frame_count} 帧≈{frame_dur:.2f}s），"
                        f"已按真实耗时 {t_actual:.2f}s 计分。",
                        flush=True,
                    )
                l_actual = metrics.path_length if metrics is not None else None
                auto_retries = None if metrics is None else metrics.auto_retries
                grasp_attempts = None if metrics is None else metrics.grasp_attempts
                if auto_retries is not None:
                    print(
                        f"[AUTO] 夹爪周期检测：有效抓取 {grasp_attempts} 次，"
                        f"自动估算本回合抓滑重抓次数 = {auto_retries}",
                        flush=True,
                    )

                # On T2 whiteboard (NEVER after a safety e-stop!), retract arm for clean board view.
                t2_retract_ok = True
                if (
                    card.requires_whiteboard_cv
                    and auto_reset
                    and task_reset_config
                    and early_reason != "safety"
                ):
                    t2_retract_ok = _reset_robot_to_initial(
                        client, robot_model, task_reset_config, live_metadata
                    )

                # Objective CV whiteboard clearance for T2 (skipped after safety e-stop).
                auto_clearance: float | None = None
                if card.requires_whiteboard_cv and early_reason != "safety":
                    try:
                        from .vision import (
                            compute_dataset_whiteboard_clearance,
                            compute_whiteboard_clearance,
                            load_episode_boundary_frames,
                        )

                        debug_img = (
                            out_root / "whiteboard_debug" / f"r{round_idx}_{card.card_id}.png"
                        )
                        wb = None
                        if t2_retract_ok:
                            after_cam_pref = (
                                whiteboard_camera
                                if whiteboard_camera is not None
                                else (None if live_before is None else live_before[1])
                            )
                            live_after = _capture_live_camera_bgr(client, after_cam_pref)
                            if live_after is not None:
                                if live_before is not None and live_before[1] == live_after[1]:
                                    wb = compute_whiteboard_clearance(
                                        live_before[0],
                                        live_after[0],
                                        roi=roi_tuple,
                                        camera=live_after[1],
                                        debug_output=debug_img,
                                    )
                                elif recorded_ep_idx is not None:
                                    ep_dir = ds_path / "episodes" / f"episode_{recorded_ep_idx:06d}"
                                    if ep_dir.is_dir():
                                        first_bgr, _, cam_used = load_episode_boundary_frames(
                                            ep_dir, camera=live_after[1]
                                        )
                                        wb = compute_whiteboard_clearance(
                                            first_bgr,
                                            live_after[0],
                                            roi=roi_tuple,
                                            camera=cam_used,
                                            debug_output=debug_img,
                                        )
                        if wb is None and recorded_ep_idx is not None:
                            wb = compute_dataset_whiteboard_clearance(
                                ds_path,
                                recorded_ep_idx,
                                camera=whiteboard_camera,
                                roi=roi_tuple,
                                debug_output=debug_img,
                            )
                        if wb is not None:
                            auto_clearance = wb.clearance_ratio
                            print(
                                f"[T2 CV] 视觉判定字迹清除率 r = {wb.clearance_ratio * 100:.1f}% "
                                f"({wb.ink_before_px} -> {wb.ink_after_px} px, "
                                f"S4={'达标' if wb.reached_s4 else '未达标'}, 图={debug_img})",
                                flush=True,
                            )
                    except Exception as exc:
                        print(
                            f"[T2 CV] 自动清除率计算回退（{exc}），可在判定向导中手动填写清除率。",
                            file=sys.stderr,
                        )

                pending_unverified = False
                if non_interactive:
                    redo_requested = False
                    if judge_fn is not None:
                        judged = judge_fn(card, metrics, auto_clearance)
                        parsed = {
                            "stage": str(judged["stage"]),
                            "safety_violation": int(judged.get("safety_violation", 0)),
                            "task_violations": int(judged.get("task_violations", 0)),
                            "completed_items": judged.get("completed_items"),
                            "total_items": int(judged.get("total_items", card.target_count)),
                            "clearance_ratio": judged.get("clearance_ratio", auto_clearance),
                            "retries": int(judged.get("retries", int(auto_retries or 0))),
                            "notes": str(judged.get("notes", "auto-verified")),
                        }
                    elif early_reason == "safety":
                        parsed = {
                            "stage": "S0",
                            "safety_violation": 1,
                            "task_violations": 0,
                            "completed_items": None,
                            "total_items": card.target_count,
                            "clearance_ratio": auto_clearance,
                            "retries": int(auto_retries or 0),
                            "notes": "non-interactive-safety-stop",
                        }
                    elif (
                        card.requires_whiteboard_cv
                        and auto_clearance is not None
                        and auto_clearance >= WHITEBOARD_SUCCESS_THRESHOLD
                        and (l_actual is None or l_actual > 1e-3)
                    ):
                        parsed = {
                            "stage": "S4",
                            "safety_violation": 0,
                            "task_violations": 0,
                            "completed_items": None,
                            "total_items": card.target_count,
                            "clearance_ratio": auto_clearance,
                            "retries": int(auto_retries or 0),
                            "notes": "non-interactive-whiteboard-cv",
                        }
                    else:
                        # Never fabricate S4 / SR=1 or partial S2 (25 pts) without a verifier!
                        pending_unverified = True
                        parsed = {}
                else:
                    parsed_opt, redo_requested = _prompt_episode_judgment(
                        input_fn,
                        card=card,
                        round_idx=round_idx,
                        repeats=repeats,
                        t_actual=t_actual,
                        l_actual=l_actual,
                        auto_clearance=auto_clearance,
                        auto_retries=auto_retries,
                        early_reason=early_reason,
                    )
                    parsed = parsed_opt or {}

                ep_ckpt_label = _policy_checkpoint_label(policy)
                ep_ov = {**effective_overrides, **active_task_overrides.get(card.task_id, {})}
                ep_ckpt_meta = (
                    _read_checkpoint_meta(
                        Path(ep_ckpt_label), is_ema=_is_ema_name(Path(ep_ckpt_label).name)
                    )
                    if ep_ckpt_label and (Path(ep_ckpt_label) / "policy.json").is_file()
                    else None
                )
                ep_infer_summary = (
                    card_ident.inference_summary
                    if card_ident is not None and card_ident.inference_summary is not None
                    else _format_inference_summary(ep_ckpt_meta, ep_ov, execution_summary)
                )
                ep_eval_id = card_ident.eval_id if card_ident is not None else None
                ep_ckpt_path = (
                    card_ident.checkpoint_path
                    if card_ident is not None and card_ident.checkpoint_path is not None
                    else ep_ckpt_label
                )
                ep_weight_variant = card_ident.weight_variant if card_ident is not None else None
                ep_ckpt_step = card_ident.checkpoint_step if card_ident is not None else None

                if pending_unverified:
                    pending_item = {
                        "episode_index": recorded_ep_idx,
                        "card_id": card.card_id,
                        "task_id": card.task_id,
                        "tier": card.tier,
                        "model_name": model_name,
                        "eval_id": ep_eval_id,
                        "checkpoint_path": ep_ckpt_path,
                        "weight_variant": ep_weight_variant,
                        "checkpoint_step": ep_ckpt_step,
                        "inference_summary": ep_infer_summary,
                        "round_index": round_idx,
                        "stage": None,
                        "status": "pending_judgment",
                        "t_actual_s": t_actual,
                        "l_actual": l_actual,
                        "l_demo": l_demo,
                        "clearance_ratio": auto_clearance,
                        "frame_count": frame_count,
                        "frame_duration_s": frame_dur,
                        "effective_fps": eff_fps,
                        "timing_source": "wall_clock",
                        "grasp_attempts": grasp_attempts,
                        "retries": int(auto_retries or 0),
                        "dataset_root": str(ds_path),
                    }
                    pending_entries = _upsert_pending(pending_entries, pending_item)
                    _write_pending_jsonl(pending_entries, pending_path)
                    manifest_entries.append(
                        {
                            "episode_index": recorded_ep_idx,
                            "round_index": round_idx,
                            "card_id": card.card_id,
                            "task_id": card.task_id,
                            "tier": card.tier,
                            "prompt": card.prompt,
                            "status": "pending_judgment",
                            "eval_id": ep_eval_id,
                            "weight_variant": ep_weight_variant,
                            "checkpoint_step": ep_ckpt_step,
                            "policy_checkpoint": ep_ckpt_label,
                            "fixed_dimensions": fixed_config,
                            "inference_summary": ep_infer_summary,
                        }
                    )
                    print(
                        f"[PENDING] {card.card_id} (R{round_idx}): 非交互模式无自动物理验收器，"
                        f"未计入假 SR/Score；已保存轨迹与指标到 {pending_path}，"
                        "请复核后用 add-result 或 score-dataset 补录判定。",
                        flush=True,
                    )
                    if reset_time_s > 0:
                        time.sleep(reset_time_s)
                    break

                if redo_requested:
                    manifest_entries.append(
                        {
                            "episode_index": recorded_ep_idx,
                            "round_index": round_idx,
                            "card_id": card.card_id,
                            "task_id": card.task_id,
                            "tier": card.tier,
                            "prompt": card.prompt,
                            "invalidated_redo": True,
                        }
                    )
                    continue

                outcome = EpisodeOutcome(
                    card_id=card.card_id,
                    task_id=card.task_id,
                    tier=card.tier,
                    model_name=model_name,
                    round_index=round_idx,
                    stage=parsed["stage"],
                    t_actual_s=t_actual,
                    safety_violation=parsed["safety_violation"],
                    task_violations=parsed["task_violations"],
                    l_actual=l_actual,
                    l_demo=l_demo,
                    completed_items=parsed["completed_items"],
                    total_items=parsed["total_items"],
                    clearance_ratio=parsed["clearance_ratio"],
                    retries=parsed["retries"],
                    effective_fps=eff_fps,
                    p95_inference_ms=None if metrics is None else metrics.p95_inference_ms,
                    joint_hold_events=0 if metrics is None else metrics.joint_hold_events,
                    frame_count=frame_count,
                    frame_duration_s=frame_dur,
                    timing_source="wall_clock",
                    grasp_attempts=grasp_attempts,
                    episode_index=recorded_ep_idx,
                    dataset_root=str(ds_path),
                    source="real",
                    notes=parsed["notes"],
                    eval_id=ep_eval_id,
                    checkpoint_path=ep_ckpt_path,
                    weight_variant=ep_weight_variant,
                    checkpoint_step=ep_ckpt_step,
                    inference_summary=ep_infer_summary,
                )
                scored = score_episode(outcome, card=card)
                records = _upsert_record(records, scored)
                scored_key = _record_key(scored)
                if any(_pending_key(entry) == scored_key for entry in pending_entries):
                    pending_entries = [
                        entry for entry in pending_entries if _pending_key(entry) != scored_key
                    ]
                    _write_pending_jsonl(pending_entries, pending_path)
                manifest_entries.append(
                    {
                        "episode_index": recorded_ep_idx,
                        "round_index": round_idx,
                        "card_id": card.card_id,
                        "task_id": card.task_id,
                        "tier": card.tier,
                        "prompt": card.prompt,
                        "stage": scored.stage,
                        "sr": scored.sr,
                        "score": scored.score,
                        "t_actual_s": scored.t_actual_s,
                        "l_actual": scored.l_actual,
                        "retries": scored.retries,
                        "eval_id": ep_eval_id,
                        "weight_variant": ep_weight_variant,
                        "checkpoint_step": ep_ckpt_step,
                        "policy_checkpoint": ep_ckpt_label,
                        "fixed_dimensions": fixed_config,
                        "inference_summary": ep_infer_summary,
                    }
                )
                print(
                    f"[SCORE] {scored.card_id} (R{round_idx}): SR={scored.sr} | "
                    f"Score={scored.score:.1f} | "
                    f"Prog={scored.progress_pct:.1f}% | T={scored.t_actual_s:.1f}s | "
                    f"L={scored.l_actual if scored.l_actual is not None else '-'} | "
                    f"Retry={scored.retries}",
                    flush=True,
                )

                # Flush crash-safe artifacts (JSONL, CSV, MD, and zero-dep Excel) after every trial.
                write_results_jsonl(records, results_path)
                write_summary_csv(records, out_root / "summary.csv")
                summary = aggregate_results(records, cards=cards)
                (out_root / "summary.md").write_text(
                    render_summary_markdown(summary), encoding="utf-8"
                )
                write_summary_xlsx(records, out_root / "summary.xlsx", cards=cards)
                if non_interactive and reset_time_s > 0:
                    time.sleep(reset_time_s)
                break

        manifest_path = ds_path / "meta" / "benchmark2pro.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "version": BENCHMARK2PRO_VERSION,
                    "model_name": model_name,
                    "order": order,
                    "episodes": manifest_entries,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    summary = aggregate_results(records, cards=cards)
    md = render_summary_markdown(summary)
    (out_root / "summary.md").write_text(md, encoding="utf-8")
    xlsx_path = write_summary_xlsx(records, out_root / "summary.xlsx", cards=cards)
    return {
        "output_dir": str(out_root),
        "dataset_root": str(ds_path),
        "results_jsonl": str(results_path),
        "pending_annotations_jsonl": str(pending_path) if pending_entries else None,
        "run_config_json": str(run_config_path),
        "summary_csv": str(out_root / "summary.csv"),
        "summary_md": str(out_root / "summary.md"),
        "summary_xlsx": str(xlsx_path),
        "trial_count": len(records),
        "pending_count": len(pending_entries),
        "summary": summary,
    }


def backfill_result(
    output_dir: str | Path,
    *,
    model_name: str,
    card_id: str,
    stage: str,
    round_index: int = 1,
    t_actual_s: float | None = None,
    l_actual: float | None = None,
    safety_violation: int | None = None,
    task_violations: int | None = None,
    completed_items: int | None = None,
    clearance_ratio: float | None = None,
    retries: int | None = None,
    notes: str | None = None,
    dataset_root: str | Path | None = None,
    episode_index: int | None = None,
    suite_path: str | Path | None = None,
    refs_path: str | Path | None = None,
    robot_model: str = "alohamini2pro",
    source: str | None = None,
    eval_id: str | None = None,
    checkpoint_path: str | None = None,
    weight_variant: str | None = None,
    checkpoint_step: str | None = None,
    inference_summary: str | None = None,
) -> dict:
    """Backfill or update a single scored card in output_dir and refresh CSV/MD/XLSX.

    Performs field-level updates when modifying an existing scored or pending record: any
    unspecified diagnostic, timing, trajectory, or safety/task violation field is preserved
    from the existing entry unless explicitly overridden by the caller.
    """
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cards = load_suite(suite_path) if suite_path is not None else default_cards()
    card = get_card(card_id, cards)
    refs = _merge_demo_refs(refs_path)
    ref = refs.get(card.task_id)
    l_demo = ref.median_l_demo if ref is not None else None

    # Load existing results & pending annotations up front so add-result updates the
    # matching eval_id in place instead of creating a conflicting [legacy] duplicate row.
    results_path = out_root / "results.jsonl"
    existing = load_results_jsonl(results_path) if results_path.is_file() else []
    pending_path = out_root / "pending_annotations.jsonl"
    pending_entries: list[dict] = []
    if pending_path.is_file():
        try:
            for ln in pending_path.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if ln:
                    pending_entries.append(json.loads(ln))
        except Exception:
            pending_entries = []

    matching_meta: dict[str, dict[str, str | None]] = {}
    matching_recs: dict[str, EpisodeScore] = {}
    matching_pending: dict[str, dict] = {}
    for entry in pending_entries:
        if (
            str(entry.get("model_name", "")) == model_name
            and int(entry.get("round_index", 1)) == int(round_index)
            and str(entry.get("card_id", "")) == card.card_id
        ):
            eid_key = str(entry.get("eval_id") or "")
            matching_pending.setdefault(eid_key, entry)
            matching_meta.setdefault(
                eid_key,
                {
                    "eval_id": entry.get("eval_id"),
                    "checkpoint_path": entry.get("checkpoint_path"),
                    "weight_variant": entry.get("weight_variant"),
                    "checkpoint_step": entry.get("checkpoint_step"),
                    "inference_summary": entry.get("inference_summary"),
                },
            )
    for rec in existing:
        if (
            rec.model_name == model_name
            and rec.round_index == int(round_index)
            and rec.card_id == card.card_id
        ):
            eid_key = str(rec.eval_id or "")
            matching_recs[eid_key] = rec
            matching_meta.setdefault(
                eid_key,
                {
                    "eval_id": rec.eval_id,
                    "checkpoint_path": rec.checkpoint_path,
                    "weight_variant": rec.weight_variant,
                    "checkpoint_step": rec.checkpoint_step,
                    "inference_summary": rec.inference_summary,
                },
            )

    if eval_id is None:
        if len(matching_meta) > 1:
            candidates = sorted(k or "<legacy>" for k in matching_meta)
            raise ValueError(
                f"Multiple eval_id variants found for {model_name} {card.card_id} "
                f"(R{round_index}): {', '.join(candidates)}; pass --eval-id to specify "
                "which variant to update."
            )
        if len(matching_meta) == 1:
            inherited = next(iter(matching_meta.values()))
            eval_id = inherited["eval_id"]
            checkpoint_path = checkpoint_path or inherited["checkpoint_path"]
            weight_variant = weight_variant or inherited["weight_variant"]
            checkpoint_step = checkpoint_step or inherited["checkpoint_step"]
            inference_summary = inference_summary or inherited["inference_summary"]
    elif eval_id in matching_meta:
        inherited = matching_meta[eval_id]
        checkpoint_path = checkpoint_path or inherited["checkpoint_path"]
        weight_variant = weight_variant or inherited["weight_variant"]
        checkpoint_step = checkpoint_step or inherited["checkpoint_step"]
        inference_summary = inference_summary or inherited["inference_summary"]

    target_eid_key = str(eval_id or "")
    prev_rec = matching_recs.get(target_eid_key)
    prev_pend = matching_pending.get(target_eid_key)

    metrics = None
    ds_str = (
        str(Path(dataset_root).expanduser().resolve())
        if dataset_root is not None
        else (
            prev_rec.dataset_root
            if prev_rec is not None and prev_rec.dataset_root is not None
            else (prev_pend.get("dataset_root") if prev_pend is not None else None)
        )
    )
    final_ep_idx = (
        episode_index
        if episode_index is not None
        else (
            prev_rec.episode_index
            if prev_rec is not None and prev_rec.episode_index is not None
            else (prev_pend.get("episode_index") if prev_pend is not None else None)
        )
    )
    if dataset_root is not None and episode_index is not None:
        ds_path = Path(dataset_root).expanduser().resolve()
        metrics = extract_episode_metrics(
            ds_path,
            episode_index,
            task_id=card.task_id,
            target_count=card.target_count,
            robot_model=robot_model,
        )
        if clearance_ratio is None and card.requires_whiteboard_cv:
            try:
                from .vision import compute_dataset_whiteboard_clearance

                wb = compute_dataset_whiteboard_clearance(ds_path, episode_index)
                clearance_ratio = wb.clearance_ratio
            except Exception:
                clearance_ratio = None

    def _pick(explicit, metric_val, rec_attr: str, pend_key: str, default):
        if explicit is not None:
            return explicit
        if metric_val is not None:
            return metric_val
        if prev_rec is not None:
            rv = getattr(prev_rec, rec_attr, None)
            if rv is not None:
                return rv
        if prev_pend is not None and prev_pend.get(pend_key) is not None:
            return prev_pend[pend_key]
        return default

    final_t = _pick(
        t_actual_s,
        None if metrics is None else metrics.duration_s,
        "t_actual_s",
        "t_actual_s",
        card.h_max_s,
    )
    final_l = _pick(
        l_actual,
        None if metrics is None else metrics.path_length,
        "l_actual",
        "l_actual",
        None,
    )
    # Recomputed distances and their reference must use the same normalization.
    # A judgment-only edit still preserves the original pair.
    remeasured = metrics is not None and l_actual is None
    final_l_demo = (
        l_demo
        if remeasured or refs_path is not None
        else _pick(None, None, "l_demo", "l_demo", l_demo)
    )
    final_retries = _pick(
        retries,
        None if metrics is None else metrics.auto_retries,
        "retries",
        "retries",
        0,
    )
    final_safety = _pick(safety_violation, None, "safety_violation", "safety_violation", 0)
    final_task_v = _pick(task_violations, None, "task_violations", "task_violations", 0)
    new_stage_norm = stage.upper().strip()
    if (
        completed_items is None
        and prev_rec is not None
        and card.target_count > 1
        and new_stage_norm != prev_rec.stage
        and (new_stage_norm in ("S0", "S1", "S4") or prev_rec.stage == "S4")
    ):
        final_completed = None
    else:
        final_completed = _pick(completed_items, None, "completed_items", "completed_items", None)
    final_clearance = _pick(clearance_ratio, None, "clearance_ratio", "clearance_ratio", None)
    if metrics is not None:
        # Caller supplied a fresh (dataset_root, episode_index): never mix telemetry from old ep.
        final_eff_fps = metrics.effective_fps
        final_p95 = metrics.p95_inference_ms
        final_holds = metrics.joint_hold_events
        final_frames = metrics.frame_count
        final_frame_dur = metrics.frame_duration_s
        final_grasp = metrics.grasp_attempts
    else:
        final_eff_fps = _pick(None, None, "effective_fps", "effective_fps", None)
        final_p95 = _pick(None, None, "p95_inference_ms", "p95_inference_ms", None)
        final_holds = _pick(None, None, "joint_hold_events", "joint_hold_events", 0)
        final_frames = _pick(None, None, "frame_count", "frame_count", None)
        final_frame_dur = _pick(None, None, "frame_duration_s", "frame_duration_s", None)
        final_grasp = _pick(None, None, "grasp_attempts", "grasp_attempts", None)
    if t_actual_s is not None:
        final_timing_src = "manual"
    elif metrics is not None:
        final_timing_src = metrics.timing_source
    elif prev_rec is not None and prev_rec.timing_source:
        final_timing_src = prev_rec.timing_source
    elif prev_pend is not None and prev_pend.get("timing_source"):
        final_timing_src = str(prev_pend["timing_source"])
    else:
        final_timing_src = "manual"
    final_source = _pick(source, None, "source", "source", "real")
    final_notes = _pick(notes, None, "notes", "notes", "")

    outcome = EpisodeOutcome(
        card_id=card.card_id,
        task_id=card.task_id,
        tier=card.tier,
        model_name=model_name,
        round_index=int(round_index),
        stage=stage,
        t_actual_s=float(final_t),
        safety_violation=int(final_safety),
        task_violations=int(final_task_v),
        l_actual=None if final_l is None else float(final_l),
        l_demo=None if final_l_demo is None else float(final_l_demo),
        completed_items=final_completed,
        total_items=card.target_count,
        clearance_ratio=None if final_clearance is None else float(final_clearance),
        retries=int(final_retries),
        effective_fps=final_eff_fps,
        p95_inference_ms=final_p95,
        joint_hold_events=int(final_holds),
        frame_count=final_frames,
        frame_duration_s=final_frame_dur,
        timing_source=final_timing_src,
        grasp_attempts=final_grasp,
        episode_index=final_ep_idx,
        dataset_root=ds_str,
        source=str(final_source),
        notes=str(final_notes),
        eval_id=eval_id,
        checkpoint_path=checkpoint_path,
        weight_variant=weight_variant,
        checkpoint_step=checkpoint_step,
        inference_summary=inference_summary,
    )
    scored = score_episode(outcome, card=card)

    records = _upsert_record(existing, scored)
    write_results_jsonl(records, results_path)
    scored_key = _record_key(scored)
    if pending_entries and any(_pending_key(entry) == scored_key for entry in pending_entries):
        remaining_pending = [
            entry for entry in pending_entries if _pending_key(entry) != scored_key
        ]
        _write_pending_jsonl(remaining_pending, pending_path)
    csv_path = write_summary_csv(records, out_root / "summary.csv")
    summary = aggregate_results(records, cards=cards)
    md_path = out_root / "summary.md"
    md_path.write_text(render_summary_markdown(summary), encoding="utf-8")
    xlsx_path = write_summary_xlsx(records, out_root / "summary.xlsx", cards=cards)
    return {
        "scored": scored,
        "results_jsonl": str(results_path),
        "summary_csv": str(csv_path),
        "summary_md": str(md_path),
        "summary_xlsx": str(xlsx_path),
        "trial_count": len(records),
    }


def score_saved_dataset(
    dataset_root: str | Path,
    annotations_path: str | Path,
    *,
    output_dir: str | Path,
    model_name: str | None = None,
    suite_path: str | Path | None = None,
    refs_path: str | Path | None = None,
    robot_model: str = "alohamini2pro",
    source: str = "real",
    auto_whiteboard_cv: bool = True,
    whiteboard_camera: str | None = None,
    whiteboard_roi: str | None = None,
) -> dict:
    """Offline scorer for any saved real or EmbodiChain simulation evaluation dataset.

    Automatically loads built-in official T_demo/L_demo references (demo_refs_v1.json)
    unless overridden via `refs_path` or per-episode `l_demo`.
    """
    root = Path(dataset_root).expanduser().resolve()
    ann_file = Path(annotations_path).expanduser().resolve()
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    cards = load_suite(suite_path) if suite_path is not None else default_cards()
    refs = _merge_demo_refs(refs_path)
    roi_tuple = _parse_roi(whiteboard_roi)

    scored_records: list[EpisodeScore] = []
    for raw_line in ann_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        raw_ep_idx = item.get("episode_index")
        ep_idx = None if raw_ep_idx is None else int(raw_ep_idx)
        card = get_card(str(item["card_id"]), cards)
        raw_item_ds = item.get("dataset_root")
        if isinstance(raw_item_ds, str) and raw_item_ds.strip():
            item_root = Path(raw_item_ds).expanduser().resolve()
            if ep_idx is not None and not item_root.is_dir():
                raise FileNotFoundError(
                    f"Annotation for {card.card_id} (episode {ep_idx}) references missing "
                    f"dataset_root: {item_root}"
                )
        else:
            item_root = root
        metrics = (
            extract_episode_metrics(
                item_root,
                ep_idx,
                task_id=card.task_id,
                target_count=card.target_count,
                robot_model=robot_model,
            )
            if ep_idx is not None
            else None
        )
        raw_t = item.get("t_actual_s")
        t_actual = (
            float(raw_t)
            if raw_t is not None
            else (metrics.duration_s if metrics is not None else card.h_max_s)
        )
        raw_l = item.get("l_actual")
        l_actual = (
            float(raw_l)
            if raw_l is not None
            else (None if metrics is None else metrics.path_length)
        )
        ref = refs.get(card.task_id)
        raw_l_demo = item.get("l_demo")
        l_demo = (
            float(raw_l_demo)
            if raw_l_demo is not None
            else (None if ref is None else ref.median_l_demo)
        )
        auto_retries = None if metrics is None else metrics.auto_retries
        raw_retries = item.get("retries")
        retries_val = int(
            raw_retries
            if raw_retries is not None
            else (auto_retries if auto_retries is not None else 0)
        )

        clearance = item.get("clearance_ratio")
        if (
            clearance is None
            and ep_idx is not None
            and auto_whiteboard_cv
            and card.requires_whiteboard_cv
        ):
            try:
                from .vision import compute_dataset_whiteboard_clearance

                wb = compute_dataset_whiteboard_clearance(
                    item_root, ep_idx, camera=whiteboard_camera, roi=roi_tuple
                )
                clearance = wb.clearance_ratio
            except Exception:
                clearance = None

        raw_stage = item.get("stage")
        if raw_stage is None or not str(raw_stage).strip():
            raise ValueError(
                f"Episode {ep_idx} ({card.card_id}) has unset stage; "
                "fill in S0-S4 before running score-dataset."
            )
        fallback_timing = "manual" if metrics is None else metrics.timing_source
        timing_src = str(
            item.get("timing_source") or ("annotation" if raw_t is not None else fallback_timing)
        )
        raw_round = item.get("round_index")
        raw_safety = item.get("safety_violation")
        raw_task_v = item.get("task_violations")
        raw_total = item.get("total_items")
        raw_source = item.get("source")
        raw_notes = item.get("notes")

        outcome = EpisodeOutcome(
            card_id=card.card_id,
            task_id=card.task_id,
            tier=card.tier,
            model_name=str(item.get("model_name") or model_name or item_root.name),
            round_index=1 if raw_round is None else int(raw_round),
            stage=str(raw_stage),
            t_actual_s=t_actual,
            safety_violation=0 if raw_safety is None else int(raw_safety),
            task_violations=0 if raw_task_v is None else int(raw_task_v),
            l_actual=None if l_actual is None else float(l_actual),
            l_demo=None if l_demo is None else float(l_demo),
            completed_items=item.get("completed_items"),
            total_items=card.target_count if raw_total is None else int(raw_total),
            clearance_ratio=None if clearance is None else float(clearance),
            retries=retries_val,
            effective_fps=(
                metrics.effective_fps if metrics is not None else item.get("effective_fps")
            ),
            p95_inference_ms=(
                metrics.p95_inference_ms if metrics is not None else item.get("p95_inference_ms")
            ),
            joint_hold_events=(
                metrics.joint_hold_events
                if metrics is not None
                else int(item.get("joint_hold_events") or 0)
            ),
            frame_count=metrics.frame_count if metrics is not None else item.get("frame_count"),
            frame_duration_s=(
                metrics.frame_duration_s if metrics is not None else item.get("frame_duration_s")
            ),
            timing_source=timing_src,
            grasp_attempts=(
                metrics.grasp_attempts if metrics is not None else item.get("grasp_attempts")
            ),
            episode_index=ep_idx,
            dataset_root=str(item_root),
            source=source if raw_source is None else str(raw_source),
            notes="" if raw_notes is None else str(raw_notes),
            eval_id=item.get("eval_id"),
            checkpoint_path=item.get("checkpoint_path"),
            weight_variant=item.get("weight_variant"),
            checkpoint_step=item.get("checkpoint_step"),
            inference_summary=item.get("inference_summary"),
        )
        scored_records.append(score_episode(outcome, card=card))

    results_path = out_root / "results.jsonl"
    existing_records: list[EpisodeScore] = (
        load_results_jsonl(results_path) if results_path.is_file() else []
    )
    records = list(existing_records)
    for rec in scored_records:
        records = _upsert_record(records, rec)
    write_results_jsonl(records, results_path)
    csv_path = write_summary_csv(records, out_root / "summary.csv")
    summary = aggregate_results(records, cards=cards)
    md_path = out_root / "summary.md"
    md_path.write_text(render_summary_markdown(summary), encoding="utf-8")
    xlsx_path = write_summary_xlsx(records, out_root / "summary.xlsx", cards=cards)
    return {
        "output_dir": str(out_root),
        "results_jsonl": str(results_path),
        "summary_csv": str(csv_path),
        "summary_md": str(md_path),
        "summary_xlsx": str(xlsx_path),
        "trial_count": len(records),
        "summary": summary,
    }

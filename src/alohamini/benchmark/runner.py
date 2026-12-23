"""Live `--benchmark2pro` runner and offline saved-dataset benchmark scorer."""

from __future__ import annotations

import importlib
import json
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path

from .dataset_metrics import (
    DemoReference,
    extract_episode_metrics,
    load_builtin_demo_refs,
    load_demo_refs,
)
from .excel_export import write_summary_xlsx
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
from .suite import (
    BENCHMARK2PRO_VERSION,
    TASKS,
    BenchmarkCard,
    default_cards,
    filter_cards,
    get_card,
    load_suite,
)
from .vision import (
    _pick_camera_name,
    compute_dataset_whiteboard_clearance,
    compute_whiteboard_clearance,
    load_episode_boundary_frames,
)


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


def _infer_task_hint(policy, model_name: str) -> str | None:
    """Best-effort hint for interactive task picker from checkpoint name or policy.task."""
    hints = [model_name.lower()]
    inst_dict = getattr(policy, "__dict__", None)
    if isinstance(inst_dict, dict) and isinstance(inst_dict.get("task"), str):
        hints.append(inst_dict["task"].lower())
    joined = " ".join(hints)
    keyword_map = (
        ("T1", ("pickup", "bowl", "plate")),
        ("T2", ("whiteboard", "wipe", "erase")),
        ("T3", ("tangram", "module_to_shape", "pentagon")),
        ("T4", ("floor_toy", "floor", "retrieve", "mobile")),
        ("T5", ("color_sort", "block", "basket")),
        ("T6", ("lift_axis", "mug", "rack", "cup")),
    )
    matches = [tid for tid, words in keyword_map if any(w in joined for w in words)]
    return matches[0] if len(matches) == 1 else None


def _prompt_task_scope(
    input_fn: Callable[[str], str], *, suggested_task: str | None = None
) -> tuple[list[str] | None, bool]:
    """Interactive task picker when operator did not specify --benchmark-tasks."""
    print(
        "\n未指定 --benchmark-tasks，请选择本次要测的任务范围：\n"
        "  1) T1 pickup (6+2卡)    2) T2 白板擦除 (6卡)    3) T3 七巧板 (6卡)\n"
        "  4) T4 移动抓取 (6卡)    5) T5 双臂积木 (6+2卡)  6) T6 杯架挂杯 (6卡)\n"
        "  d) 桌面 3 任务 (T1/T3/T5, 18+4卡)    a) 全部 6 任务连续执行 (36+4卡)\n"
        "  也可直接输入多个任务编号（如 T1 T3）",
        flush=True,
    )
    default_label = suggested_task if suggested_task else "a"
    while True:
        raw = input_fn(f"请选择 [默认 {default_label}]: ").strip()
        choice = raw or default_label
        low = choice.lower()
        if low in ("a", "all"):
            return None, False
        if low in ("d", "desktop"):
            return None, True
        num_map = {"1": "T1", "2": "T2", "3": "T3", "4": "T4", "5": "T5", "6": "T6"}
        tokens = [t.strip() for t in choice.replace(",", " ").split() if t.strip()]
        resolved: list[str] = []
        valid = True
        for tok in tokens:
            if tok in num_map:
                resolved.append(num_map[tok])
            elif tok.upper() in TASKS:
                resolved.append(tok.upper())
            else:
                valid = False
                break
        if valid and resolved:
            return list(dict.fromkeys(resolved)), False
        print(f"输入无效 {choice!r}，请输入 1-6、d、a 或 T1..T6。", flush=True)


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


def _build_schedule(
    selected_cards: Sequence[BenchmarkCard], *, repeats: int, order: str
) -> list[tuple[BenchmarkCard, int]]:
    if order not in ("card", "round"):
        raise ValueError(f"--benchmark-order must be 'card' or 'round', got {order!r}")
    if order == "card":
        return [(card, round_idx) for card in selected_cards for round_idx in range(1, repeats + 1)]
    return [(card, round_idx) for round_idx in range(1, repeats + 1) for card in selected_cards]


def _upsert_record(records: list[EpisodeScore], new_rec: EpisodeScore) -> list[EpisodeScore]:
    """Upsert matching (model_name, round_index, card_id) without clobbering other tasks."""
    key = (new_rec.model_name, new_rec.round_index, new_rec.card_id)
    updated: list[EpisodeScore] = []
    replaced = False
    for rec in records:
        if (rec.model_name, rec.round_index, rec.card_id) == key:
            updated.append(new_rec)
            replaced = True
        else:
            updated.append(rec)
    if not replaced:
        updated.append(new_rec)
    return updated


def _pending_key(entry: Mapping) -> tuple[str, int, str]:
    return (
        str(entry.get("model_name", "")),
        int(entry.get("round_index", 1)),
        str(entry.get("card_id", "")),
    )


def _upsert_pending(pending: list[dict], new_item: dict) -> list[dict]:
    """Upsert pending annotation keyed by (model_name, round_index, card_id) without duplicates."""
    key = _pending_key(new_item)
    updated: list[dict] = []
    replaced = False
    for entry in pending:
        if _pending_key(entry) == key:
            updated.append(new_item)
            replaced = True
        else:
            updated.append(entry)
    if not replaced:
        updated.append(new_item)
    return updated


def _write_pending_jsonl(pending: Sequence[Mapping], path: Path) -> None:
    if not pending:
        if path.exists():
            path.unlink()
        return
    with path.open("w", encoding="utf-8") as p_stream:
        for entry in pending:
            p_stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")


def _capture_live_camera_bgr(client, camera: str | None) -> tuple | None:
    """Capture a live BGR frame (prefers forward/overhead board camera for unobstructed T2 CV)."""
    try:
        import cv2
        import numpy as np

        snap = client.read(include_images=True)
        images = getattr(snap, "images", None)
        if not isinstance(images, Mapping) or not images:
            return None
        chosen = _pick_camera_name(list(images), camera)
        raw = images[chosen]
        arr = np.asarray(raw)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            # Host snapshots use RGB; OpenCV expects BGR.
            bgr = cv2.cvtColor(arr[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
            return bgr, chosen
    except Exception:
        return None
    return None


def _capture_initial_reset_config(snapshot, robot_model: str) -> dict | None:
    """Capture arm joints + lift height as a validated v1 fixed-dimension reset config."""
    from alohamini.fixed import capture, dimensions

    payload = snapshot.payload
    dims = dimensions(["arm_left", "arm_right", "lift_axis"], robot_model)
    selected = [name for name in dims if name in payload]
    if not selected:
        return None
    config = capture(snapshot, selected)
    config["source"] = "benchmark2pro_initial_pose"
    return config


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
    policy_factory,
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
    repeats: int = 1,
    order: str = "card",
    auto_reset: bool = True,
    refs_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    whiteboard_camera: str | None = None,
    whiteboard_roi: str | None = None,
    non_interactive: bool = False,
    input_fn: Callable[[str], str] = input,
    judge_fn: Callable[[BenchmarkCard, object, float | None], dict] | None = None,
    resume: bool = False,
) -> dict:
    """Execute the frozen benchmark2pro card sequence on a live robot (or mocked HostClient).

    Key field-tested ergonomics:
    - Built-in official T_demo/L_demo references (demo_refs_v1.json) are auto-loaded;
      end users never need to run `calibrate-demo` or pass `--benchmark-refs`.
    - Interactive runs without `--benchmark-tasks` prompt a quick task picker instead of
      blindly marching across all 6 physical workcells.
    - Live episodes support early completion stop (`Enter`/`Space` or `Ctrl+C`) and
      immediate safety stop (`x`) so T_actual, E_time, E_path, and EPH reflect real speed.
    - Multi-repeat (`K >= 2`) defaults to card-first order (`--benchmark-order card`) to
      minimize physical prop swapping while preserving round_index 1..K for Mean ± SD.
    - Reusing `--benchmark-output` across separate single-task runs safely merges results
      instead of overwriting prior tasks, and `redo` lets operators re-run a mis-set card.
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

    if repeats < 1:
        raise ValueError("--benchmark-repeats must be >= 1")
    if order not in ("card", "round"):
        raise ValueError(f"--benchmark-order must be 'card' or 'round', got {order!r}")

    cards = load_suite(suite_path) if suite_path is not None else default_cards()
    refs = _merge_demo_refs(refs_path)
    roi_tuple = _parse_roi(whiteboard_roi)

    factory = _resolve_policy_factory(policy_factory)
    policy = factory()
    if getattr(policy, "tcp_reference_actions", False) is True:
        from alohamini.learning.trajectory_execution import prepare_execution

        policy = prepare_execution(policy, control_fps=fps)
    if not all(callable(getattr(policy, m, None)) for m in ("reset", "select_action")):
        raise ValueError("Policy must provide reset() and select_action(snapshot)")
    if not isinstance(getattr(policy, "robot_metadata", None), Mapping):
        raise ValueError("Policy must declare its trained robot_metadata")

    chosen_tasks = list(tasks) if tasks is not None else None
    chosen_desktop = desktop_only
    if (
        not non_interactive
        and chosen_tasks is None
        and card_ids is None
        and not chosen_desktop
        and suite_path is None
    ):
        hint = _infer_task_hint(policy, model_name)
        chosen_tasks, chosen_desktop = _prompt_task_scope(input_fn, suggested_task=hint)

    selected_cards = filter_cards(
        cards,
        tasks=chosen_tasks,
        tiers=tiers,
        card_ids=card_ids,
        include_semantic=include_semantic,
        desktop_only=chosen_desktop,
    )
    if not selected_cards:
        raise ValueError("No benchmark2pro cards matched the requested filters")

    schedule = _build_schedule(selected_cards, repeats=repeats, order=order)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_root = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (WorkspacePaths().logs / "benchmark2pro" / f"{model_name}_{stamp}")
    )
    out_root.mkdir(parents=True, exist_ok=True)
    results_path = out_root / "results.jsonl"
    # Preserve existing results and pending items so per-task & resumed runs share one output dir.
    existing_records: list[EpisodeScore] = (
        load_results_jsonl(results_path) if results_path.is_file() else []
    )
    pending_entries: list[dict] = []
    pending_path = out_root / "pending_annotations.jsonl"
    if pending_path.is_file():
        for raw_ln in pending_path.read_text(encoding="utf-8").splitlines():
            raw_ln = raw_ln.strip()
            if raw_ln:
                pending_entries = _upsert_pending(pending_entries, json.loads(raw_ln))

    completed_keys: set[tuple[str, int, str]] = set()
    if resume:
        completed_keys |= {(r.model_name, r.round_index, r.card_id) for r in existing_records}
        completed_keys |= {_pending_key(entry) for entry in pending_entries}

    ds_name = dataset_name or f"benchmark2pro_{stamp}"
    ds_path = WorkspacePaths().dataset(ds_name)
    if ds_path.exists():
        raise FileExistsError(f"Benchmark evaluation dataset already exists: {ds_path}")

    evaluation_context = capture_policy(policy)
    records: list[EpisodeScore] = list(existing_records)
    manifest_entries: list[dict] = []

    with ExitStack() as cleanup:
        if getattr(policy, "asynchronous", False) is True:
            cleanup.callback(policy.close)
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
        _bind_calibration(policy, initial)
        check_calibration(policy.robot_metadata, initial)
        _capture_current_targets(policy, initial, client.client_id)
        initial_reset_config = (
            _capture_initial_reset_config(initial, robot_model) if auto_reset else None
        )
        live_metadata = initial.payload["_robot_metadata"]
        fixed_config = getattr(policy, "fixed_dimensions", None)
        if not isinstance(fixed_config, Mapping):
            fixed_config = None
        _log_fixed_targets(policy, fixed_config)

        dataset = LocalDataset(
            ds_path,
            fps=fps,
            task=selected_cards[0].prompt,
            robot_metadata=live_metadata,
            **({"fixed_dimensions": fixed_config} if fixed_config else {}),
        )
        cleanup.enter_context(preserve_dataset(dataset))
        write_evaluation(
            ds_path,
            policy,
            evaluation_context,
            fps=fps,
            task=f"{BENCHMARK2PRO_VERSION}:{model_name}",
            num_episodes=len(schedule),
        )

        stop_requested = False
        prev_task_id: str | None = None
        episodes_executed = 0
        for card, round_idx in schedule:
            if stop_requested:
                break
            if (model_name, round_idx, card.card_id) in completed_keys:
                continue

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

            while True:
                if auto_reset and episodes_executed > 0:
                    print("[RESET] 正在将双臂与升降平滑复位至初始待机位...", flush=True)
                    _reset_robot_to_initial(
                        client, robot_model, initial_reset_config, live_metadata
                    )
                ref = refs.get(card.task_id)
                l_demo = ref.median_l_demo if ref is not None else None
                l_demo_label = f"{l_demo:.2f}" if l_demo is not None else "待标定(保守回退)"
                print(
                    f"\n=== [{BENCHMARK2PRO_VERSION}] {card.card_id} | Round {round_idx}/{repeats} "
                    f"({card.task_id}/{card.tier}, H_max={card.h_max_s:.0f}s,"
                    f" L_demo={l_demo_label}) ===\n"
                    f"布置要求: {card.setup_zh}\n"
                    f"语言指令: {card.prompt}",
                    flush=True,
                )
                if not non_interactive:
                    ready = (
                        input_fn("摆好场景并确认安全后按 Enter 开始（s 跳过本卡，q 保存退出）: ")
                        .strip()
                        .lower()
                    )
                    if ready == "q":
                        stop_requested = True
                        break
                    if ready == "s":
                        break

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
                        )
                    except KeyboardInterrupt:
                        early_reason = "done"
                    else:
                        early_reason = watcher.reason
                wall_elapsed = max(0.0, time.monotonic() - wall_start)
                episodes_executed += 1
                dataset.save_episode()
                stop_tag = (
                    "人工提前完赛停表"
                    if early_reason == "done"
                    else ("安全急停" if early_reason == "safety" else "到达时限自动结束")
                )
                print(
                    f"[BENCH] Episode {episode_index:06d} 结束（{stop_tag}）: "
                    f"{count} commands, real_time={wall_elapsed:.2f}s",
                    flush=True,
                )

                # Extract Parquet trajectory, frame count, and automatic gripper retries.
                metrics = None
                try:
                    metrics = extract_episode_metrics(
                        ds_path,
                        episode_index,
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
                        f"自动估算重试 N_retry = {auto_retries}（判定时可用 r= 覆盖）",
                        flush=True,
                    )

                # On T2 whiteboard with auto_reset, retract arm first so camera sees clean board.
                if card.requires_whiteboard_cv and auto_reset:
                    _reset_robot_to_initial(
                        client, robot_model, initial_reset_config, live_metadata
                    )

                # Objective CV whiteboard clearance for T2 (optional live after-frame).
                auto_clearance: float | None = None
                if card.requires_whiteboard_cv:
                    try:
                        debug_img = (
                            out_root / "whiteboard_debug" / f"r{round_idx}_{card.card_id}.png"
                        )
                        wb = None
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
                            else:
                                ep_dir = ds_path / "episodes" / f"episode_{episode_index:06d}"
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
                        if wb is None:
                            wb = compute_dataset_whiteboard_clearance(
                                ds_path,
                                episode_index,
                                camera=whiteboard_camera,
                                roi=roi_tuple,
                                debug_output=debug_img,
                            )
                        auto_clearance = wb.clearance_ratio
                        print(
                            f"[T2 CV] 视觉判定字迹清除率 r = {wb.clearance_ratio * 100:.1f}% "
                            f"({wb.ink_before_px} -> {wb.ink_after_px} px, "
                            f"S4={'达标' if wb.reached_s4 else '未达标'}, 图={debug_img})",
                            flush=True,
                        )
                    except Exception as exc:
                        print(
                            f"[T2 CV] 自动清除率计算回退（{exc}），可手动输入 c=0.xx。",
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
                            "retries": int(
                                judged.get("retries", int(auto_retries or 0))
                            ),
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
                    redo_requested = False
                    default_hint = "x" if early_reason == "safety" else ""
                    while True:
                        prompt_str = (
                            "回合判定 [S0-S4, 可选 v=1 违约 / k=完成数 / r=重试数 / "
                            "x 安全事故 / redo 重跑本卡]"
                            + (f" (默认 {default_hint})" if default_hint else "")
                            + ": "
                        )
                        raw_tag = input_fn(prompt_str).strip()
                        if not raw_tag and default_hint:
                            raw_tag = default_hint
                        if raw_tag.lower() == "redo":
                            redo_requested = True
                            print("[BENCH] 已标记本次回合无效，立即重跑当前题卡。", flush=True)
                            break
                        try:
                            parsed = parse_operator_tag(
                                raw_tag,
                                default_total_items=card.target_count,
                                auto_clearance=auto_clearance,
                                auto_retries=auto_retries,
                            )
                            break
                        except ValueError as exc:
                            print(f"输入格式有误: {exc}", flush=True)

                if pending_unverified:
                    pending_item = {
                        "episode_index": episode_index,
                        "card_id": card.card_id,
                        "task_id": card.task_id,
                        "tier": card.tier,
                        "model_name": model_name,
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
                            "episode_index": episode_index,
                            "round_index": round_idx,
                            "card_id": card.card_id,
                            "task_id": card.task_id,
                            "tier": card.tier,
                            "prompt": card.prompt,
                            "status": "pending_judgment",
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
                            "episode_index": episode_index,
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
                    episode_index=episode_index,
                    dataset_root=str(ds_path),
                    source="real",
                    notes=parsed["notes"],
                )
                scored = score_episode(outcome, card=card)
                records = _upsert_record(records, scored)
                scored_key = (scored.model_name, scored.round_index, scored.card_id)
                if any(_pending_key(entry) == scored_key for entry in pending_entries):
                    pending_entries = [
                        entry for entry in pending_entries if _pending_key(entry) != scored_key
                    ]
                    _write_pending_jsonl(pending_entries, pending_path)
                manifest_entries.append(
                    {
                        "episode_index": episode_index,
                        "round_index": round_idx,
                        "card_id": card.card_id,
                        "task_id": card.task_id,
                        "tier": card.tier,
                        "prompt": card.prompt,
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
    safety_violation: int = 0,
    task_violations: int = 0,
    completed_items: int | None = None,
    clearance_ratio: float | None = None,
    retries: int | None = None,
    notes: str = "",
    dataset_root: str | Path | None = None,
    episode_index: int | None = None,
    suite_path: str | Path | None = None,
    refs_path: str | Path | None = None,
    robot_model: str = "alohamini2pro",
    source: str = "real",
) -> dict:
    """Backfill or update a single scored card in output_dir and refresh CSV/MD/XLSX."""
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cards = load_suite(suite_path) if suite_path is not None else default_cards()
    card = get_card(card_id, cards)
    refs = _merge_demo_refs(refs_path)
    ref = refs.get(card.task_id)
    l_demo = ref.median_l_demo if ref is not None else None

    metrics = None
    ds_str = None
    if dataset_root is not None and episode_index is not None:
        ds_path = Path(dataset_root).expanduser().resolve()
        ds_str = str(ds_path)
        metrics = extract_episode_metrics(
            ds_path,
            episode_index,
            task_id=card.task_id,
            target_count=card.target_count,
            robot_model=robot_model,
        )
        if clearance_ratio is None and card.requires_whiteboard_cv:
            try:
                wb = compute_dataset_whiteboard_clearance(ds_path, episode_index)
                clearance_ratio = wb.clearance_ratio
            except Exception:
                clearance_ratio = None

    final_t = (
        t_actual_s
        if t_actual_s is not None
        else (metrics.duration_s if metrics is not None else card.h_max_s)
    )
    final_l = (
        l_actual if l_actual is not None else (None if metrics is None else metrics.path_length)
    )
    final_retries = (
        retries
        if retries is not None
        else (int(metrics.auto_retries) if metrics and metrics.auto_retries is not None else 0)
    )
    outcome = EpisodeOutcome(
        card_id=card.card_id,
        task_id=card.task_id,
        tier=card.tier,
        model_name=model_name,
        round_index=int(round_index),
        stage=stage,
        t_actual_s=float(final_t),
        safety_violation=int(safety_violation),
        task_violations=int(task_violations),
        l_actual=None if final_l is None else float(final_l),
        l_demo=l_demo,
        completed_items=completed_items,
        total_items=card.target_count,
        clearance_ratio=clearance_ratio,
        retries=int(final_retries),
        effective_fps=None if metrics is None else metrics.effective_fps,
        p95_inference_ms=None if metrics is None else metrics.p95_inference_ms,
        joint_hold_events=0 if metrics is None else metrics.joint_hold_events,
        frame_count=None if metrics is None else metrics.frame_count,
        frame_duration_s=None if metrics is None else metrics.frame_duration_s,
        timing_source="manual"
        if t_actual_s is not None
        else (metrics.timing_source if metrics is not None else "manual"),
        grasp_attempts=None if metrics is None else metrics.grasp_attempts,
        episode_index=episode_index,
        dataset_root=ds_str,
        source=source,
        notes=notes,
    )
    scored = score_episode(outcome, card=card)

    results_path = out_root / "results.jsonl"
    existing = load_results_jsonl(results_path) if results_path.is_file() else []
    records = _upsert_record(existing, scored)
    write_results_jsonl(records, results_path)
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
        ep_idx = int(item["episode_index"])
        card = get_card(str(item["card_id"]), cards)
        metrics = extract_episode_metrics(
            root,
            ep_idx,
            task_id=card.task_id,
            target_count=card.target_count,
            robot_model=robot_model,
        )
        raw_t = item.get("t_actual_s")
        t_actual = float(raw_t) if raw_t is not None else metrics.duration_s
        raw_l = item.get("l_actual")
        l_actual = float(raw_l) if raw_l is not None else metrics.path_length
        ref = refs.get(card.task_id)
        raw_l_demo = item.get("l_demo")
        l_demo = (
            float(raw_l_demo)
            if raw_l_demo is not None
            else (None if ref is None else ref.median_l_demo)
        )
        auto_retries = metrics.auto_retries
        raw_retries = item.get("retries")
        retries_val = int(
            raw_retries
            if raw_retries is not None
            else (auto_retries if auto_retries is not None else 0)
        )

        clearance = item.get("clearance_ratio")
        if clearance is None and auto_whiteboard_cv and card.requires_whiteboard_cv:
            try:
                wb = compute_dataset_whiteboard_clearance(
                    root, ep_idx, camera=whiteboard_camera, roi=roi_tuple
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
        timing_src = str(
            item.get("timing_source")
            or ("annotation" if raw_t is not None else metrics.timing_source)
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
            model_name=str(item.get("model_name") or model_name or root.name),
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
            effective_fps=metrics.effective_fps,
            p95_inference_ms=metrics.p95_inference_ms,
            joint_hold_events=metrics.joint_hold_events,
            frame_count=metrics.frame_count,
            frame_duration_s=metrics.frame_duration_s,
            timing_source=timing_src,
            grasp_attempts=metrics.grasp_attempts,
            episode_index=ep_idx,
            dataset_root=str(root),
            source=source if raw_source is None else str(raw_source),
            notes="" if raw_notes is None else str(raw_notes),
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

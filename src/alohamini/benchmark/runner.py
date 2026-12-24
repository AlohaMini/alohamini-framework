"""Live `--benchmark2pro` runner and offline saved-dataset benchmark scorer."""

from __future__ import annotations

import gc
import importlib
import json
import math
import re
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


class _StartupAborted(Exception):
    """Internal control-flow signal when operator cancels during the startup wizard."""


_STEP_LABELS = ("①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧")


def _step_badge(index: int) -> str:
    return _STEP_LABELS[index] if 0 <= index < len(_STEP_LABELS) else f"({index + 1})"


def _sanitize_slug(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", name.strip()).strip("._")
    return cleaned or "policy"


def infer_default_model_name(source: str | Path | None) -> str:
    """Infer a readable default policy name from a checkpoint path or module:factory."""
    if source is None:
        return "policy"
    text = str(source).strip()
    if not text:
        return "policy"
    if ":" in text and not Path(text).expanduser().exists():
        mod, _, attr = text.partition(":")
        candidate = attr.strip() or mod.rsplit(".", 1)[-1].strip()
        return candidate or "policy"
    path = Path(text).expanduser().resolve()
    generic = {"checkpoint", "checkpoints", "pretrained_model", "last", "latest", "best"}
    cur = path
    for _ in range(4):
        low = cur.name.lower()
        is_step = bool(re.fullmatch(r"(?:step[_-]?)?\d+", low))
        if low in generic or is_step:
            if cur.parent != cur and cur.parent.name.lower() not in ("runs", ""):
                cur = cur.parent
                continue
        break
    return cur.name or "policy"


def _resolve_checkpoint_dir(raw_path: str | Path) -> Path | None:
    """Resolve a user-supplied checkpoint, policy.json, or run dir to a checkpoint dir."""
    text = str(raw_path).strip().strip("'\"").strip()
    if not text:
        return None
    try:
        base = Path(text).expanduser()
        if base.name == "policy.json" and base.is_file():
            return base.parent.resolve()
    except (OSError, ValueError):
        return None
    candidates = [
        base,
        base / "checkpoint",
        base / "checkpoints" / "last" / "pretrained_model",
        base / "checkpoints" / "last",
    ]
    for cand in candidates:
        try:
            if (cand / "policy.json").is_file():
                return cand.resolve()
        except (OSError, ValueError):
            continue
    ckpts_dir = base / "checkpoints"
    try:
        if ckpts_dir.is_dir():
            best_path: Path | None = None
            best_mtime = -1.0
            for step_dir in ckpts_dir.iterdir():
                if not step_dir.is_dir():
                    continue
                for cand in (step_dir / "pretrained_model", step_dir):
                    manifest = cand / "policy.json"
                    if manifest.is_file():
                        mtime = manifest.stat().st_mtime
                        if mtime > best_mtime:
                            best_mtime = mtime
                            best_path = cand.resolve()
            if best_path is not None:
                return best_path
    except (OSError, ValueError):
        return None
    return None


def _read_checkpoint_kind(ckpt_dir: Path) -> str | None:
    try:
        data = json.loads((ckpt_dir / "policy.json").read_text(encoding="utf-8"))
        kind = data.get("kind")
        return str(kind) if isinstance(kind, str) and kind.strip() else None
    except Exception:
        return None


def _discover_local_checkpoints(runs_root: Path, *, max_items: int = 12) -> list[dict]:
    """Discover recent native checkpoints under workspace runs/ (newest per run dir)."""
    if not runs_root.is_dir():
        return []
    discovered: list[dict] = []
    seen_resolved: set[Path] = set()
    try:
        entries = list(runs_root.iterdir())
    except OSError:
        return []
    for run_dir in entries:
        if not run_dir.is_dir():
            continue
        candidates: list[Path] = [
            run_dir / "checkpoint",
            run_dir,
            run_dir / "checkpoints" / "last" / "pretrained_model",
            run_dir / "checkpoints" / "last",
        ]
        ckpts_dir = run_dir / "checkpoints"
        if ckpts_dir.is_dir():
            try:
                for step_dir in ckpts_dir.iterdir():
                    if step_dir.is_dir():
                        candidates.append(step_dir / "pretrained_model")
                        candidates.append(step_dir)
            except OSError:
                pass
        best_path: Path | None = None
        best_mtime = -1.0
        for cand in candidates:
            manifest = cand / "policy.json"
            try:
                if manifest.is_file():
                    mtime = manifest.stat().st_mtime
                    if mtime > best_mtime:
                        best_mtime = mtime
                        best_path = cand.resolve()
            except OSError:
                continue
        if best_path is None or best_path in seen_resolved:
            continue
        seen_resolved.add(best_path)
        try:
            rel_label = str(best_path.relative_to(runs_root.resolve()))
        except ValueError:
            rel_label = str(best_path)
        discovered.append(
            {
                "path": best_path,
                "label": rel_label,
                "kind": _read_checkpoint_kind(best_path),
                "mtime": best_mtime,
            }
        )
    discovered.sort(key=lambda item: item["mtime"], reverse=True)
    return discovered[:max_items]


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


def _infer_task_hint(policy, model_name: str, *, extra_hint: str | None = None) -> str | None:
    """Best-effort hint for interactive task picker from model/run name or policy.task."""
    hints = [model_name.lower()]
    if extra_hint:
        hints.append(infer_default_model_name(extra_hint).lower())
    inst_dict = getattr(policy, "__dict__", None)
    if isinstance(inst_dict, dict) and isinstance(inst_dict.get("task"), str):
        hints.append(inst_dict["task"].lower())
    joined = " ".join(hints)
    tokens = {tok for tok in re.split(r"[^a-z0-9]+", joined) if tok}
    keyword_map = (
        ("T1", ("pickup", "bowl", "plate")),
        ("T2", ("whiteboard", "wipe", "erase")),
        ("T3", ("tangram", "module_to_shape", "pentagon")),
        ("T4", ("floor_toy", "floor", "retrieve")),
        ("T5", ("color_sort", "block", "basket")),
        ("T6", ("lift_axis", "mug", "rack", "cup", "mugrack")),
    )
    matches: list[str] = []
    for tid, words in keyword_map:
        if any(
            (w in joined if "_" in w else w in tokens)
            for w in words
        ):
            matches.append(tid)
    return matches[0] if len(matches) == 1 else None


def _prompt_task_scope(
    input_fn: Callable[[str], str],
    *,
    suggested_task: str | None = None,
    step_prefix: str = "",
    allow_quit: bool = False,
) -> tuple[list[str] | None, bool]:
    """Interactive task picker when operator did not specify --benchmark-tasks."""
    header = (
        "\n  1) T1 pickup (6+2卡)    2) T2 白板擦除 (6卡)    3) T3 七巧板 (6卡)\n"
        "  4) T4 移动抓取 (6卡)    5) T5 双臂积木 (6+2卡)  6) T6 杯架挂杯 (6卡)\n"
        "  d) 桌面 3 任务 (T1/T3/T5, 18+4卡)    a) 全部 6 任务 (36+4卡)\n"
        "  支持多选（空格或逗号分隔，如 1 6 或 T1 T3）"
    )
    if not step_prefix:
        header = "\n未指定 --benchmark-tasks，请选择本次要测的任务范围：" + header
    print(header, flush=True)
    default_label = suggested_task if suggested_task else "a"
    prompt_text = (
        f"{step_prefix}选择本次评测任务 [默认 {default_label}]: "
        if step_prefix
        else f"请选择 [默认 {default_label}]: "
    )
    while True:
        raw = input_fn(prompt_text).strip()
        if allow_quit and raw.lower() == "q":
            raise _StartupAborted()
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


def _prompt_policy_selection(
    input_fn: Callable[[str], str],
    *,
    selected_tasks: list[str],
    checkpoint_factory_builder: Callable[..., Callable] | None,
    robot_model: str,
    runs_root: Path,
    logs_root: Path,
    has_checkpoint_cli_options: bool = False,
    require_all_tasks: bool = False,
    step_prefix: str = "",
) -> dict:
    """Interactive policy/checkpoint picker for single, per-task, and manifest modes."""
    ckpts = _discover_local_checkpoints(runs_root)
    manifests = _discover_saved_manifests(logs_root)

    lines: list[str] = []
    if ckpts:
        lines.append(f"\n  已发现本地权重 ({runs_root}):")
        for idx, item in enumerate(ckpts, start=1):
            kind_tag = f"  [{item['kind']}]" if item.get("kind") else ""
            lines.append(f"    {idx}) {item['label']}{kind_tag}")
    else:
        lines.append(f"\n  ({runs_root} 中未发现本地 checkpoint，可直接粘贴路径或 module:factory)")
    if manifests:
        lines.append(f"  已保存的多权重清单 ({logs_root}):")
        for idx, item in enumerate(manifests, start=1):
            m_name = item.get("model_name") or "未命名"
            t_str = ",".join(item["tasks"])
            lines.append(f"    f{idx}) {item['label']}  ({m_name}: {t_str})")
    multi_task = len(selected_tasks) > 1
    if multi_task:
        lines.append(
            "  输入编号 / 权重路径 / module:factory / 清单 .json（所有选定任务共用同一策略）\n"
            "  输入 m 为所选任务分别指定权重（单任务策略模式，将自动保存清单以便复用）"
        )
    else:
        lines.append("  可输入上方编号、本地 checkpoint 路径、module:factory 或清单 .json")
    print("\n".join(lines), flush=True)

    def _parse_single_source(raw_text: str) -> tuple[Callable, dict[str, str], str]:
        cleaned = raw_text.strip().strip("'\"").strip()
        if not cleaned:
            raise ValueError("请输入权重编号、路径或 module:factory")
        if re.fullmatch(r"\d+", cleaned):
            if not ckpts:
                raise ValueError("当前未发现本地权重编号，请直接输入本地路径或 module:factory")
            idx = int(cleaned)
            if not (1 <= idx <= len(ckpts)):
                raise ValueError(f"编号超出范围（有效 1-{len(ckpts)}）")
            if checkpoint_factory_builder is None:
                raise ValueError("当前环境不支持加载原生 checkpoint，请使用 module:factory")
            ckpt_path = ckpts[idx - 1]["path"]
            return (
                checkpoint_factory_builder(str(ckpt_path)),
                {"checkpoint": str(ckpt_path)},
                infer_default_model_name(ckpt_path),
            )
        resolved_ckpt = _resolve_checkpoint_dir(cleaned)
        if resolved_ckpt is not None:
            if checkpoint_factory_builder is None:
                raise ValueError("当前环境不支持加载原生 checkpoint，请使用 module:factory")
            return (
                checkpoint_factory_builder(str(resolved_ckpt)),
                {"checkpoint": str(resolved_ckpt)},
                infer_default_model_name(resolved_ckpt),
            )
        path_exists = False
        try:
            path_exists = Path(cleaned).expanduser().exists()
        except (OSError, ValueError):
            path_exists = False
        if ":" in cleaned and not path_exists:
            if has_checkpoint_cli_options:
                raise ValueError(
                    "已传入原生权重专属参数（如 --device/--fixed-*/--policy.*），"
                    "不能加载外部 module:factory，请选择原生 checkpoint"
                )
            factory = _resolve_policy_factory(cleaned)
            return factory, {"policy": cleaned}, infer_default_model_name(cleaned)
        raise ValueError(
            f"未找到有效 checkpoint（目录需含 policy.json）且不是有效的 module:factory: {cleaned}"
        )

    def _load_manifest_choice(manifest_file: Path) -> dict:
        loaded = load_benchmark_manifest(
            manifest_file,
            checkpoint_factory_builder=checkpoint_factory_builder,
            robot_model=robot_model,
            has_checkpoint_cli_options=has_checkpoint_cli_options,
        )
        m_tasks = sorted(loaded["task_policy_factories"])
        overlap = [t for t in selected_tasks if t in m_tasks]
        if not overlap:
            raise ValueError(
                f"清单仅包含 {', '.join(m_tasks)}，与当前所选任务 {', '.join(selected_tasks)} "
                "无交集，请重新选择"
            )
        if require_all_tasks and len(overlap) < len(selected_tasks):
            missing = [t for t in selected_tasks if t not in m_tasks]
            raise ValueError(
                f"清单缺少指定题卡所需的任务 {', '.join(missing)}，请更换清单或权重"
            )
        return {
            "default_factory": None,
            "per_task_factories": loaded["task_policy_factories"],
            "manifest_initial_poses": loaded["task_initial_poses"],
            "inferred_model_name": _infer_manifest_model_name(
                manifest_file, loaded.get("model_name")
            ),
            "manifest_tasks": overlap,
            "generated_manifest_entries": None,
            "source_label": f"清单 {manifest_file.name} ({', '.join(overlap)})",
        }

    if multi_task:
        prompt_text = f"{step_prefix}选择策略 / 权重 [编号 / 路径 / m 按任务分配 / q 退出]: "
    else:
        tid = selected_tasks[0]
        prompt_text = (
            f"{step_prefix}选择 {tid} ({TASKS[tid].name_zh}) 策略 / 权重 "
            "[编号 / 路径 / module:factory / q 退出]: "
        )

    while True:
        raw = input_fn(prompt_text).strip()
        if raw.lower() == "q":
            raise _StartupAborted()
        cleaned = raw.strip("'\"").strip()
        low = cleaned.lower()

        if multi_task and low == "m":
            per_task_factories: dict[str, Callable] = {}
            generated_entries: dict[str, dict[str, str]] = {}
            assigned_names: list[str] = []
            skip_hint = "" if require_all_tasks else " / s 跳过"
            print(
                "  逐任务指定权重（输入上方编号、本地路径、module:factory"
                f"{'，输入 s 跳过该任务' if not require_all_tasks else ''}）：",
                flush=True,
            )
            for tid in selected_tasks:
                while True:
                    t_raw = input_fn(
                        f"    - {tid} ({TASKS[tid].name_zh}) 权重 [编号 / 路径{skip_hint}]: "
                    ).strip()
                    if t_raw.lower() == "q":
                        raise _StartupAborted()
                    if t_raw.lower() == "s":
                        if require_all_tasks:
                            print(
                                "      已通过 --benchmark-cards 指定该任务，不能跳过。",
                                flush=True,
                            )
                            continue
                        break
                    try:
                        factory, entry_spec, inferred = _parse_single_source(t_raw)
                        per_task_factories[tid] = factory
                        generated_entries[tid] = entry_spec
                        assigned_names.append(inferred)
                        break
                    except Exception as exc:
                        print(f"      输入无效: {exc}", flush=True)
            if not per_task_factories:
                print("  未分配任何任务权重，请重新选择或输入 q 退出。", flush=True)
                continue
            default_name = assigned_names[0] if len(set(assigned_names)) == 1 else "MyPolicy"
            return {
                "default_factory": None,
                "per_task_factories": per_task_factories,
                "manifest_initial_poses": {},
                "inferred_model_name": default_name,
                "manifest_tasks": list(per_task_factories),
                "generated_manifest_entries": generated_entries,
                "source_label": f"按任务 {len(per_task_factories)} 个独立权重",
            }

        m_match = re.fullmatch(r"f(\d+)", low)
        if m_match:
            if not manifests:
                print("当前未发现已保存清单，可直接粘贴 .json 路径。", flush=True)
                continue
            idx = int(m_match.group(1))
            if 1 <= idx <= len(manifests):
                try:
                    return _load_manifest_choice(manifests[idx - 1]["path"])
                except Exception as exc:
                    print(f"清单加载失败: {exc}", flush=True)
                    continue
            print(f"清单编号超出范围（有效 f1-f{len(manifests)}）。", flush=True)
            continue

        # Check checkpoint / policy.json BEFORE treating .json as a multi-task manifest.
        if _resolve_checkpoint_dir(cleaned) is None and low.endswith(".json"):
            try:
                m_path = Path(cleaned).expanduser()
                is_file = m_path.is_file()
            except (OSError, ValueError) as exc:
                print(f"路径无效: {exc}", flush=True)
                continue
            if is_file:
                try:
                    return _load_manifest_choice(m_path)
                except Exception as exc:
                    print(f"清单加载失败: {exc}", flush=True)
                    continue
            print(f"未找到清单文件: {m_path}", flush=True)
            continue

        try:
            factory, entry_spec, inferred = _parse_single_source(cleaned)
            src_desc = entry_spec.get("checkpoint") or entry_spec.get("policy") or inferred
            return {
                "default_factory": factory,
                "per_task_factories": {},
                "manifest_initial_poses": {},
                "inferred_model_name": inferred,
                "manifest_tasks": None,
                "generated_manifest_entries": None,
                "source_label": str(src_desc),
            }
        except Exception as exc:
            print(f"输入无效: {exc}", flush=True)


def _prompt_model_name(
    input_fn: Callable[[str], str],
    *,
    default_name: str,
    step_prefix: str = "",
) -> str:
    """Confirm or customize policy display name used for tables and default output folder."""
    raw = input_fn(
        f"{step_prefix}策略名称（汇总表分组与目录标识）[直接回车={default_name}]: "
    ).strip()
    if raw.lower() == "q":
        raise _StartupAborted()
    return raw or default_name


def _prompt_tier_scope(
    input_fn: Callable[[str], str],
    *,
    has_semantic: bool,
    step_prefix: str = "",
) -> tuple[list[str] | None, bool]:
    """Interactive difficulty tier + semantic card selector."""
    if has_semantic:
        print(
            "  可选档位: L0 (分布内) / L1 (轻度OOD) / L2 (强OOD) / S (语言语义，仅语言策略)\n"
            "  快捷输入: all (全部含S) | std (仅通用 L0+L1+L2，跳过S) | L0 | L0 L1 | L2 | S",
            flush=True,
        )
    else:
        print(
            "  可选档位: L0 (分布内) / L1 (轻度OOD) / L2 (强OOD)\n"
            "  快捷输入: all (L0+L1+L2) | L0 | L0 L1 | L2",
            flush=True,
        )
    tier_map = {"0": "L0", "1": "L1", "2": "L2", "l0": "L0", "l1": "L1", "l2": "L2", "s": "S"}
    while True:
        raw = input_fn(f"{step_prefix}选择难度档位 [直接回车=all]: ").strip()
        low = raw.lower()
        if low == "q":
            raise _StartupAborted()
        if not raw or low == "all":
            return None, has_semantic
        if low in ("std", "nos", "no-s", "non-semantic", "通用"):
            return None, False
        tokens = [t.strip().lower() for t in raw.replace(",", " ").split() if t.strip()]
        resolved: list[str] = []
        valid = True
        printed_error = False
        for tok in tokens:
            mapped = tier_map.get(tok)
            if mapped is None:
                valid = False
                break
            if mapped == "S" and not has_semantic:
                print("  当前所选任务不含 S 语义题卡（或已禁用 S 卡），请选 L0/L1/L2。", flush=True)
                valid = False
                printed_error = True
                break
            resolved.append(mapped)
        if valid and resolved:
            unique_tiers = list(dict.fromkeys(resolved))
            return unique_tiers, ("S" in unique_tiers)
        if not printed_error:
            print("  输入无效，请输入 all、std、L0、L1、L2（或多选空格分隔）。", flush=True)


def _prompt_repeats(
    input_fn: Callable[[str], str],
    *,
    step_prefix: str = "",
    allow_quit: bool = False,
) -> int:
    """Ask for per-card repeat count K interactively when --benchmark-repeats was omitted."""
    while True:
        raw = input_fn(
            f"{step_prefix}每张题卡重复测几轮（筛选填 1，正式 Mean±SD 建议 2 或 3）[直接回车=1]: "
        ).strip()
        if allow_quit and raw.lower() == "q":
            raise _StartupAborted()
        if not raw:
            return 1
        try:
            k = int(raw)
            if k >= 1:
                return k
        except ValueError:
            pass
        print(f"输入无效 {raw!r}，请输入 >= 1 的整数（或直接回车默认 1）。", flush=True)


def _prompt_output_dir(
    input_fn: Callable[[str], str],
    *,
    default_dir: Path,
    step_prefix: str = "",
) -> Path:
    """Confirm or customize the benchmark output directory."""
    while True:
        raw = input_fn(f"{step_prefix}结果输出目录 [直接回车={default_dir}]: ").strip()
        if raw.lower() == "q":
            raise _StartupAborted()
        cleaned = raw.strip("'\"").strip()
        if not cleaned:
            return default_dir
        try:
            cand = Path(cleaned).expanduser().resolve()
            if cand.exists() and not cand.is_dir():
                print(f"  路径已存在且不是目录: {cand}，请重新输入。", flush=True)
                continue
            return cand
        except (OSError, ValueError) as exc:
            print(f"  路径无效: {exc}，请重新输入。", flush=True)


def _prompt_resume_if_needed(
    input_fn: Callable[[str], str],
    *,
    overlap_count: int,
    total_planned: int,
    out_root: Path,
) -> bool:
    """Ask whether to skip overlapping completed trials found in output_dir."""
    while True:
        raw = (
            input_fn(
                f"检测到 {out_root} 中已有 {overlap_count}/{total_planned} 轮同模型记录，"
                "是否跳过已完成题卡续测？[Y/n]: "
            )
            .strip()
            .lower()
        )
        if raw == "q":
            raise _StartupAborted()
        if raw in ("", "y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("请输入 y（续测跳过已完成）或 n（重新测试并更新记录）。", flush=True)


def _json_safe(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _save_generated_manifest(
    out_root: Path,
    *,
    model_name: str,
    defaults: Mapping[str, object] | None,
    task_entries: Mapping[str, Mapping[str, str]],
) -> Path:
    """Save or merge an interactively built per-task manifest to <out_root>/run_manifest.json."""
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "run_manifest.json"
    existing_defaults: dict[str, object] = {}
    existing_tasks: dict[str, dict[str, object]] = {}
    if manifest_path.is_file():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("defaults"), Mapping):
                existing_defaults = dict(prev["defaults"])
            if isinstance(prev.get("tasks"), Mapping):
                for k, v in prev["tasks"].items():
                    if isinstance(v, Mapping):
                        existing_tasks[str(k).upper()] = dict(v)
        except Exception:
            pass
    if defaults:
        for k, v in defaults.items():
            existing_defaults[k] = _json_safe(v)
    for tid, spec in task_entries.items():
        merged_entry = dict(existing_tasks.get(tid.upper(), {}))
        merged_entry.pop("checkpoint", None)
        merged_entry.pop("policy_path", None)
        merged_entry.pop("policy", None)
        merged_entry.pop("policy_factory", None)
        merged_entry.update(spec)
        existing_tasks[tid.upper()] = merged_entry
    payload: dict[str, object] = {"model_name": model_name}
    if existing_defaults:
        payload["defaults"] = existing_defaults
    payload["tasks"] = existing_tasks
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest_path


def _prompt_episode_judgment(
    input_fn: Callable[[str], str],
    *,
    card: BenchmarkCard,
    round_idx: int,
    repeats: int,
    t_actual: float,
    l_actual: float | None,
    auto_clearance: float | None,
    auto_retries: int | None,
    early_reason: str | None,
) -> tuple[dict | None, bool]:
    """Step-by-step fill-in-the-blank interactive operator judgment with per-task S0-S4 rubric."""
    spec = TASKS[card.task_id]
    l_str = f"{l_actual:.2f}" if l_actual is not None else "-"
    print(
        "\n------------------------------------------------------------\n"
        f"【本回合判定】{card.card_id} (R{round_idx}/{repeats}) | "
        f"耗时 {t_actual:.1f}s | 路程 L={l_str}\n"
        "  0) S0 (0分)      未启动 / 远离目标 / 未有效靠近\n"
        f"  1) S1 (10分)     {spec.s1_desc}\n"
        f"  2) S2 (25分)     {spec.s2_desc}\n"
        f"  3) S3 (50分)     {spec.s3_desc}\n"
        f"  4) S4 (70-100分) {spec.s4_desc}\n"
        "  x) 安全事故 (0分)    redo) 本遍作废立即重跑\n"
        "------------------------------------------------------------",
        flush=True,
    )

    default_stage_input = ""
    stage_hint = ""
    if early_reason == "safety":
        default_stage_input = "x"
        stage_hint = " [直接回车=x安全事故]"
    elif (
        card.requires_whiteboard_cv
        and auto_clearance is not None
        and auto_clearance >= WHITEBOARD_SUCCESS_THRESHOLD
    ):
        default_stage_input = "4"
        stage_hint = f" [直接回车=4(CV={auto_clearance * 100:.1f}%达标)]"

    stage: str | None = None
    while stage is None:
        raw = input_fn(f"① 本回合达到哪个阶段 [0/1/2/3/4/x/redo]{stage_hint}: ").strip()
        if not raw and default_stage_input:
            raw = default_stage_input
        low = raw.lower()
        if low == "redo":
            print("[BENCH] 已标记本次回合无效，立即重跑当前题卡。", flush=True)
            return None, True
        if low in ("x", "safety", "estop", "e-stop"):
            return (
                {
                    "stage": "S0",
                    "safety_violation": 1,
                    "task_violations": 0,
                    "completed_items": None,
                    "total_items": card.target_count,
                    "clearance_ratio": auto_clearance,
                    "retries": int(auto_retries or 0),
                    "notes": "safety-stop",
                },
                False,
            )
        # Backwards-compatible single-line shortcut (e.g. "s4 v=1", "s3 k=2/3", "4 v=1").
        if any(ch.isspace() for ch in raw) or "=" in raw:
            parts = raw.split(None, 1)
            first_tok = parts[0]
            rest = parts[1] if len(parts) > 1 else ""
            shortcut = raw
            if re.fullmatch(r"[0-4]", first_tok):
                shortcut = f"S{first_tok}" + (f" {rest}" if rest else "")
            try:
                parsed = parse_operator_tag(
                    shortcut,
                    default_total_items=card.target_count,
                    auto_clearance=auto_clearance,
                    auto_retries=auto_retries,
                )
                if parsed["total_items"] != card.target_count:
                    raise ValueError(
                        f"本卡目标总件数为 {card.target_count}，不能改为 {parsed['total_items']}"
                    )
                return parsed, False
            except ValueError as exc:
                print(f"输入格式有误: {exc}", flush=True)
                continue
        if re.fullmatch(r"[0-4]", low):
            stage = f"S{low}"
        elif re.fullmatch(r"s[0-4]", low):
            stage = low.upper()
        else:
            print("输入无效，请输入 0、1、2、3、4、x 或 redo。", flush=True)

    step_labels = ("②", "③", "④", "⑤")
    step_idx = 0

    completed_items: int | None = None
    if card.target_count > 1 and stage in ("S2", "S3"):
        while True:
            raw_k = input_fn(
                f"{step_labels[step_idx]} 完成目标件数（共 {card.target_count} 件，"
                f"填 0-{card.target_count}）[直接回车跳过]: "
            ).strip()
            if not raw_k:
                completed_items = None
                break
            try:
                k_val = int(raw_k)
                if 0 <= k_val <= card.target_count:
                    completed_items = k_val
                    break
            except ValueError:
                pass
            print(f"请输入 0 到 {card.target_count} 之间的整数，或直接回车跳过。", flush=True)
        step_idx += 1

    clearance_val = auto_clearance
    if card.requires_whiteboard_cv and clearance_val is None and stage in ("S2", "S3", "S4"):
        while True:
            raw_c = input_fn(
                f"{step_labels[step_idx]} T2 未获取到自动清除率，可手填清除率 "
                "(如 0.85 或 85) [直接回车跳过]: "
            ).strip()
            if not raw_c:
                break
            try:
                is_pct = raw_c.endswith("%")
                c_num = float(raw_c.rstrip("%"))
                c_norm = c_num / 100.0 if (is_pct or c_num > 1.0) else c_num
                if math.isfinite(c_norm) and 0.0 <= c_norm <= 1.0:
                    clearance_val = c_norm
                    break
            except ValueError:
                pass
            print("请输入 0-1 或 0-100 之间的清除率数值，或直接回车跳过。", flush=True)
        step_idx += 1

    v_dist = 0
    while True:
        raw_v = input_fn(
            f"{step_labels[step_idx]} 是否有任务违约（抓错颜色/碰翻无关物等，填次数）[直接回车=0]: "
        ).strip()
        if not raw_v:
            v_dist = 0
            break
        try:
            v_val = int(raw_v)
            if v_val >= 0:
                v_dist = v_val
                break
        except ValueError:
            pass
        print("请输入 >= 0 的整数（直接回车表示无违约 0）。", flush=True)
    step_idx += 1

    retries = int(auto_retries or 0)
    if stage != "S0" and not card.requires_whiteboard_cv:
        auto_label = (
            f"夹爪自动检测={auto_retries}" if auto_retries is not None else "默认=0"
        )
        while True:
            raw_r = input_fn(
                f"{step_labels[step_idx]} 本回合内抓滑重抓次数（{auto_label}，不是重复测几轮）"
                f"[直接回车={retries}]: "
            ).strip()
            if not raw_r:
                break
            try:
                r_val = int(raw_r)
                if r_val >= 0:
                    retries = r_val
                    break
            except ValueError:
                pass
            print(f"请输入 >= 0 的整数（直接回车沿用 {retries}）。", flush=True)

    return (
        {
            "stage": stage,
            "safety_violation": 0,
            "task_violations": v_dist,
            "completed_items": completed_items,
            "total_items": card.target_count,
            "clearance_ratio": clearance_val,
            "retries": retries,
            "notes": "",
        },
        False,
    )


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


def _capture_live_camera_bgr(
    client, camera: str | None, *, timeout_s: float = 1.5
) -> tuple | None:
    """Capture a fresh live BGR frame (waking Host JPEG encoders after state-only reset)."""
    try:
        import cv2
        import numpy as np

        from alohamini.errors import ResponseTimeoutError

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


def _coerce_ensemble_coeff(value):
    if value is None:
        return None
    if isinstance(value, str):
        low = value.strip().lower()
        if low == "none":
            return None
        if low == "checkpoint":
            return "checkpoint"
        num = float(low)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        num = float(value)
    else:
        raise ValueError(f"Invalid temporal_ensemble_coeff in manifest: {value!r}")
    if not math.isfinite(num) or num < 0:
        raise ValueError(f"temporal_ensemble_coeff must be finite and >= 0, got {value!r}")
    return num


def load_benchmark_manifest(
    manifest_path: str | Path,
    *,
    checkpoint_factory_builder: Callable[..., Callable] | None = None,
    robot_model: str = "alohamini2pro",
    has_checkpoint_cli_options: bool = False,
) -> dict:
    """Load per-task checkpoint/policy manifest JSON for single-task model switching."""
    from alohamini.fixed import dimensions

    path = Path(manifest_path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Benchmark manifest must be a JSON object: {path}")
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, Mapping) or not raw_tasks:
        raise ValueError(f"Benchmark manifest requires a non-empty 'tasks' mapping: {path}")

    allowed_dims = set(dimensions(["arm_left", "arm_right", "base", "lift_axis"], robot_model))
    defaults = data.get("defaults") if isinstance(data.get("defaults"), Mapping) else {}
    override_keys = (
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
    task_factories: dict[str, Callable] = {}
    task_initial_poses: dict[str, dict[str, float]] = {}

    def _resolve_rel(raw_p: str) -> str:
        p = Path(str(raw_p)).expanduser()
        return str(p if p.is_absolute() else (path.parent / p).resolve())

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
            ckpt_str = _resolve_rel(str(ckpt))
            ckpt_overrides: dict[str, object] = {}
            for k in override_keys:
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
                ckpt_str,
                ckpt_device=merged.get("device"),
                ckpt_overrides=ckpt_overrides,
            )
        elif pol_spec:
            if has_checkpoint_cli_options:
                raise ValueError(
                    f"Manifest task {tid} uses external policy {pol_spec!r}, which cannot be "
                    "combined with checkpoint-only CLI options (--device/--fixed-*/--policy.*)"
                )
            task_factories[tid] = _resolve_policy_factory(pol_spec)
        else:
            raise ValueError(f"Manifest task {tid} must specify 'checkpoint' or 'policy'")

    return {
        "model_name": data.get("model_name"),
        "task_policy_factories": task_factories,
        "task_initial_poses": task_initial_poses,
    }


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
    - Interactive runs support a unified step-by-step startup wizard (task scope, checkpoint/policy
      selection with auto-discovery & per-task manifest generation, model name, tiers/semantic,
      repeats, output directory & auto-resume detection) and fill-in-the-blank episode judgment.
    - Supports both multi-task checkpoints (`--policy.path`), external `--policy module:factory`,
      and single-task multi-checkpoint manifests (`--benchmark-manifest`) with GPU cleanup.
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
        str(k).upper(): _resolve_policy_factory(v)
        for k, v in (task_policy_factories or {}).items()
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
    chosen_resume = bool(resume)
    generated_manifest_entries: dict[str, dict[str, str]] | None = None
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
                    has_checkpoint_cli_options=has_checkpoint_cli_options,
                    require_all_tasks=(card_ids is not None),
                    step_prefix=_next_wizard_prefix(),
                )
                default_factory = picked["default_factory"]
                per_task_factories = dict(picked["per_task_factories"])
                active_manifest_poses.update(picked["manifest_initial_poses"])
                policy_source_label = picked["source_label"]
                generated_manifest_entries = picked["generated_manifest_entries"]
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

            # Step 3: Policy display name (interactive CLI when --model-name omitted)
            if interactive_setup and not non_interactive and prompt_model_name:
                chosen_model_name = _prompt_model_name(
                    input_fn,
                    default_name=chosen_model_name,
                    step_prefix=_next_wizard_prefix(),
                )

            # Step 4: Difficulty tier / semantic card selection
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

            # Step 5: Repeat count K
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

            schedule = _build_schedule(selected_cards, repeats=repeats, order=order)
            stamp = time.strftime("%Y%m%d_%H%M%S")

            # Step 6: Output directory
            if (
                interactive_setup
                and not non_interactive
                and prompt_output_dir
                and chosen_output_dir is None
            ):
                default_out = ws_paths.logs / f"bench_{_sanitize_slug(chosen_model_name)}"
                chosen_output_dir = _prompt_output_dir(
                    input_fn,
                    default_dir=default_out,
                    step_prefix=_next_wizard_prefix(),
                )

            out_root = (
                Path(chosen_output_dir).expanduser().resolve()
                if chosen_output_dir is not None
                else (
                    ws_paths.logs
                    / "benchmark2pro"
                    / f"{_sanitize_slug(chosen_model_name)}_{stamp}"
                )
            )

            # Inspect existing records before creating any files so aborting leaves disk clean.
            results_path = out_root / "results.jsonl"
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

            existing_keys: set[tuple[str, int, str]] = {
                (r.model_name, r.round_index, r.card_id) for r in existing_records
            } | {_pending_key(entry) for entry in pending_entries}
            overlap_count = sum(
                1
                for card, r_idx in schedule
                if (chosen_model_name, r_idx, card.card_id) in existing_keys
            )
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

            completed_keys: set[tuple[str, int, str]] = existing_keys if chosen_resume else set()
            remaining_schedule = [
                (card, r_idx)
                for card, r_idx in schedule
                if (chosen_model_name, r_idx, card.card_id) not in completed_keys
            ]

            # Print compact plan summary in interactive CLI mode; confirm when wizard prompted.
            if interactive_setup and not non_interactive:
                plan_tasks = ", ".join(dict.fromkeys(c.task_id for c in selected_cards))
                plan_tiers = ", ".join(dict.fromkeys(c.tier for c in selected_cards))
                resume_note = (
                    f"（续测跳过已完成 {len(schedule) - len(remaining_schedule)} 轮，"
                    f"待测 {len(remaining_schedule)} 轮）"
                    if chosen_resume and len(remaining_schedule) < len(schedule)
                    else ""
                )
                reset_summary = "开启（每回合推理前归位 18 维初始姿态）" if auto_reset else "关闭"
                print(
                    "\n------------------------------------------------------------\n"
                    "【本次评测计划】\n"
                    f"  策略名称: {chosen_model_name}  ({policy_source_label})\n"
                    f"  任务范围: {plan_tasks} | 档位: {plan_tiers}\n"
                    f"  评测规模: {len(selected_cards)} 张题卡 × {repeats} 轮 = "
                    f"{len(schedule)} 回合{resume_note}\n"
                    f"  自动复位: {reset_summary}\n"
                    f"  输出目录: {out_root}\n"
                    "------------------------------------------------------------",
                    flush=True,
                )
                if wizard_step > 0 and remaining_schedule:
                    while True:
                        confirm = (
                            input_fn("确认开始并连接机器人？[直接回车/y 开始，n/q 取消]: ")
                            .strip()
                            .lower()
                        )
                        if confirm in ("", "y", "yes"):
                            break
                        if confirm in ("q", "n", "no"):
                            raise _StartupAborted()
                        print("输入无效，请按回车或 y 开始，输入 n 或 q 取消。", flush=True)
        except _StartupAborted:
            print("[BENCH] 已取消本次评测，未连接机器人。", flush=True)
            return {
                "aborted": True,
                "output_dir": None,
                "dataset_root": None,
                "results_jsonl": None,
                "pending_annotations_jsonl": None,
                "summary_csv": None,
                "summary_md": None,
                "summary_xlsx": None,
                "trial_count": 0,
                "pending_count": 0,
                "summary": None,
            }

        model_name = chosen_model_name
        manifest_initial_poses = active_manifest_poses
        out_root.mkdir(parents=True, exist_ok=True)
        if generated_manifest_entries:
            saved_manifest = _save_generated_manifest(
                out_root,
                model_name=model_name,
                defaults=manifest_defaults,
                task_entries=generated_manifest_entries,
            )
            print(
                f"[BENCH] 已自动保存多权重清单: {saved_manifest} "
                "（下次可直接用 --benchmark-manifest 复用）",
                flush=True,
            )

        records: list[EpisodeScore] = list(existing_records)
        if not remaining_schedule:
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

        # Load the first REMAINING task's policy BEFORE connecting to Host so bad paths fail safely.
        first_task = remaining_schedule[0][0].task_id
        if policy_holder[0] is None:
            first_factory = per_task_factories.get(first_task) or default_factory
            policy_holder[0] = _load_and_validate_policy(first_factory, fps=fps)
            active_policy_task = first_task
            active_policy_factory = first_factory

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
            fixed_config
            if (fixed_config and not per_task_factories and not auto_reset)
            else None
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

            policy = policy_holder[0]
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
                    f"布置要求: {card.setup_zh}\n"
                    f"语言指令: {card.prompt}",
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

                if pending_unverified:
                    pending_item = {
                        "episode_index": recorded_ep_idx,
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
                            "episode_index": recorded_ep_idx,
                            "round_index": round_idx,
                            "card_id": card.card_id,
                            "task_id": card.task_id,
                            "tier": card.tier,
                            "prompt": card.prompt,
                            "status": "pending_judgment",
                            "policy_checkpoint": _policy_checkpoint_label(policy),
                            "fixed_dimensions": fixed_config,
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
                        "episode_index": recorded_ep_idx,
                        "round_index": round_idx,
                        "card_id": card.card_id,
                        "task_id": card.task_id,
                        "tier": card.tier,
                        "prompt": card.prompt,
                        "policy_checkpoint": _policy_checkpoint_label(policy),
                        "fixed_dimensions": fixed_config,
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
        raw_ep_idx = item.get("episode_index")
        ep_idx = None if raw_ep_idx is None else int(raw_ep_idx)
        card = get_card(str(item["card_id"]), cards)
        metrics = (
            extract_episode_metrics(
                root,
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
            effective_fps=None if metrics is None else metrics.effective_fps,
            p95_inference_ms=None if metrics is None else metrics.p95_inference_ms,
            joint_hold_events=0 if metrics is None else metrics.joint_hold_events,
            frame_count=None if metrics is None else metrics.frame_count,
            frame_duration_s=None if metrics is None else metrics.frame_duration_s,
            timing_source=timing_src,
            grasp_attempts=None if metrics is None else metrics.grasp_attempts,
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

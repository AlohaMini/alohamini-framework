"""Interactive startup wizard and per-episode fill-in-the-blank judgment prompts."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .checkpoints import (
    _discover_local_checkpoints,
    _filter_checkpoints_for_tasks,
    _format_ckpt_tag,
    _group_datasets,
    _resolve_checkpoint_dir,
    infer_default_model_name,
)
from .dataset_metrics import DemoReference
from .manifest import (
    _discover_saved_manifests,
    _infer_manifest_model_name,
    load_benchmark_manifest,
)
from .scoring import WHITEBOARD_SUCCESS_THRESHOLD, parse_operator_tag
from .suite import TASKS, BenchmarkCard


class _StartupAborted(Exception):
    """Internal control-flow signal when operator cancels during the startup wizard."""


_STEP_LABELS = ("①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧")


def _step_badge(index: int) -> str:
    return _STEP_LABELS[index] if 0 <= index < len(_STEP_LABELS) else f"({index + 1})"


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


def _prompt_policy_selection(
    input_fn: Callable[[str], str],
    *,
    selected_tasks: list[str],
    checkpoint_factory_builder: Callable[..., Callable] | None,
    robot_model: str,
    runs_root: Path,
    logs_root: Path,
    refs: Mapping[str, DemoReference] | None = None,
    has_checkpoint_cli_options: bool = False,
    require_all_tasks: bool = False,
    step_prefix: str = "",
    resolve_policy_factory: Callable | None = None,
) -> dict:
    """Dataset-aware interactive policy/checkpoint picker (single, per-task m, and manifests)."""
    if resolve_policy_factory is None:
        from . import runner as _runner

        resolve_policy_factory = _runner._resolve_policy_factory

    all_ckpts = _discover_local_checkpoints(runs_root)
    manifests = _discover_saved_manifests(logs_root)
    ds_groups = _group_datasets(all_ckpts)
    page_limit = 15

    def _initial_view(task_scope: Sequence[str]) -> tuple[list[dict], str, bool]:
        if not all_ckpts:
            return [], "空", False
        matched = _filter_checkpoints_for_tasks(all_ckpts, task_scope, refs=refs)
        if matched:
            task_tag = ",".join(task_scope)
            return matched, f"已匹配 {task_tag} 数据集", False
        return list(all_ckpts), "全部本地权重（未匹配到对应数据集名称）", False

    def _render_catalog(
        visible_all: list[dict],
        scope_label: str,
        *,
        show_all_rows: bool,
        include_manifests: bool,
        multi_task_hint: bool,
        indent: str = "  ",
    ) -> list[dict]:
        displayed = visible_all if show_all_rows else visible_all[:page_limit]
        lines: list[str] = []
        if displayed:
            total_note = (
                f"显示 {len(displayed)}/{len(visible_all)} 个"
                if len(displayed) < len(visible_all)
                else f"共 {len(displayed)} 个"
            )
            grand_note = (
                f"，本地总计 {len(all_ckpts)} 个" if len(visible_all) != len(all_ckpts) else ""
            )
            lines.append(f"\n{indent}{scope_label}（{total_note}{grand_note}）:")
            for idx, item in enumerate(displayed, start=1):
                lines.append(f"{indent}  {idx}) {item['label']}{_format_ckpt_tag(item)}")
        elif all_ckpts:
            lines.append(
                f"\n{indent}当前筛选（{scope_label}）无匹配项，"
                f"输入 all 查看全部 {len(all_ckpts)} 个权重。"
            )
        else:
            lines.append(
                f"\n{indent}({runs_root} 中未发现本地 checkpoint，可直接粘贴路径或 module:factory)"
            )
        if include_manifests and manifests:
            lines.append(f"{indent}已保存的多权重清单 ({logs_root}):")
            for idx, item in enumerate(manifests, start=1):
                m_name = item.get("model_name") or "未命名"
                t_str = ",".join(item["tasks"])
                lines.append(f"{indent}  f{idx}) {item['label']}  ({m_name}: {t_str})")
        if all_ckpts:
            lines.append(
                f"{indent}检索: d 按数据集筛选 | /关键词 过滤(如 /smolvla 或 /ema) | all 显示全部"
            )
        if multi_task_hint:
            lines.append(
                f"{indent}输入编号/路径/module:factory 共用同一策略，或输入 m 按任务分别选权重"
            )
        print("\n".join(lines), flush=True)
        return displayed

    def _handle_filter_command(
        cleaned: str,
        *,
        task_scope: Sequence[str],
        indent: str = "  ",
    ) -> tuple[bool, tuple[list[dict], str, bool] | None]:
        low = cleaned.lower()
        if low == "all":
            return True, (list(all_ckpts), "全部本地权重", True)
        if low == "d":
            if not ds_groups:
                print(f"{indent}当前未发现任何本地数据集权重。", flush=True)
                return True, None
            print(f"\n{indent}本地可用数据集（共 {len(ds_groups)} 个）:", flush=True)
            for idx, (ds_name, items) in enumerate(ds_groups, start=1):
                print(f"{indent}  d{idx}) {ds_name} ({len(items)} 个权重)", flush=True)
            pick = input_fn(
                f"{indent}输入 d1-d{len(ds_groups)} 或数据集关键词筛选 [直接回车返回]: "
            ).strip()
            if not pick:
                return True, None
            if pick.lower() == "q":
                raise _StartupAborted()
            cleaned_pick = pick.strip()
            low_pick = cleaned_pick.lower()
            if low_pick.startswith("d:"):
                cleaned_pick = cleaned_pick[2:].strip()
                low_pick = cleaned_pick.lower()
                if not low_pick:
                    print(f"{indent}数据集关键词不能为空，已返回当前列表。", flush=True)
                    return True, None
            dm = re.fullmatch(r"d?(\d+)", low_pick)
            if dm:
                d_idx = int(dm.group(1))
                if 1 <= d_idx <= len(ds_groups):
                    ds_name, items = ds_groups[d_idx - 1]
                    return True, (list(items), f"数据集 {ds_name}", True)
                print(f"{indent}数据集编号超出范围（有效 1-{len(ds_groups)}）。", flush=True)
                return True, None
            matched = [
                it
                for it in all_ckpts
                if low_pick in str(it.get("dataset") or "").lower()
                or low_pick in str(it.get("label") or "").lower()
            ]
            return True, (matched, f"数据集筛选 {cleaned_pick!r}", True)
        dm = re.fullmatch(r"d(\d+)", low)
        if dm:
            if not ds_groups:
                print(f"{indent}当前未发现任何本地数据集权重。", flush=True)
                return True, None
            d_idx = int(dm.group(1))
            if 1 <= d_idx <= len(ds_groups):
                ds_name, items = ds_groups[d_idx - 1]
                return True, (list(items), f"数据集 {ds_name}", True)
            print(f"{indent}数据集编号超出范围（有效 d1-d{len(ds_groups)}）。", flush=True)
            return True, None
        if low.startswith("d:"):
            q_ds = cleaned[2:].strip().lower()
            if not q_ds:
                print(
                    f"{indent}请在 d: 后输入数据集关键词（如 d:pickup_fixh_570mm_rgb），"
                    "或输入 d 列出数据集。",
                    flush=True,
                )
                return True, None
            matched = [it for it in all_ckpts if q_ds in str(it.get("dataset") or "").lower()]
            return True, (matched, f"数据集包含 {q_ds!r}", True)
        if cleaned.startswith("/") and len(cleaned) > 1 and "/" not in cleaned[1:]:
            is_ckpt_or_manifest = _resolve_checkpoint_dir(cleaned) is not None
            if not is_ckpt_or_manifest and low.endswith(".json"):
                try:
                    is_ckpt_or_manifest = Path(cleaned).is_file()
                except (OSError, ValueError):
                    is_ckpt_or_manifest = False
            if not is_ckpt_or_manifest:
                kw = cleaned[1:].strip().lower()
                matched = [
                    it
                    for it in all_ckpts
                    if kw in str(it.get("label") or "").lower()
                    or kw in str(it.get("kind") or "").lower()
                    or kw in str(it.get("dataset") or "").lower()
                    or (kw == "ema" and bool(it.get("is_ema")))
                ]
                return True, (matched, f"关键词 {kw!r}", True)
        return False, None

    def _parse_single_source(
        raw_text: str, displayed: list[dict]
    ) -> tuple[Callable, dict[str, str], str, Path | None, Path | None, str | None]:
        cleaned = raw_text.strip().strip("'\"").strip()
        if not cleaned:
            raise ValueError("请输入权重编号、路径、/关键词、d 或 module:factory")
        if re.fullmatch(r"\d+", cleaned):
            if not displayed:
                raise ValueError("当前列表为空，请输入 all / d 检索，或直接粘贴路径")
            idx = int(cleaned)
            if not (1 <= idx <= len(displayed)):
                raise ValueError(f"编号超出当前列表范围（有效 1-{len(displayed)}）")
            if checkpoint_factory_builder is None:
                raise ValueError("当前环境不支持加载原生 checkpoint，请使用 module:factory")
            chosen = displayed[idx - 1]
            display_p = Path(chosen["display_path"])
            pinned_p = Path(chosen["path"]).resolve()
            return (
                checkpoint_factory_builder(str(pinned_p)),
                {"checkpoint": str(pinned_p)},
                infer_default_model_name(display_p),
                pinned_p,
                display_p,
                None,
            )
        resolved_ckpt = _resolve_checkpoint_dir(cleaned)
        if resolved_ckpt is not None:
            if checkpoint_factory_builder is None:
                raise ValueError("当前环境不支持加载原生 checkpoint，请使用 module:factory")
            raw_p = Path(cleaned).expanduser()
            display_p = raw_p.parent if raw_p.name == "policy.json" else raw_p
            if not (display_p / "policy.json").is_file():
                display_p = resolved_ckpt
            return (
                checkpoint_factory_builder(str(resolved_ckpt)),
                {"checkpoint": str(resolved_ckpt)},
                infer_default_model_name(display_p),
                resolved_ckpt,
                display_p,
                None,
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
            factory = resolve_policy_factory(cleaned)
            return (
                factory,
                {"policy": cleaned},
                infer_default_model_name(cleaned),
                None,
                None,
                cleaned,
            )
        raise ValueError(
            f"未找到有效 checkpoint（目录需含 policy.json）且不是有效的 module:factory: {cleaned}"
        )

    def _load_manifest_choice(manifest_file: Path) -> dict:
        loaded = load_benchmark_manifest(
            manifest_file,
            checkpoint_factory_builder=checkpoint_factory_builder,
            robot_model=robot_model,
            has_checkpoint_cli_options=has_checkpoint_cli_options,
            resolve_policy_factory=resolve_policy_factory,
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
            raise ValueError(f"清单缺少指定题卡所需的任务 {', '.join(missing)}，请更换清单或权重")
        return {
            "default_factory": None,
            "per_task_factories": loaded["task_policy_factories"],
            "manifest_initial_poses": loaded["task_initial_poses"],
            "inferred_model_name": _infer_manifest_model_name(
                manifest_file, loaded.get("model_name")
            ),
            "manifest_tasks": overlap,
            "generated_manifest_entries": None,
            "selected_checkpoint_path": None,
            "selected_checkpoint_display_path": None,
            "selected_policy_spec": None,
            "per_task_checkpoint_paths": loaded.get("task_checkpoint_paths", {}),
            "per_task_checkpoint_display_paths": loaded.get("task_checkpoint_display_paths", {}),
            "per_task_policy_specs": loaded.get("task_policy_specs", {}),
            "per_task_overrides": loaded.get("task_overrides", {}),
            "source_label": f"清单 {manifest_file.name} ({', '.join(overlap)})",
        }

    multi_task = len(selected_tasks) > 1
    visible_all, scope_label, show_all_rows = _initial_view(selected_tasks)
    displayed = _render_catalog(
        visible_all,
        scope_label,
        show_all_rows=show_all_rows,
        include_manifests=True,
        multi_task_hint=multi_task,
    )

    if multi_task:
        prompt_text = f"{step_prefix}选择策略 / 权重 [编号 / d / /关键词 / m 按任务 / q]: "
    else:
        tid = selected_tasks[0]
        prompt_text = (
            f"{step_prefix}选择 {tid} ({TASKS[tid].name_zh}) 策略 / 权重 "
            "[编号 / d / /关键词 / 路径 / q]: "
        )

    while True:
        raw = input_fn(prompt_text).strip()
        if raw.lower() == "q":
            raise _StartupAborted()
        cleaned = raw.strip("'\"").strip()
        low = cleaned.lower()

        handled, filtered = _handle_filter_command(cleaned, task_scope=selected_tasks)
        if handled:
            if filtered is not None:
                visible_all, scope_label, show_all_rows = filtered
                displayed = _render_catalog(
                    visible_all,
                    scope_label,
                    show_all_rows=show_all_rows,
                    include_manifests=True,
                    multi_task_hint=multi_task,
                )
            continue

        if multi_task and low == "m":
            per_task_factories: dict[str, Callable] = {}
            per_task_ckpts: dict[str, Path] = {}
            per_task_display_ckpts: dict[str, Path] = {}
            per_task_specs: dict[str, str] = {}
            generated_entries: dict[str, dict[str, str]] = {}
            assigned_names: list[str] = []
            skip_hint = "" if require_all_tasks else " / s 跳过"
            for tid in selected_tasks:
                t_vis, t_scope, t_all = _initial_view([tid])
                t_disp = _render_catalog(
                    t_vis,
                    f"{tid} ({TASKS[tid].name_zh}) — {t_scope}",
                    show_all_rows=t_all,
                    include_manifests=False,
                    multi_task_hint=False,
                    indent="    ",
                )
                while True:
                    t_raw = input_fn(
                        f"    - {tid} ({TASKS[tid].name_zh}) 权重 "
                        f"[编号 / d / /关键词 / 路径{skip_hint}]: "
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
                    t_clean = t_raw.strip("'\"").strip()
                    t_handled, t_filt = _handle_filter_command(
                        t_clean, task_scope=[tid], indent="      "
                    )
                    if t_handled:
                        if t_filt is not None:
                            t_vis, t_scope, t_all = t_filt
                            t_disp = _render_catalog(
                                t_vis,
                                f"{tid} ({TASKS[tid].name_zh}) — {t_scope}",
                                show_all_rows=t_all,
                                include_manifests=False,
                                multi_task_hint=False,
                                indent="    ",
                            )
                        continue
                    try:
                        factory, entry_spec, inferred, ckpt_p, disp_p, pol_spec = (
                            _parse_single_source(t_clean, t_disp)
                        )
                        per_task_factories[tid] = factory
                        if ckpt_p is not None:
                            per_task_ckpts[tid] = ckpt_p
                        if disp_p is not None:
                            per_task_display_ckpts[tid] = disp_p
                        if pol_spec is not None:
                            per_task_specs[tid] = pol_spec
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
                "selected_checkpoint_path": None,
                "selected_checkpoint_display_path": None,
                "selected_policy_spec": None,
                "per_task_checkpoint_paths": per_task_ckpts,
                "per_task_checkpoint_display_paths": per_task_display_ckpts,
                "per_task_policy_specs": per_task_specs,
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
            factory, entry_spec, inferred, ckpt_p, disp_p, pol_spec = _parse_single_source(
                cleaned, displayed
            )
            if disp_p is not None and ckpt_p is not None and str(disp_p) != str(ckpt_p):
                src_desc = f"{disp_p} -> {ckpt_p}"
            else:
                src_desc = entry_spec.get("checkpoint") or entry_spec.get("policy") or inferred
            return {
                "default_factory": factory,
                "per_task_factories": {},
                "manifest_initial_poses": {},
                "inferred_model_name": inferred,
                "manifest_tasks": None,
                "generated_manifest_entries": None,
                "selected_checkpoint_path": ckpt_p,
                "selected_checkpoint_display_path": disp_p,
                "selected_policy_spec": pol_spec,
                "per_task_checkpoint_paths": {},
                "per_task_checkpoint_display_paths": {},
                "per_task_policy_specs": {},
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
            print(f"  路径无效: {exc}", flush=True)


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
                f"检测到 {out_root} 中已有 {overlap_count}/{total_planned} 轮同配置记录，"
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
        auto_label = f"夹爪自动检测={auto_retries}" if auto_retries is not None else "默认=0"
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

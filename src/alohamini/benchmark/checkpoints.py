"""Checkpoint discovery, dataset indexing, metadata parsing, and inference override helpers."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from .dataset_metrics import DemoReference

_TASK_DATASET_KEYWORDS: dict[str, tuple[str, ...]] = {
    "T1": ("pickup", "fixh570", "bowl"),
    "T2": ("whiteboard", "wipe"),
    "T3": ("module_to_shape", "tangram"),
    "T4": ("floor_toy", "floor"),
    "T5": ("color_sort", "color155"),
    "T6": ("lift_axis", "mug", "mugrack"),
}


def infer_default_model_name(source: str | Path | None) -> str:
    """Infer a readable short display name from a checkpoint path or module:factory."""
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
    generic = {
        "checkpoint",
        "checkpoint-ema",
        "checkpoints",
        "pretrained_model",
        "ema_pretrained_model",
        "last",
        "latest",
        "best",
    }
    cur = path
    for _ in range(4):
        low = cur.name.lower()
        is_step = bool(re.fullmatch(r"(?:(?:step|checkpoint)[_-]?)?\d+(?:[_-]ema)?", low))
        if low in generic or is_step:
            if cur.parent != cur and cur.parent.name.lower() not in ("runs", ""):
                cur = cur.parent
                continue
        break
    return cur.name or "policy"


def _is_ema_name(name: str) -> bool:
    """Return True if a path component explicitly contains the standalone 'ema' token."""
    return bool(re.search(r"(?:^|[^a-z0-9])ema(?:$|[^a-z0-9])", name.lower()))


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
        base / "checkpoint-ema",
        base / "checkpoints" / "last" / "pretrained_model",
        base / "checkpoints" / "last",
        base / "checkpoints" / "last" / "ema_pretrained_model",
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
            best_std: Path | None = None
            best_std_mtime = -1.0
            best_ema: Path | None = None
            best_ema_mtime = -1.0
            for step_dir in ckpts_dir.iterdir():
                if not step_dir.is_dir():
                    continue
                for cand in (step_dir / "pretrained_model", step_dir):
                    manifest = cand / "policy.json"
                    if manifest.is_file():
                        mtime = manifest.stat().st_mtime
                        if mtime > best_std_mtime:
                            best_std_mtime = mtime
                            best_std = cand.resolve()
                ema_cand = step_dir / "ema_pretrained_model"
                ema_manifest = ema_cand / "policy.json"
                if ema_manifest.is_file():
                    mtime = ema_manifest.stat().st_mtime
                    if mtime > best_ema_mtime:
                        best_ema_mtime = mtime
                        best_ema = ema_cand.resolve()
            if best_std is not None:
                return best_std
            if best_ema is not None:
                return best_ema
    except (OSError, ValueError):
        return None
    return None


def _normalize_dataset_name(raw_ds: object) -> str | None:
    if not isinstance(raw_ds, str) or not raw_ds.strip():
        return None
    parts = [p for p in re.split(r"[/\\]+", raw_ds.strip()) if p]
    if not parts:
        return None
    name = parts[-1]
    if name in (".", ".."):
        return None
    return name


def _extract_checkpoint_step(path: Path) -> str | None:
    """Extract numeric training step (e.g. '000860') from a checkpoint path if present."""
    parts = list(path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        name = parts[idx]
        low = name.lower()
        if re.fullmatch(r"\d+", low) and idx > 0 and parts[idx - 1].lower() == "checkpoints":
            return name
        m = re.fullmatch(r"(?:step|checkpoint)[_-]?(\d+)(?:[_-]ema)?", low)
        if m:
            return m.group(1)
    return None


def _read_checkpoint_meta(ckpt_dir: Path, *, is_ema: bool = False) -> dict:
    """Read lightweight stdlib-only metadata from policy.json (and optional train_config.json)."""
    resolved = ckpt_dir
    try:
        resolved = ckpt_dir.resolve()
    except OSError:
        pass
    meta: dict[str, object] = {
        "kind": None,
        "dataset": None,
        "action_dim": None,
        "n_action_steps": None,
        "chunk_size": None,
        "temporal_ensemble_coeff": None,
        "is_ema": bool(is_ema or _is_ema_name(ckpt_dir.name) or _is_ema_name(resolved.name)),
        "step": _extract_checkpoint_step(resolved) or _extract_checkpoint_step(ckpt_dir),
    }
    try:
        data = json.loads((resolved / "policy.json").read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            return meta
        kind = data.get("kind")
        if isinstance(kind, str) and kind.strip():
            meta["kind"] = kind.strip()
        training = data.get("training") if isinstance(data.get("training"), Mapping) else {}
        if training.get("weights") == "ema":
            meta["is_ema"] = True
        elif training.get("weights") == "standard":
            meta["is_ema"] = False
        if meta["step"] is None:
            raw_step = training.get("step") or data.get("step")
            if isinstance(raw_step, int) and not isinstance(raw_step, bool) and raw_step >= 0:
                meta["step"] = str(raw_step)
        ds_raw = training.get("dataset") or data.get("dataset")
        if not ds_raw:
            tc_path = resolved / "train_config.json"
            if tc_path.is_file():
                try:
                    tc = json.loads(tc_path.read_text(encoding="utf-8"))
                    if isinstance(tc, Mapping):
                        ds_raw = tc.get("dataset")
                except Exception:
                    pass
        if not ds_raw and isinstance(data.get("source_info"), Mapping):
            ds_raw = data["source_info"].get("dataset")
        meta["dataset"] = _normalize_dataset_name(ds_raw)
        cfg = data.get("config") if isinstance(data.get("config"), Mapping) else {}
        out_feats = (
            cfg.get("output_features") if isinstance(cfg.get("output_features"), Mapping) else {}
        )
        act_feat = out_feats.get("action") if isinstance(out_feats.get("action"), Mapping) else {}
        shape = act_feat.get("shape")
        if (
            isinstance(shape, list)
            and shape
            and isinstance(shape[0], int)
            and not isinstance(shape[0], bool)
        ):
            meta["action_dim"] = int(shape[0])
        if cfg.get("n_action_steps") is not None:
            meta["n_action_steps"] = cfg.get("n_action_steps")
        if cfg.get("chunk_size") is not None:
            meta["chunk_size"] = cfg.get("chunk_size")
        if "temporal_ensemble_coeff" in cfg:
            meta["temporal_ensemble_coeff"] = cfg.get("temporal_ensemble_coeff")
    except Exception:
        return meta
    return meta


def _read_checkpoint_kind(ckpt_dir: Path) -> str | None:
    val = _read_checkpoint_meta(ckpt_dir).get("kind")
    return str(val) if isinstance(val, str) else None


def _read_dataset_tasks(dataset_name: str | None, datasets_root: Path) -> list[str]:
    """Best-effort lookup of task prompt vocabulary from a local training dataset."""
    safe_ds = _normalize_dataset_name(dataset_name)
    if not safe_ds:
        return []
    ds_dir = datasets_root / safe_ds
    if not ds_dir.is_dir():
        return []
    tasks_jsonl = ds_dir / "meta" / "tasks.jsonl"
    if tasks_jsonl.is_file():
        found: list[str] = []
        try:
            for line in tasks_jsonl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, Mapping):
                    continue
                t = obj.get("task")
                if isinstance(t, str) and t.strip() and t.strip() not in found:
                    found.append(t.strip())
            if found:
                return found
        except Exception:
            pass
    tasks_pq = ds_dir / "meta" / "tasks.parquet"
    if tasks_pq.is_file():
        try:
            import pyarrow.parquet as pq

            tbl = pq.read_table(tasks_pq).to_pydict()
            for col in ("task", "__index_level_0__"):
                vals = tbl.get(col)
                if isinstance(vals, list):
                    found = []
                    for v in vals:
                        if isinstance(v, str) and v.strip() and v.strip() not in found:
                            found.append(v.strip())
                    if found:
                        return found
        except Exception:
            pass
    return []


def _discover_local_checkpoints(runs_root: Path, *, max_items: int | None = None) -> list[dict]:
    """Discover native checkpoints under workspace runs/, searching standard & EMA independently."""
    if not runs_root.is_dir():
        return []
    runs_resolved = runs_root.resolve()
    discovered: list[dict] = []
    seen_resolved: set[Path] = set()
    try:
        entries = list(runs_root.iterdir())
    except OSError:
        return []

    def _add_candidate(display_cand: Path, *, is_ema: bool = False) -> dict | None:
        manifest = display_cand / "policy.json"
        try:
            if not manifest.is_file():
                return None
            resolved = display_cand.resolve()
            if resolved in seen_resolved:
                return None
            mtime = manifest.stat().st_mtime
        except OSError:
            return None
        seen_resolved.add(resolved)
        try:
            rel_label = str(display_cand.relative_to(runs_root))
        except ValueError:
            try:
                rel_label = str(resolved.relative_to(runs_resolved))
            except ValueError:
                rel_label = str(resolved)
        meta = _read_checkpoint_meta(
            display_cand, is_ema=(is_ema or _is_ema_name(display_cand.name))
        )
        item = {
            "path": resolved,
            "display_path": display_cand,
            "label": rel_label,
            "mtime": mtime,
            **meta,
        }
        discovered.append(item)
        return item

    def _newest_valid(candidates: Sequence[Path]) -> Path | None:
        best: Path | None = None
        best_mtime = -1.0
        for cand in candidates:
            manifest = cand / "policy.json"
            try:
                if manifest.is_file():
                    mtime = manifest.stat().st_mtime
                    if mtime > best_mtime:
                        best_mtime = mtime
                        best = cand
            except OSError:
                continue
        return best

    for run_dir in entries:
        if not run_dir.is_dir():
            continue
        # 1) Primary top-level symlinks/directories + explicit checkpoint-* exports
        primary_candidates: list[tuple[Path, bool]] = [
            (run_dir / "checkpoint", False),
            (run_dir / "checkpoint-ema", True),
            (run_dir, False),
        ]
        try:
            for child in sorted(run_dir.iterdir()):
                if (
                    child.is_dir()
                    and child.name.startswith("checkpoint-")
                    and child.name != "checkpoint-ema"
                ):
                    primary_candidates.append((child, _is_ema_name(child.name)))
        except OSError:
            pass

        found_standard = False
        found_ema = False
        for cand, ema_flag in primary_candidates:
            added = _add_candidate(cand, is_ema=ema_flag)
            if added is not None:
                if added.get("is_ema"):
                    found_ema = True
                else:
                    found_standard = True

        # 2) Independently fall back to checkpoints/<step>/ for missing standard or EMA exports
        ckpts_dir = run_dir / "checkpoints"
        if not (found_standard and found_ema) and ckpts_dir.is_dir():
            step_dirs: list[Path] = []
            try:
                step_dirs = [p for p in ckpts_dir.iterdir() if p.is_dir()]
            except OSError:
                step_dirs = []

            if not found_standard or not found_ema:
                std_cands: list[Path] = [ckpts_dir / "last" / "pretrained_model"]
                ema_cands: list[Path] = [ckpts_dir / "last" / "ema_pretrained_model"]
                flat_dirs = [ckpts_dir / "last", *step_dirs]
                for step_dir in step_dirs:
                    std_cands.append(step_dir / "pretrained_model")
                    ema_cands.append(step_dir / "ema_pretrained_model")
                for flat_dir in flat_dirs:
                    if not (flat_dir / "policy.json").is_file():
                        continue
                    is_flat_ema = _is_ema_name(flat_dir.name) or bool(
                        _read_checkpoint_meta(flat_dir).get("is_ema")
                    )
                    if is_flat_ema:
                        ema_cands.append(flat_dir)
                    else:
                        std_cands.append(flat_dir)

                if not found_standard:
                    best_std = _newest_valid(std_cands)
                    if best_std is not None:
                        _add_candidate(best_std, is_ema=False)

                if not found_ema:
                    best_ema = _newest_valid(ema_cands)
                    if best_ema is not None:
                        _add_candidate(best_ema, is_ema=True)

    discovered.sort(key=lambda item: item["mtime"], reverse=True)
    return discovered[:max_items] if max_items is not None else discovered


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
        if any((w in joined if "_" in w else w in tokens) for w in words):
            matches.append(tid)
    return matches[0] if len(matches) == 1 else None


def _format_ckpt_tag(item: Mapping[str, object]) -> str:
    parts: list[str] = []
    kind = item.get("kind")
    if isinstance(kind, str) and kind:
        parts.append(kind)
    if item.get("is_ema"):
        parts.append("EMA")
    ds = item.get("dataset")
    if isinstance(ds, str) and ds:
        parts.append(ds)
    adim = item.get("action_dim")
    if isinstance(adim, int) and adim > 0:
        parts.append(f"{adim}D")
    step = item.get("step")
    if isinstance(step, str) and step:
        parts.append(f"step{step}")
    return f"  [{' | '.join(parts)}]" if parts else ""


def _filter_checkpoints_for_tasks(
    ckpts: Sequence[dict],
    task_ids: Sequence[str],
    refs: Mapping[str, DemoReference] | None = None,
) -> list[dict]:
    """Rank and filter checkpoints whose dataset or run name matches the selected task(s)."""
    exact_datasets: set[str] = set()
    keywords: set[str] = set()
    for tid in task_ids:
        if refs and tid in refs and refs[tid].dataset_name:
            exact_datasets.add(refs[tid].dataset_name.lower())
        keywords.update(_TASK_DATASET_KEYWORDS.get(tid, ()))
    scored: list[tuple[int, float, dict]] = []
    for item in ckpts:
        ds_low = str(item.get("dataset") or "").lower()
        lbl_low = str(item.get("label") or "").lower()
        score = 0
        if ds_low and ds_low in exact_datasets:
            score = 2
        elif any(kw in ds_low for kw in keywords if ds_low) or any(
            kw in lbl_low for kw in keywords
        ):
            score = 1
        if score > 0:
            scored.append((score, float(item.get("mtime") or 0.0), item))
    scored.sort(key=lambda tup: (tup[0], tup[1]), reverse=True)
    return [tup[2] for tup in scored]


def _group_datasets(ckpts: Sequence[dict]) -> list[tuple[str, list[dict]]]:
    groups: dict[str, list[dict]] = {}
    for item in ckpts:
        ds = str(item.get("dataset") or "(未记录数据集)")
        groups.setdefault(ds, []).append(item)
    return sorted(
        groups.items(),
        key=lambda kv: (-len(kv[1]), -max(float(x.get("mtime") or 0.0) for x in kv[1])),
    )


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


def _format_inference_summary(
    ckpt_meta: Mapping[str, object] | None,
    overrides: Mapping[str, object] | None,
    execution_summary: Mapping[str, object] | None,
) -> str:
    """Render a concise one-line summary of effective inference/deployment parameters."""
    ov = overrides or {}
    meta = ckpt_meta or {}
    n_act = ov.get("n_action_steps", meta.get("n_action_steps"))
    chunk = meta.get("chunk_size")
    te = (
        ov["temporal_ensemble_coeff"]
        if "temporal_ensemble_coeff" in ov
        else meta.get("temporal_ensemble_coeff")
    )
    parts: list[str] = []
    if n_act is not None:
        chunk_txt = f"/{chunk}" if chunk is not None else ""
        parts.append(f"n_action_steps={n_act}{chunk_txt}")
    elif chunk is not None:
        parts.append(f"chunk_size={chunk}")
    if te is not None or "temporal_ensemble_coeff" in ov:
        parts.append(f"te={'none' if te is None else te}")
    if execution_summary:
        exec_type = execution_summary.get("type")
        cont = execution_summary.get("continuity")
        if exec_type or cont:
            parts.append(f"exec={exec_type or 'sync'}/{cont or 'none'}")
        replan = execution_summary.get("replan_interval_s")
        if replan is not None:
            parts.append(f"replan={replan:g}s")
        if execution_summary.get("tcp_tracking"):
            parts.append("tcp_tracking")
        qplanner = execution_summary.get("qplanner")
        if isinstance(qplanner, Mapping) and qplanner.get("path"):
            parts.append(f"qplanner={Path(str(qplanner['path'])).name}")
    fixed_dims = ov.get("fixed_dimensions")
    if fixed_dims:
        parts.append(f"fixed={','.join(str(x) for x in fixed_dims)}")
    fixed_cur = ov.get("fixed_current")
    if fixed_cur:
        parts.append(f"fixed_current={','.join(str(x) for x in fixed_cur)}")
    return " | ".join(parts) if parts else "默认权重配置"


def _parse_inference_override_input(raw: str, *, robot_model: str) -> dict[str, object]:
    """Parse concise inline key=value inference overrides entered in plan edit mode."""
    from alohamini.fixed import dimensions

    valid_groups = {"arm_left", "arm_right", "base", "lift_axis"}
    valid_dims = set(dimensions(["arm_left", "arm_right", "base", "lift_axis"], robot_model))
    valid_targets = valid_groups | valid_dims

    parsed: dict[str, object] = {}
    for token in raw.split():
        if "=" not in token:
            raise ValueError(
                f"无法解析 {token!r}，请用 key=value 格式"
                "（如 n_action_steps=20 te=none fixed=base fixed_current=arm_right）"
            )
        k_raw, v_raw = token.split("=", 1)
        key = k_raw.strip().lower()
        val = v_raw.strip()
        if key in ("n_action_steps", "steps", "n_act"):
            num = int(val)
            if num < 1:
                raise ValueError("n_action_steps 必须 >= 1")
            parsed["n_action_steps"] = num
        elif key in ("te", "temporal_ensemble_coeff", "ensemble"):
            parsed["temporal_ensemble_coeff"] = _coerce_ensemble_coeff(val)
        elif key in ("fixed", "fixed_dimensions"):
            if val.lower() in ("none", "clear", "-"):
                parsed["fixed_dimensions"] = None
                parsed["fixed_dataset"] = None
            else:
                items = [x.strip() for x in val.split(",") if x.strip()]
                if not items:
                    raise ValueError("fixed_dimensions 不能为空（清空请填 fixed=none）")
                bad = [x for x in items if x not in valid_targets]
                if bad:
                    raise ValueError(f"未知 fixed 维度/关节组: {', '.join(bad)}")
                parsed["fixed_dimensions"] = items
        elif key == "fixed_current":
            if val.lower() in ("none", "clear", "-"):
                parsed["fixed_current"] = None
            else:
                items = [x.strip() for x in val.split(",") if x.strip()]
                if not items:
                    raise ValueError("fixed_current 不能为空（清空请填 fixed_current=none）")
                bad = [x for x in items if x not in valid_targets]
                if bad:
                    raise ValueError(f"未知 fixed_current 维度/关节组: {', '.join(bad)}")
                parsed["fixed_current"] = items
        else:
            raise ValueError(
                f"不支持的参数 {k_raw!r}；可用: n_action_steps、te、fixed、fixed_current"
            )
    return parsed

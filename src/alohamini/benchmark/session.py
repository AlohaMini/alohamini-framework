"""Evaluation identity, resume keys, schedule generation, and JSONL record helpers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .checkpoints import (
    _extract_checkpoint_step,
    _format_inference_summary,
    _is_ema_name,
    _read_checkpoint_meta,
)
from .scoring import EpisodeScore
from .suite import BenchmarkCard

_CONFIG_IDENTITY_KEYS = (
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


def _sanitize_slug(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", name.strip()).strip("._")
    return cleaned or "policy"


def _json_safe(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _normalize_inference_config(
    ckpt_meta: Mapping[str, object] | None,
    overrides: Mapping[str, object] | None,
    execution_summary: Mapping[str, object] | None,
) -> dict[str, object]:
    """Produce a canonical dict of effective inference parameters affecting policy outputs."""
    meta = ckpt_meta or {}
    ov = overrides or {}
    cfg: dict[str, object] = {}

    if "n_action_steps" in ov and ov["n_action_steps"] is not None:
        cfg["n_action_steps"] = int(ov["n_action_steps"])
    elif meta.get("n_action_steps") is not None:
        cfg["n_action_steps"] = int(meta["n_action_steps"])

    if "temporal_ensemble_coeff" in ov:
        raw_te = ov["temporal_ensemble_coeff"]
        te_val = meta.get("temporal_ensemble_coeff") if raw_te == "checkpoint" else raw_te
    else:
        te_val = meta.get("temporal_ensemble_coeff")
    if te_val is not None:
        cfg["temporal_ensemble_coeff"] = float(te_val)

    for key in _CONFIG_IDENTITY_KEYS:
        if key in ("n_action_steps", "temporal_ensemble_coeff"):
            continue
        val = ov.get(key)
        if val is None:
            continue
        if key in ("fixed_dimensions", "fixed_current") and isinstance(val, (list, tuple)):
            cfg[key] = sorted({str(x) for x in val})
        elif key in ("time_scale", "language_replan_interval_s") and isinstance(val, (int, float)):
            cfg[key] = float(val)
        else:
            cfg[key] = _json_safe(val)

    if execution_summary:
        exec_norm: dict[str, object] = {}
        exec_type = str(execution_summary.get("type") or "sync")
        cont = str(execution_summary.get("continuity") or "none")
        if exec_type != "sync" or cont != "none":
            exec_norm["type"] = exec_type
            exec_norm["continuity"] = cont
        replan = execution_summary.get("replan_interval_s")
        if replan is not None:
            exec_norm["replan_interval_s"] = float(replan)
        lead = execution_summary.get("prediction_lead_s")
        if lead is not None and float(lead) != 0.1:
            exec_norm["prediction_lead_s"] = float(lead)
        max_age = execution_summary.get("max_prediction_age_s")
        if max_age is not None and float(max_age) != 5.0:
            exec_norm["max_prediction_age_s"] = float(max_age)
        tcp_track = execution_summary.get("tcp_tracking")
        if tcp_track is not None:
            exec_norm["tcp_tracking"] = _json_safe(tcp_track)
        if exec_norm:
            cfg["execution"] = exec_norm
        qplanner = execution_summary.get("qplanner")
        if qplanner:
            cfg["qplanner"] = _json_safe(qplanner)
    return cfg


@dataclass(frozen=True)
class EvalIdentity:
    """Distinct evaluation identity separating display name from weights + inference config."""

    eval_id: str | None
    weight_variant: str | None
    checkpoint_step: str | None
    checkpoint_path: str | None
    inference_summary: str | None
    dir_suffix: str
    effective_config: dict[str, object]


def compute_eval_identity(
    *,
    checkpoint_path: str | Path | None = None,
    display_path: str | Path | None = None,
    policy_spec: str | None = None,
    overrides: Mapping[str, object] | None = None,
    execution_summary: Mapping[str, object] | None = None,
) -> EvalIdentity:
    """Compute a deterministic evaluation identity from checkpoint version, EMA, and config."""
    ckpt_p = Path(checkpoint_path).expanduser() if checkpoint_path is not None else None
    disp_p = Path(display_path).expanduser() if display_path is not None else ckpt_p
    resolved: Path | None = None
    ckpt_meta: dict[str, object] | None = None
    weight_variant: str | None = None
    checkpoint_step: str | None = None
    ckpt_digest: str | None = None
    explicit_step_in_input = False

    if ckpt_p is not None:
        try:
            resolved = ckpt_p.resolve()
        except OSError:
            resolved = ckpt_p
        explicit_step_in_input = disp_p is not None and _extract_checkpoint_step(disp_p) is not None
        manifest = resolved / "policy.json"
        ema_name_hit = (
            _is_ema_name(ckpt_p.name)
            or _is_ema_name(resolved.name)
            or (disp_p is not None and _is_ema_name(disp_p.name))
        )
        if manifest.is_file():
            ckpt_meta = _read_checkpoint_meta(resolved, is_ema=ema_name_hit)
            weight_variant = "ema" if ckpt_meta.get("is_ema") else "standard"
            step_val = ckpt_meta.get("step")
            checkpoint_step = str(step_val) if isinstance(step_val, str) and step_val else None
            hasher = hashlib.sha256()
            hasher.update(str(resolved).encode("utf-8"))
            try:
                hasher.update(manifest.read_bytes())
            except OSError:
                pass
            ckpt_digest = hasher.hexdigest()[:12]
        else:
            weight_variant = "ema" if ema_name_hit else "standard"
            checkpoint_step = _extract_checkpoint_step(resolved) or (
                _extract_checkpoint_step(disp_p) if disp_p is not None else None
            )
            ckpt_digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]

    effective_cfg = _normalize_inference_config(ckpt_meta, overrides, execution_summary)

    # Pure anonymous programmatic callables without checkpoint/spec/config stay legacy-compatible.
    if resolved is None and not policy_spec and not effective_cfg:
        return EvalIdentity(
            eval_id=None,
            weight_variant=None,
            checkpoint_step=None,
            checkpoint_path=None,
            inference_summary=None,
            dir_suffix="",
            effective_config={},
        )

    infer_summary = _format_inference_summary(ckpt_meta, overrides, execution_summary)
    payload = {
        "checkpoint": str(resolved) if resolved is not None else None,
        "ckpt_digest": ckpt_digest,
        "policy_spec": policy_spec,
        "weight_variant": weight_variant,
        "checkpoint_step": checkpoint_step,
        "inference_config": effective_cfg,
    }
    fp = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:10]
    parts = [weight_variant or "policy"]
    if checkpoint_step:
        parts.append(f"step{checkpoint_step}")
    parts.append(fp)
    eval_id = "-".join(parts)

    suffix_parts: list[str] = []
    if weight_variant == "ema":
        suffix_parts.append("ema")
    if explicit_step_in_input and checkpoint_step:
        suffix_parts.append(f"step{checkpoint_step}")
    dir_suffix = "_".join(suffix_parts)

    return EvalIdentity(
        eval_id=eval_id,
        weight_variant=weight_variant,
        checkpoint_step=checkpoint_step,
        checkpoint_path=str(resolved) if resolved is not None else None,
        inference_summary=infer_summary,
        dir_suffix=dir_suffix,
        effective_config=effective_cfg,
    )


def default_output_dir_slug(
    model_name: str,
    task_identities: Mapping[str, EvalIdentity],
) -> str:
    """Build default bench_<slug> folder name isolating EMA and explicit checkpoint steps."""
    base = _sanitize_slug(model_name)
    suffixes: list[str] = []
    for ident in task_identities.values():
        sfx = ident.dir_suffix
        if not sfx:
            continue
        if sfx == "ema" and _is_ema_name(base):
            continue
        if sfx not in suffixes:
            suffixes.append(sfx)
    if not suffixes:
        return f"bench_{base}"
    if len(suffixes) == 1:
        return f"bench_{base}_{suffixes[0]}"
    combined = hashlib.sha256("|".join(sorted(suffixes)).encode("utf-8")).hexdigest()[:6]
    return f"bench_{base}_mix_{combined}"


def _build_schedule(
    selected_cards: Sequence[BenchmarkCard], *, repeats: int, order: str
) -> list[tuple[BenchmarkCard, int]]:
    if order not in ("card", "round"):
        raise ValueError(f"--benchmark-order must be 'card' or 'round', got {order!r}")
    if order == "card":
        return [(card, round_idx) for card in selected_cards for round_idx in range(1, repeats + 1)]
    return [(card, round_idx) for round_idx in range(1, repeats + 1) for card in selected_cards]


def _record_key(rec: EpisodeScore) -> tuple[str, str, int, str]:
    return (rec.model_name, rec.eval_id or "", rec.round_index, rec.card_id)


def _upsert_record(records: list[EpisodeScore], new_rec: EpisodeScore) -> list[EpisodeScore]:
    """Upsert matching (model_name, eval_id, round_index, card_id) without clobbering variants."""
    key = _record_key(new_rec)
    updated: list[EpisodeScore] = []
    replaced = False
    for rec in records:
        if _record_key(rec) == key:
            updated.append(new_rec)
            replaced = True
        else:
            updated.append(rec)
    if not replaced:
        updated.append(new_rec)
    return updated


def _pending_key(entry: Mapping) -> tuple[str, str, int, str]:
    return (
        str(entry.get("model_name", "")),
        str(entry.get("eval_id") or ""),
        int(entry.get("round_index", 1)),
        str(entry.get("card_id", "")),
    )


def _upsert_pending(pending: list[dict], new_item: dict) -> list[dict]:
    """Upsert pending annotation keyed by (model_name, eval_id, round_index, card_id)."""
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

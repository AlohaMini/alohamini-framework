"""Dominance-safe S0-S4 continuous efficiency scoring and multi-round aggregation."""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .suite import BENCHMARK2PRO_CARDS, TASKS, BenchmarkCard, TaskSpec, get_task

VALID_STAGES = ("S0", "S1", "S2", "S3", "S4")
STAGE_BASE_POINTS: dict[str, float] = {
    "S0": 0.0,
    "S1": 10.0,
    "S2": 25.0,
    "S3": 50.0,
    "S4": 55.0,
}

WHITEBOARD_SUCCESS_THRESHOLD = 0.85
TASK_VIOLATION_CAP = 35.0
TASK_VIOLATION_PENALTY = 20.0

VIOLATION_LEVELS: dict[str, dict[str, str]] = {
    "level_0": {
        "name_zh": "0 级：正常轻触（不扣分）",
        "name_en": "Level 0: Normal Incidental Contact (no penalty)",
        "criteria": (
            "机械臂或夹爪与桌面、篮沿、插槽口或相邻物体发生轻微擦碰，但未造成非目标物位移 >=5 cm、"
            "未碰倒道具、未改变终态正确性，且未触发舵机堵转/急停。"
        ),
        "scoring_effect": "不扣分，按正常进度与效率公式计分。",
    },
    "level_1": {
        "name_zh": "1 级：任务违约（v_dist >= 1，SR=0 且硬封顶 35 分）",
        "name_en": "Level 1: Task Violation (v_dist >= 1, SR=0, cap 35)",
        "criteria": (
            "未危及硬件安全但违反任务约束：抓起或拨动非目标干扰物位移 >=5 cm；终态放错篮子/插槽"
            "（回合中途放错后自行纠错成功不计违约）；碰倒杯架、白板或收纳盒；或碰脱预放七巧板且未复原。"
        ),
        "scoring_effect": "SR = 0；Score = min(35, max(0, P_fail - 20 * v_dist))。",
    },
    "level_2": {
        "name_zh": "2 级：安全事故（v_safe >= 1，立即停机且记 0 分）",
        "name_en": "Level 2: Safety Accident (v_safe >= 1, immediate stop, 0 pts)",
        "criteria": (
            "高速/高力矩撞击桌体、立柱或白板；触发 Host 关节堵转/过载保护或掉电；"
            "越出物理工作区边界；"
            "物体被猛甩飞出工位；或操作员必须拍下急停以避免损坏设备。"
        ),
        "scoring_effect": "立即终止回合；SR = 0，Score = 0，Prog% = 0%。",
    },
}


@dataclass(frozen=True)
class EpisodeOutcome:
    card_id: str
    task_id: str
    tier: str
    model_name: str
    stage: str
    t_actual_s: float
    round_index: int = 1
    safety_violation: int = 0
    task_violations: int = 0
    l_actual: float | None = None
    l_demo: float | None = None
    completed_items: int | None = None
    total_items: int = 1
    clearance_ratio: float | None = None
    retries: int = 0
    effective_fps: float | None = None
    p95_inference_ms: float | None = None
    joint_hold_events: int = 0
    frame_count: int | None = None
    frame_duration_s: float | None = None
    timing_source: str = "wall_clock"
    grasp_attempts: int | None = None
    episode_index: int | None = None
    dataset_root: str | None = None
    source: str = "real"
    notes: str = ""
    eval_id: str | None = None
    checkpoint_path: str | None = None
    weight_variant: str | None = None
    checkpoint_step: str | None = None
    inference_summary: str | None = None


@dataclass(frozen=True)
class EpisodeScore:
    card_id: str
    task_id: str
    tier: str
    model_name: str
    round_index: int
    stage: str
    sr: int
    score: float
    progress_pct: float
    outcome_class: str
    p_fail: float | None
    e_time: float
    e_path: float | None
    t_actual_s: float
    t_demo_s: float
    h_max_s: float
    l_actual: float | None
    l_demo: float | None
    safety_violation: int
    task_violations: int
    completed_items: int | None
    total_items: int
    clearance_ratio: float | None
    retries: int
    effective_fps: float | None
    p95_inference_ms: float | None
    joint_hold_events: int
    episode_index: int | None
    dataset_root: str | None
    source: str
    notes: str
    frame_count: int | None = None
    frame_duration_s: float | None = None
    timing_source: str = "unknown"
    grasp_attempts: int | None = None
    eval_id: str | None = None
    checkpoint_path: str | None = None
    weight_variant: str | None = None
    checkpoint_step: str | None = None
    inference_summary: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> EpisodeScore:
        allowed = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in data.items() if k in allowed})


def _finite_nonneg(value: float, name: str) -> float:
    f = float(value)
    if not math.isfinite(f) or f < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return f


def score_episode(
    outcome: EpisodeOutcome,
    *,
    card: BenchmarkCard | None = None,
    task_spec: TaskSpec | None = None,
) -> EpisodeScore:
    """Compute dominance-safe SR, Score (0-100), Prog%, E_time, and E_path for one episode."""
    stage = outcome.stage.upper().strip()
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid stage {outcome.stage!r}; expected one of {VALID_STAGES}")
    spec = task_spec if task_spec is not None else get_task(outcome.task_id)
    t_demo = float(card.t_demo_s if card is not None else spec.t_demo_s)
    h_max = float(card.h_max_s if card is not None else spec.h_max_s)
    if not (0 < t_demo < h_max):
        raise ValueError(f"Expected 0 < t_demo ({t_demo}) < h_max ({h_max})")

    t_actual = _finite_nonneg(outcome.t_actual_s, "t_actual_s")
    safety = int(outcome.safety_violation)
    v_dist = int(outcome.task_violations)
    if safety < 0 or v_dist < 0:
        raise ValueError("Violation counts must be non-negative integers")
    total_items = max(1, int(outcome.total_items))
    completed = outcome.completed_items
    if completed is not None and (completed < 0 or completed > total_items):
        raise ValueError(
            f"completed_items ({completed}) must be within [0, total_items={total_items}]"
        )
    clearance = outcome.clearance_ratio
    if clearance is not None:
        clearance = float(clearance)
        if not math.isfinite(clearance) or not (0.0 <= clearance <= 1.0):
            raise ValueError(f"clearance_ratio must be in [0, 1], got {outcome.clearance_ratio!r}")

    shared = {
        "card_id": outcome.card_id,
        "task_id": outcome.task_id,
        "tier": outcome.tier,
        "model_name": outcome.model_name,
        "round_index": int(outcome.round_index),
        "t_actual_s": t_actual,
        "t_demo_s": t_demo,
        "h_max_s": h_max,
        "l_actual": outcome.l_actual,
        "l_demo": outcome.l_demo,
        "total_items": total_items,
        "clearance_ratio": clearance,
        "retries": int(outcome.retries),
        "effective_fps": outcome.effective_fps,
        "p95_inference_ms": outcome.p95_inference_ms,
        "joint_hold_events": int(outcome.joint_hold_events),
        "frame_count": outcome.frame_count,
        "frame_duration_s": outcome.frame_duration_s,
        "timing_source": outcome.timing_source,
        "grasp_attempts": outcome.grasp_attempts,
        "episode_index": outcome.episode_index,
        "dataset_root": outcome.dataset_root,
        "source": outcome.source,
        "notes": outcome.notes,
        "eval_id": outcome.eval_id,
        "checkpoint_path": outcome.checkpoint_path,
        "weight_variant": outcome.weight_variant,
        "checkpoint_step": outcome.checkpoint_step,
        "inference_summary": outcome.inference_summary,
    }

    # Level 2: Safety accident -> immediate stop, 0 score, 0% progress, SR=0.
    if safety > 0:
        return EpisodeScore(
            **shared,
            stage=stage,
            sr=0,
            score=0.0,
            progress_pct=0.0,
            outcome_class="safety_violation",
            p_fail=0.0,
            e_time=0.0,
            e_path=None,
            safety_violation=safety,
            task_violations=v_dist,
            completed_items=completed,
        )

    # Objective whiteboard CV gate: if clearance is supplied on T2 (S2+), CV decides S4 vs partial.
    effective_stage = stage
    if outcome.task_id == "T2" and clearance is not None and stage in ("S2", "S3", "S4"):
        if clearance >= WHITEBOARD_SUCCESS_THRESHOLD:
            effective_stage = "S4"
        elif stage == "S4":
            effective_stage = "S3"

    # Clean success: SR=1, Score in [70, 100], Prog%=100%.
    if v_dist == 0 and effective_stage == "S4":
        e_time = max(0.0, min(1.0, (h_max - t_actual) / (h_max - t_demo)))
        if (
            outcome.l_demo is not None
            and outcome.l_actual is not None
            and math.isfinite(outcome.l_demo)
            and math.isfinite(outcome.l_actual)
            and outcome.l_demo > 0
            and outcome.l_actual > 0
        ):
            e_path = min(1.0, float(outcome.l_demo) / max(float(outcome.l_actual), 1e-6))
            raw_score = 70.0 + 20.0 * e_time + 10.0 * e_path
        else:
            e_path = None
            raw_score = 70.0 + 20.0 * e_time
        score_val = round(raw_score, 1)
        return EpisodeScore(
            **shared,
            stage=effective_stage,
            sr=1,
            score=score_val,
            progress_pct=100.0,
            outcome_class="clean_success",
            p_fail=None,
            e_time=round(e_time, 4),
            e_path=None if e_path is None else round(e_path, 4),
            safety_violation=0,
            task_violations=0,
            completed_items=total_items if completed is None else completed,
        )

    # Clean failure or Level-1 task violation: compute pre-penalty P_fail in [0, 55].
    if outcome.task_id == "T2" and clearance is not None and effective_stage in ("S2", "S3", "S4"):
        p_fail = max(25.0, min(55.0, 60.0 * clearance))
    elif total_items > 1 and completed is not None and effective_stage in ("S2", "S3", "S4"):
        p_fail = min(55.0, 25.0 + 30.0 * (completed / total_items))
    else:
        p_fail = STAGE_BASE_POINTS[effective_stage]

    if v_dist > 0:
        score_val = round(
            min(TASK_VIOLATION_CAP, max(0.0, p_fail - TASK_VIOLATION_PENALTY * v_dist)), 1
        )
        outcome_class = "task_violation"
    else:
        score_val = round(p_fail, 1)
        outcome_class = "clean_failure"

    return EpisodeScore(
        **shared,
        stage=effective_stage,
        sr=0,
        score=score_val,
        progress_pct=score_val,
        outcome_class=outcome_class,
        p_fail=round(p_fail, 2),
        e_time=0.0,
        e_path=None,
        safety_violation=0,
        task_violations=v_dist,
        completed_items=completed,
    )


def parse_operator_tag(
    text: str,
    *,
    default_total_items: int = 1,
    auto_clearance: float | None = None,
    auto_retries: int | None = None,
) -> dict:
    """Parse concise operator input such as 's4', 's3 v=1', 's2 k=2/3 r=1', 'x' (safety)."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Empty operator judgment; enter S0-S4 (optional v=, k=, c=, r=) or x")
    tokens = cleaned.split()
    stage: str | None = None
    safety = 0
    v_dist = 0
    completed: int | None = None
    total_items = max(1, int(default_total_items))
    clearance = auto_clearance
    retries = int(auto_retries) if auto_retries is not None else 0
    notes_parts: list[str] = []

    for token in tokens:
        low = token.lower()
        if low in ("x", "safety", "estop", "e-stop"):
            safety = 1
            stage = stage or "S0"
            continue
        if re.fullmatch(r"s[0-4]", low):
            stage = low.upper()
            continue
        if "=" in token:
            key, _, val = token.partition("=")
            key = key.lower()
            if key in ("v", "v_dist", "viol"):
                v_dist = int(val)
            elif key in ("x", "v_safe", "safety"):
                safety = int(val)
            elif key in ("k", "done", "completed"):
                if "/" in val:
                    k_s, tot_s = val.split("/", 1)
                    completed = int(k_s)
                    total_items = int(tot_s)
                else:
                    completed = int(val)
            elif key in ("c", "clear", "clearance"):
                c_val = float(val)
                clearance = c_val / 100.0 if c_val > 1.0 else c_val
            elif key in ("r", "retry", "retries"):
                retries = int(val)
            else:
                notes_parts.append(token)
            continue
        notes_parts.append(token)

    if stage is None:
        if auto_clearance is not None:
            stage = "S4" if auto_clearance >= WHITEBOARD_SUCCESS_THRESHOLD else "S2"
        else:
            raise ValueError(f"Missing stage S0-S4 or 'x' in operator tag: {text!r}")
    if safety < 0 or v_dist < 0 or retries < 0:
        raise ValueError("Violation and retry counts must be non-negative integers")
    if total_items < 1:
        raise ValueError(f"total_items must be >= 1, got {total_items}")
    if completed is not None and not (0 <= completed <= total_items):
        raise ValueError(f"completed_items ({completed}) must be within [0, {total_items}]")
    if clearance is not None and (not math.isfinite(clearance) or not (0.0 <= clearance <= 1.0)):
        raise ValueError(f"clearance_ratio must be in [0, 1], got {clearance!r}")
    return {
        "stage": stage,
        "safety_violation": safety,
        "task_violations": v_dist,
        "completed_items": completed,
        "total_items": total_items,
        "clearance_ratio": clearance,
        "retries": retries,
        "notes": " ".join(notes_parts),
    }


def _wilson_ci95(successes: int, total: int) -> tuple[float | None, float | None]:
    """Compute exact 95% Wilson binomial confidence interval in percentage points [0, 100]."""
    if total <= 0:
        return None, None
    z = 1.959963984540054
    z2 = z * z
    p = successes / total
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    return round(lo, 1), round(hi, 1)


def _mean_sd(values: Sequence[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean_v = float(statistics.fmean(values))
    if len(values) < 2:
        return round(mean_v, 2), None
    return round(mean_v, 2), round(float(statistics.stdev(values)), 2)


def _summarize_slice(records: Sequence[EpisodeScore]) -> dict:
    if not records:
        return {
            "n": 0,
            "sr_pct": None,
            "sr_ci95_low": None,
            "sr_ci95_high": None,
            "score_mean": None,
            "prog_pct": None,
            "eph": None,
            "rounds": 0,
            "sr_round_mean": None,
            "sr_round_sd": None,
            "score_round_mean": None,
            "score_round_sd": None,
        }
    n = len(records)
    succ = sum(r.sr for r in records)
    sr_pct = round(100.0 * succ / n, 1)
    ci_lo, ci_hi = _wilson_ci95(succ, n)
    score_mean = round(statistics.fmean(r.score for r in records), 1)
    prog_pct = round(statistics.fmean(r.progress_pct for r in records), 1)
    total_time = sum(r.t_actual_s for r in records)
    eph = round(3600.0 * succ / total_time, 1) if total_time > 0 else None

    by_round: dict[int, list[EpisodeScore]] = defaultdict(list)
    for rec in records:
        by_round[rec.round_index].append(rec)
    round_srs = [100.0 * sum(r.sr for r in grp) / len(grp) for grp in by_round.values()]
    round_scores = [statistics.fmean(r.score for r in grp) for grp in by_round.values()]
    sr_rm, sr_rsd = _mean_sd(round_srs)
    sc_rm, sc_rsd = _mean_sd(round_scores)
    return {
        "n": n,
        "sr_pct": sr_pct,
        "sr_ci95_low": ci_lo,
        "sr_ci95_high": ci_hi,
        "score_mean": score_mean,
        "prog_pct": prog_pct,
        "eph": eph,
        "rounds": len(by_round),
        "sr_round_mean": sr_rm,
        "sr_round_sd": sr_rsd,
        "score_round_mean": sc_rm,
        "score_round_sd": sc_rsd,
    }


def disambiguate_model_labels(records: Sequence[EpisodeScore]) -> dict[tuple[str, str], str]:
    """Map (model_name, eval_id or '') -> globally unique display label per logical group.

    - Multi-task runs for one model (e.g. T1 ckpt + T3 ckpt under 'ACT') have at most one
      eval_id per task_id, so they remain grouped cleanly under one logical group 'ACT'.
    - Conflicting runs on the SAME (model_name, task_id) (e.g. normal vs EMA, step 400 vs 860,
      or n_action_steps=8 vs 20) become distinct logical groups.
    - Enforces a global 1-to-1 bijection between distinct logical groups and display labels so
      auto-generated labels (e.g. 'Jam [EMA]') can NEVER collide with a user-entered model of
      the same name.
    """
    import hashlib

    task_evals: dict[tuple[str, str], set[str]] = defaultdict(set)
    model_evals: dict[str, set[str]] = defaultdict(set)
    sample_by_key: dict[tuple[str, str], EpisodeScore] = {}
    for rec in records:
        eid = rec.eval_id or ""
        task_evals[(rec.model_name, rec.task_id)].add(eid)
        model_evals[rec.model_name].add(eid)
        sample_by_key.setdefault((rec.model_name, eid), rec)

    conflicted_models = {m_name for (m_name, _tid), eids in task_evals.items() if len(eids) > 1}

    # Build canonical logical group key -> member (model_name, eid) pairs + initial display label.
    group_members: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    group_raw_label: dict[tuple[str, str], str] = {}
    for m_name, eids in model_evals.items():
        if m_name not in conflicted_models:
            gkey = (m_name, "")
            for eid in sorted(eids):
                group_members[gkey].append((m_name, eid))
            group_raw_label[gkey] = m_name
            continue
        # Build readable disambiguation tags from fields that actually differ.
        samples = {eid: sample_by_key[(m_name, eid)] for eid in eids}
        variants = {s.weight_variant for s in samples.values()}
        steps = {s.checkpoint_step for s in samples.values()}
        infers = {s.inference_summary for s in samples.values()}
        for eid, s in samples.items():
            parts: list[str] = []
            if len(variants) > 1 and s.weight_variant:
                parts.append("EMA" if s.weight_variant == "ema" else s.weight_variant)
            if len(steps) > 1 and s.checkpoint_step:
                parts.append(f"step{s.checkpoint_step}")
            if len(infers) > 1 and s.inference_summary:
                clean_infer = s.inference_summary.replace(" | ", ", ").replace("|", "/")
                parts.append(clean_infer)
            if not parts:
                parts.append(eid or "legacy")
            gkey = (m_name, eid)
            group_members[gkey].append((m_name, eid))
            group_raw_label[gkey] = f"{m_name} [{', '.join(parts)}]"

    # Globally disambiguate ANY display-label collision across ALL distinct logical groups!
    label_groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for gkey, lbl in group_raw_label.items():
        label_groups[lbl].append(gkey)

    final_group_label: dict[tuple[str, str], str] = {}
    used_labels: set[str] = set()
    for gkey in sorted(group_raw_label):
        lbl = group_raw_label[gkey]
        if len(label_groups[lbl]) == 1 and lbl not in used_labels:
            final_group_label[gkey] = lbl
            used_labels.add(lbl)
            continue
        m_name, g_eid = gkey
        member_eids = sorted({eid for _, eid in group_members[gkey] if eid})
        if g_eid:
            tag = g_eid[-8:]
        elif len(member_eids) == 1:
            tag = member_eids[0][-8:]
        else:
            digest = hashlib.sha256(f"{m_name}|{'|'.join(member_eids)}".encode()).hexdigest()[:6]
            tag = f"id_{digest}"
        cand = f"{lbl}#{tag}"
        if cand in used_labels:
            digest = hashlib.sha256(
                f"{m_name}|{g_eid}|{'|'.join(member_eids)}".encode()
            ).hexdigest()[:8]
            cand = f"{lbl}#{digest}"
        counter = 2
        while cand in used_labels:
            cand = f"{lbl}#{tag}_{counter}"
            counter += 1
        final_group_label[gkey] = cand
        used_labels.add(cand)

    labels: dict[tuple[str, str], str] = {}
    for gkey, members in group_members.items():
        lbl = final_group_label[gkey]
        for member in members:
            labels[member] = lbl
    return labels


def aggregate_results(
    records: Sequence[EpisodeScore],
    *,
    cards: Sequence[BenchmarkCard] | None = None,
) -> dict:
    """Aggregate scored episodes by model, task, tier, common slices, EPH, and card Mean±SD."""
    _ = BENCHMARK2PRO_CARDS if cards is None else cards
    label_map = disambiguate_model_labels(records)
    by_model: dict[str, list[EpisodeScore]] = defaultdict(list)
    for rec in records:
        group_label = label_map[(rec.model_name, rec.eval_id or "")]
        by_model[group_label].append(rec)

    models_out: dict[str, dict] = {}
    for model_name, model_records in sorted(by_model.items()):
        raw_model_names = sorted({r.model_name for r in model_records})
        eval_ids_in_group = sorted({r.eval_id for r in model_records if r.eval_id})
        tasks_out: dict[str, dict] = {}
        for task_id in TASKS:
            task_recs = [r for r in model_records if r.task_id == task_id]
            univ_recs = [r for r in task_recs if r.tier in ("L0", "L1", "L2")]
            tasks_out[task_id] = {
                "overall_universal": _summarize_slice(univ_recs),
                "tiers": {
                    tier: _summarize_slice([r for r in task_recs if r.tier == tier])
                    for tier in ("L0", "L1", "L2", "S")
                },
            }

        desktop_univ = [
            r for r in model_records if TASKS[r.task_id].desktop and r.tier in ("L0", "L1", "L2")
        ]
        full_univ = [r for r in model_records if r.tier in ("L0", "L1", "L2")]
        semantic_recs = [r for r in model_records if r.tier == "S"]

        per_card_map: dict[str, list[EpisodeScore]] = defaultdict(list)
        for rec in model_records:
            per_card_map[rec.card_id].append(rec)
        per_card: dict[str, dict] = {}
        for card_id, grp in sorted(per_card_map.items()):
            sr_m, sr_sd = _mean_sd([100.0 * r.sr for r in grp])
            sc_m, sc_sd = _mean_sd([r.score for r in grp])
            per_card[card_id] = {
                "n": len(grp),
                "sr_mean": sr_m,
                "sr_sd": sr_sd,
                "score_mean": sc_m,
                "score_sd": sc_sd,
            }

        horizon = []
        for task_id in sorted(TASKS, key=lambda tid: TASKS[tid].t_demo_s):
            t_univ = tasks_out[task_id]["overall_universal"]
            horizon.append(
                {
                    "task_id": task_id,
                    "t_demo_s": TASKS[task_id].t_demo_s,
                    "prog_pct": t_univ["prog_pct"],
                    "sr_pct": t_univ["sr_pct"],
                    "eph": t_univ["eph"],
                    "n": t_univ["n"],
                }
            )

        models_out[model_name] = {
            "model_name": raw_model_names[0] if len(raw_model_names) == 1 else model_name,
            "eval_ids": eval_ids_in_group,
            "total_trials": len(model_records),
            "tasks": tasks_out,
            "semantic_S": _summarize_slice(semantic_recs),
            "desktop_common": {
                "overall": _summarize_slice(desktop_univ),
                "tiers": {
                    tier: _summarize_slice([r for r in desktop_univ if r.tier == tier])
                    for tier in ("L0", "L1", "L2")
                },
            },
            "full_common": {
                "overall": _summarize_slice(full_univ),
                "tiers": {
                    tier: _summarize_slice([r for r in full_univ if r.tier == tier])
                    for tier in ("L0", "L1", "L2")
                },
            },
            "all_recorded": _summarize_slice(model_records),
            "deployment_horizon": horizon,
            "per_card": per_card,
        }

    return {"models": models_out}


def _fmt_metric(stats: dict, key: str, sd_key: str | None = None) -> str:
    val = stats.get(key)
    if val is None:
        return "-"
    sd = stats.get(sd_key) if sd_key is not None else None
    if sd is not None:
        return f"{val:.1f}±{sd:.1f}"
    return f"{val:.1f}"


def _fmt_tiers(tiers: dict, key: str, sd_key: str | None = None) -> str:
    return " / ".join(_fmt_metric(tiers[t], key, sd_key) for t in ("L0", "L1", "L2"))


def _escape_md_cell(text: str) -> str:
    return text.replace("|", r"\|")


def render_summary_markdown(summary: dict) -> str:
    """Render plain monochrome Markdown tables suitable for logs and papers."""
    models = list(summary.get("models", {}).keys())
    if not models:
        return "# AlohaMini-Bench (benchmark2pro) Summary\n\nNo scored episodes.\n"
    md_models = [_escape_md_cell(m) for m in models]

    lines = [
        "# AlohaMini-Bench (benchmark2pro) 评测结果汇总",
        "",
        "## 主结果表（SR % / Score 0-100，分档格式 L0 / L1 / L2）",
        "",
        "| 任务与能力 (L0/L1/L2) | 指标 | " + " | ".join(md_models) + " |",
        "| :--- | :---: | " + " | ".join(":---:" for _ in models) + " |",
    ]
    for task_id, spec in TASKS.items():
        sr_cells = [
            _fmt_tiers(summary["models"][m]["tasks"][task_id]["tiers"], "sr_pct", "sr_round_sd")
            for m in models
        ]
        sc_cells = [
            _fmt_tiers(
                summary["models"][m]["tasks"][task_id]["tiers"], "score_mean", "score_round_sd"
            )
            for m in models
        ]
        lines.append(
            f"| {spec.name_zh} · {spec.capability_zh} (3/2/1) | SR (%) | "
            + " | ".join(sr_cells)
            + " |"
        )
        lines.append("| | Score | " + " | ".join(sc_cells) + " |")

    sem_sr = [
        _fmt_metric(summary["models"][m]["semantic_S"], "sr_pct", "sr_round_sd") for m in models
    ]
    sem_sc = [
        _fmt_metric(summary["models"][m]["semantic_S"], "score_mean", "score_round_sd")
        for m in models
    ]
    lines.append("| 语义切换 S (T1 2 + T5 2 = 4 题) | SR (%) | " + " | ".join(sem_sr) + " |")
    lines.append("| | Score | " + " | ".join(sem_sc) + " |")

    d_sr = [
        _fmt_tiers(summary["models"][m]["desktop_common"]["tiers"], "sr_pct", "sr_round_sd")
        for m in models
    ]
    d_sc = [
        _fmt_tiers(summary["models"][m]["desktop_common"]["tiers"], "score_mean", "score_round_sd")
        for m in models
    ]
    lines.append(
        "| **桌面 3 任务共同汇总 (T1+T3+T5, 18 题)** | **SR (%)** | " + " | ".join(d_sr) + " |"
    )
    lines.append("| | **Score** | " + " | ".join(d_sc) + " |")

    f_sr = [
        _fmt_tiers(summary["models"][m]["full_common"]["tiers"], "sr_pct", "sr_round_sd")
        for m in models
    ]
    f_sc = [
        _fmt_tiers(summary["models"][m]["full_common"]["tiers"], "score_mean", "score_round_sd")
        for m in models
    ]
    lines.append(
        "| **全身 6 任务共同汇总 (T1-T6, 36 题)** | **SR (%)** | " + " | ".join(f_sr) + " |"
    )
    lines.append("| | **Score** | " + " | ".join(f_sc) + " |")

    eph_cells = [_fmt_metric(summary["models"][m]["all_recorded"], "eph") for m in models]
    lines.append(
        "| **活跃部署吞吐率 EPH (次/小时)** | **全已测** | " + " | ".join(eph_cells) + " |"
    )

    ci_cells = []
    for m in models:
        ar = summary["models"][m]["all_recorded"]
        if ar.get("sr_pct") is None:
            ci_cells.append("-")
        elif ar.get("sr_round_sd") is not None:
            ci_cells.append(f"{ar['sr_pct']:.1f} ± {ar['sr_round_sd']:.1f}%")
        else:
            ci_cells.append(
                f"{ar['sr_pct']:.1f}% [{ar['sr_ci95_low']:.1f}%, {ar['sr_ci95_high']:.1f}%]"
            )
    lines.append(
        "| **总成功率区间 (K=1 Wilson 95% CI / K>=2 SD)** | **SR (%)** | "
        + " | ".join(ci_cells)
        + " |"
    )

    lines.extend(
        [
            "",
            "## 部署能力视图（按专家示范耗时 T_demo 升序排列：平均步骤完成进度 Prog%）",
            "",
            "| 任务 | T_demo (s) | " + " | ".join(md_models) + " |",
            "| :--- | :---: | " + " | ".join(":---:" for _ in models) + " |",
        ]
    )
    for task_id in sorted(TASKS, key=lambda tid: TASKS[tid].t_demo_s):
        prog_cells = [
            _fmt_metric(summary["models"][m]["tasks"][task_id]["overall_universal"], "prog_pct")
            for m in models
        ]
        lines.append(
            f"| {TASKS[task_id].name_zh} | {TASKS[task_id].t_demo_s:.1f} | "
            + " | ".join(prog_cells)
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def write_results_jsonl(records: Sequence[EpisodeScore], path: str | Path) -> Path:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        for rec in records:
            stream.write(json.dumps(rec.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
    return target


def load_results_jsonl(paths: str | Path | Iterable[str | Path]) -> list[EpisodeScore]:
    if isinstance(paths, (str, Path)):
        file_list = [Path(paths).expanduser()]
    else:
        file_list = [Path(p).expanduser() for p in paths]
    results: list[EpisodeScore] = []
    for path in file_list:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            results.append(EpisodeScore.from_dict(json.loads(line)))
    return results


def write_summary_csv(records: Sequence[EpisodeScore], path: str | Path) -> Path:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(EpisodeScore.__dataclass_fields__.keys())
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_dict())
    return target

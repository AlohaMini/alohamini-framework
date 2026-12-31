"""Verification tests for AlohaMini-Bench (benchmark2pro) suite, scoring, CV, Parquet, and CLI."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alohamini.benchmark import (
    BENCHMARK2PRO_CARDS,
    TASKS,
    EpisodeOutcome,
    aggregate_results,
    calibrate_demo_reference,
    compute_episode_whiteboard_clearance,
    compute_whiteboard_clearance,
    extract_episode_metrics,
    filter_cards,
    load_demo_refs,
    load_results_jsonl,
    load_suite,
    parse_operator_tag,
    render_summary_markdown,
    save_demo_refs,
    save_suite,
    score_episode,
)
from alohamini.cli import main
from alohamini.datasets.record import state_names
from tests.inference.test_evaluation import EvaluationClient
from tests.inference.test_replay import Clock


def _make_whiteboard_image(
    *,
    strokes: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int, int]]],
    bg_bgr: tuple[int, int, int] = (238, 240, 242),
    brightness_scale: float = 1.0,
    color_tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    img = np.full((240, 320, 3), bg_bgr, dtype=np.float32)
    # Add gentle horizontal illumination gradient to mimic real overhead lamps.
    grad = np.linspace(-10.0, 10.0, 320, dtype=np.float32)[None, :, None]
    img = np.clip(img + grad, 0, 255).astype(np.uint8)
    for pt1, pt2, color in strokes:
        cv2.line(img, pt1, pt2, color, thickness=6, lineType=cv2.LINE_AA)
    shifted = img.astype(np.float32) * brightness_scale
    shifted[:, :, 0] *= color_tint[0]
    shifted[:, :, 1] *= color_tint[1]
    shifted[:, :, 2] *= color_tint[2]
    return np.clip(shifted, 0, 255).astype(np.uint8)


def _write_synthetic_alohamini_dataset(
    root: Path,
    states_per_episode: list[np.ndarray],
    *,
    fps: int = 30,
    with_video_images: list[tuple[np.ndarray, np.ndarray]] | None = None,
    embed_parquet_jpeg: bool = False,
) -> Path:
    names = state_names("alohamini2pro")
    (root / "meta").mkdir(parents=True, exist_ok=True)
    info = {
        "format": "alohamini-episodes",
        "fps": fps,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [len(names)], "names": names},
            "action": {"dtype": "float32", "shape": [len(names)], "names": names},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    for ep_idx, states in enumerate(states_per_episode):
        ep_dir = root / "episodes" / f"episode_{ep_idx:06d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        n = states.shape[0]
        timestamps = [float(i) / fps for i in range(n)]
        cols: dict = {
            "observation.state": pa.array(
                states.astype(np.float32).tolist(), type=pa.list_(pa.float32(), len(names))
            ),
            "action": pa.array(
                states.astype(np.float32).tolist(), type=pa.list_(pa.float32(), len(names))
            ),
            "timestamp": pa.array(timestamps, type=pa.float32()),
            "frame_index": pa.array(list(range(n)), type=pa.int64()),
            "episode_index": pa.array([ep_idx] * n, type=pa.int64()),
        }
        if with_video_images is not None and ep_idx < len(with_video_images):
            before_img, after_img = with_video_images[ep_idx]
            if embed_parquet_jpeg:
                ok1, b1 = cv2.imencode(".jpg", before_img)
                ok2, b2 = cv2.imencode(".jpg", after_img)
                assert ok1 and ok2
                cells = [{"bytes": b1.tobytes(), "path": None}] * (n - 1) + [
                    {"bytes": b2.tobytes(), "path": None}
                ]
                cols["observation.images.forward"] = pa.array(cells)
            else:
                vdir = ep_dir / "videos"
                vdir.mkdir(parents=True, exist_ok=True)
                h, w = before_img.shape[:2]
                writer = cv2.VideoWriter(
                    str(vdir / "forward.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(fps),
                    (w, h),
                )
                assert writer.isOpened()
                for f_i in range(n):
                    writer.write(before_img if f_i < n // 2 else after_img)
                writer.release()

        pq.write_table(pa.table(cols), ep_dir / "frames.parquet")
        (ep_dir / "episode.json").write_text(
            json.dumps({"episode_index": ep_idx, "length": n}), encoding="utf-8"
        )
        # Write realistic safety.jsonl with client timing and joint hold counter.
        safety_lines = []
        for f_i in range(n):
            t0 = 100.0 + f_i * (1.0 / fps)
            latency_s = 0.015 if f_i < n - 1 else 0.045
            safety_lines.append(
                json.dumps(
                    {
                        "episode_index": ep_idx,
                        "frame_index": f_i,
                        "safety": {"joint_hold_events": 2 if f_i == n - 1 else 0},
                        "client_timing": {
                            "action_sample_started_monotonic_s": t0,
                            "action_sample_finished_monotonic_s": t0 + latency_s,
                        },
                    }
                )
            )
        (ep_dir / "safety.jsonl").write_text("\n".join(safety_lines) + "\n", encoding="utf-8")
    return root


def _write_synthetic_lerobot_v3_dataset(
    root: Path,
    states_per_episode: list[np.ndarray],
    *,
    fps: int = 30,
    units: list[str] | None = None,
) -> Path:
    names = state_names("alohamini2pro")
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    feature = {"dtype": "float32", "shape": [len(names)], "names": names}
    if units is not None:
        feature["units"] = units
    info = {
        "codebase_version": "v3.0",
        "fps": fps,
        "total_episodes": len(states_per_episode),
        "total_frames": sum(int(s.shape[0]) for s in states_per_episode),
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {"observation.state": feature, "action": dict(feature)},
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    all_states, all_ts, all_fi, all_ei = [], [], [], []
    for ep_idx, states in enumerate(states_per_episode):
        n = states.shape[0]
        all_states.extend(states.astype(np.float32).tolist())
        all_ts.extend([float(i) / fps for i in range(n)])
        all_fi.extend(list(range(n)))
        all_ei.extend([ep_idx] * n)
    pq.write_table(
        pa.table(
            {
                "observation.state": pa.array(all_states, type=pa.list_(pa.float32(), len(names))),
                "action": pa.array(all_states, type=pa.list_(pa.float32(), len(names))),
                "timestamp": pa.array(all_ts, type=pa.float32()),
                "frame_index": pa.array(all_fi, type=pa.int64()),
                "episode_index": pa.array(all_ei, type=pa.int64()),
            }
        ),
        root / "data" / "chunk-000" / "file-000.parquet",
    )
    return root


# ---------------------------------------------------------------------------
# 1. Frozen 36+4 suite structure & user constraints
# ---------------------------------------------------------------------------


def test_suite_structure_36_plus_4_and_user_constraints(tmp_path):
    assert len(BENCHMARK2PRO_CARDS) == 40
    universal = filter_cards(include_semantic=False)
    semantic = filter_cards(tiers=["S"])
    assert len(universal) == 36
    assert len(semantic) == 4
    assert len(filter_cards(include_semantic=False, desktop_only=True)) == 18

    for task_id in TASKS:
        assert len(filter_cards(tasks=[task_id], tiers=["L0"])) == 3
        assert len(filter_cards(tasks=[task_id], tiers=["L1"])) == 2
        assert len(filter_cards(tasks=[task_id], tiers=["L2"])) == 1

    # T3 has NO tight clearance; L2 is disrupted sequence (pre-placed 1 peg, remaining 2).
    t3_l2 = filter_cards(tasks=["T3"], tiers=["L2"])[0]
    assert t3_l2.perturbation_axis == "T"
    assert t3_l2.target_count == 2
    assert "紧公差" not in t3_l2.setup_zh

    # T4 has NO novel single object; L2 is multi-object retrieval.
    t4_l2 = filter_cards(tasks=["T4"], tiers=["L2"])[0]
    assert t4_l2.perturbation_axis == "N"
    assert t4_l2.target_count == 3
    assert "未见新物体" in t4_l2.setup_zh and "不引入" in t4_l2.setup_zh

    # YAML and JSON round-trip.
    yaml_path = save_suite(tmp_path / "suite.yaml")
    json_path = save_suite(tmp_path / "suite.json")
    assert load_suite(yaml_path) == list(BENCHMARK2PRO_CARDS)
    assert load_suite(json_path) == list(BENCHMARK2PRO_CARDS)


# ---------------------------------------------------------------------------
# 2. Scoring dominance, monotonicity, T2 CV gate, multi-object & operator parser
# ---------------------------------------------------------------------------


def test_scoring_dominance_and_monotonicity():
    s_safety = score_episode(
        EpisodeOutcome("T1-L0-01", "T1", "L0", "M", stage="S4", t_actual_s=8.0, safety_violation=1)
    )
    assert s_safety.sr == 0 and s_safety.score == 0.0 and s_safety.progress_pct == 0.0

    s_s3_v1 = score_episode(
        EpisodeOutcome("T1-L0-01", "T1", "L0", "M", stage="S3", t_actual_s=12.0, task_violations=1)
    )
    s_s4_v1 = score_episode(
        EpisodeOutcome("T1-L0-01", "T1", "L0", "M", stage="S4", t_actual_s=12.0, task_violations=1)
    )
    s_s4_v2 = score_episode(
        EpisodeOutcome("T1-L0-01", "T1", "L0", "M", stage="S4", t_actual_s=12.0, task_violations=2)
    )
    s_clean_s3 = score_episode(
        EpisodeOutcome("T1-L0-01", "T1", "L0", "M", stage="S3", t_actual_s=12.0)
    )
    s_slow_succ = score_episode(
        EpisodeOutcome(
            "T1-L0-01", "T1", "L0", "M", stage="S4", t_actual_s=45.0, l_actual=100.0, l_demo=1.0
        )
    )
    s_fast_succ = score_episode(
        EpisodeOutcome(
            "T1-L0-01", "T1", "L0", "M", stage="S4", t_actual_s=5.0, l_actual=4.0, l_demo=4.0
        )
    )
    s_no_path_succ = score_episode(
        EpisodeOutcome("T1-L0-01", "T1", "L0", "M", stage="S4", t_actual_s=5.6)
    )

    assert s_s3_v1.score == 30.0 and s_s3_v1.sr == 0
    assert s_s4_v1.score == 35.0 and s_s4_v1.sr == 0
    assert s_s4_v2.score == 15.0 and s_s4_v2.sr == 0
    assert s_clean_s3.score == 50.0 and s_clean_s3.sr == 0
    assert s_slow_succ.sr == 1 and s_slow_succ.score >= 70.0 and s_slow_succ.progress_pct == 100.0
    assert s_fast_succ.sr == 1 and s_fast_succ.score == 100.0
    assert s_no_path_succ.sr == 1 and s_no_path_succ.e_path is None and s_no_path_succ.score == 90.0
    assert (
        s_safety.score
        < s_s3_v1.score
        < s_s4_v1.score
        < s_clean_s3.score
        < s_slow_succ.score
        < s_fast_succ.score
    )

    # Verify diagnostic metadata is NEVER dropped on failure, violation, safety, or success!
    for stage_v, v_s, v_d, expected_cls in (
        ("S4", 0, 0, "clean_success"),
        ("S2", 0, 0, "clean_failure"),
        ("S4", 0, 1, "task_violation"),
        ("S3", 1, 0, "safety_violation"),
    ):
        rec = score_episode(
            EpisodeOutcome(
                "T1-L0-01",
                "T1",
                "L0",
                "M",
                stage=stage_v,
                t_actual_s=10.5,
                safety_violation=v_s,
                task_violations=v_d,
                frame_count=315,
                frame_duration_s=10.5,
                timing_source="wall_clock",
                grasp_attempts=2,
            )
        )
        assert rec.outcome_class == expected_cls
        assert rec.frame_count == 315
        assert rec.frame_duration_s == 10.5
        assert rec.timing_source == "wall_clock"
        assert rec.grasp_attempts == 2


def test_t2_cv_gate_and_multi_object_continuous_progress():
    # T2 floor at 25.0 when S2 achieved even with small clearance, strictly > S1=10.
    t2_s1 = score_episode(EpisodeOutcome("T2-L0-01", "T2", "L0", "M", stage="S1", t_actual_s=30.0))
    t2_low = score_episode(
        EpisodeOutcome(
            "T2-L0-01", "T2", "L0", "M", stage="S2", t_actual_s=35.0, clearance_ratio=0.10
        )
    )
    t2_mid = score_episode(
        EpisodeOutcome(
            "T2-L0-01", "T2", "L0", "M", stage="S4", t_actual_s=35.0, clearance_ratio=0.60
        )
    )
    t2_pass = score_episode(
        EpisodeOutcome(
            "T2-L0-01",
            "T2",
            "L0",
            "M",
            stage="S2",
            t_actual_s=29.0,
            clearance_ratio=0.90,
            l_actual=5.0,
            l_demo=5.0,
        )
    )
    assert t2_s1.score == 10.0
    assert t2_low.score == 25.0 and t2_low.sr == 0
    # Objective CV ratio < 0.85 overrides subjective S4 claim!
    assert t2_mid.sr == 0 and t2_mid.score == 36.0
    # Objective CV ratio >= 0.85 promotes S2+ clean trial to S4 success!
    assert t2_pass.sr == 1 and t2_pass.stage == "S4" and t2_pass.score == 100.0

    # Multi-object T4-L2 (3 items): k=1 -> 35.0, k=2 -> 45.0.
    t4_k1 = score_episode(
        EpisodeOutcome(
            "T4-L2-01",
            "T4",
            "L2",
            "M",
            stage="S3",
            t_actual_s=80.0,
            completed_items=1,
            total_items=3,
        )
    )
    t4_k2 = score_episode(
        EpisodeOutcome(
            "T4-L2-01",
            "T4",
            "L2",
            "M",
            stage="S3",
            t_actual_s=80.0,
            completed_items=2,
            total_items=3,
        )
    )
    assert t4_k1.score == 35.0 and t4_k2.score == 45.0


def test_parse_operator_tag():
    assert parse_operator_tag("s4")["stage"] == "S4"
    p_v = parse_operator_tag("S4 v=1 r=2 wrong_bin")
    assert (
        p_v["stage"] == "S4"
        and p_v["task_violations"] == 1
        and p_v["retries"] == 2
        and p_v["notes"] == "wrong_bin"
    )
    p_k = parse_operator_tag("s3 k=2/3")
    assert p_k["completed_items"] == 2 and p_k["total_items"] == 3
    p_x = parse_operator_tag("x")
    assert p_x["safety_violation"] == 1
    p_cv = parse_operator_tag("s2", auto_clearance=0.91)
    assert p_cv["clearance_ratio"] == pytest.approx(0.91)


# ---------------------------------------------------------------------------
# 3. Aggregation, EPH, Deployment Horizon, and Multi-Round Mean ± SD
# ---------------------------------------------------------------------------


def test_aggregation_mean_sd_and_eph():
    records = [
        # Round 1: T1-L0-01 success (10s, 90pt), T1-L0-02 fail (45s, 25pt)
        score_episode(
            EpisodeOutcome(
                "T1-L0-01",
                "T1",
                "L0",
                "SmolVLA",
                round_index=1,
                stage="S4",
                t_actual_s=10.0,
                l_actual=5.0,
                l_demo=5.0,
            )
        ),
        score_episode(
            EpisodeOutcome(
                "T1-L0-02", "T1", "L0", "SmolVLA", round_index=1, stage="S2", t_actual_s=45.0
            )
        ),
        # Round 2: both success (20s, 20s)
        score_episode(
            EpisodeOutcome(
                "T1-L0-01",
                "T1",
                "L0",
                "SmolVLA",
                round_index=2,
                stage="S4",
                t_actual_s=20.0,
                l_actual=5.0,
                l_demo=5.0,
            )
        ),
        score_episode(
            EpisodeOutcome(
                "T1-L0-02",
                "T1",
                "L0",
                "SmolVLA",
                round_index=2,
                stage="S4",
                t_actual_s=20.0,
                l_actual=5.0,
                l_demo=5.0,
            )
        ),
    ]
    summary = aggregate_results(records)
    m = summary["models"]["SmolVLA"]
    t1_l0 = m["tasks"]["T1"]["tiers"]["L0"]
    assert t1_l0["n"] == 4
    assert t1_l0["sr_pct"] == 75.0
    assert t1_l0["rounds"] == 2
    assert t1_l0["sr_round_mean"] == 75.0
    assert t1_l0["sr_round_sd"] == pytest.approx(35.36, abs=0.05)

    # EPH = 3600 * 3 / (10 + 45 + 20 + 20) = 10800 / 95 = 113.7
    assert m["all_recorded"]["eph"] == pytest.approx(113.7, abs=0.1)

    # Per-card Mean ± SD for T1-L0-02: [25.0, 92.7] -> sd > 40.
    c2 = m["per_card"]["T1-L0-02"]
    assert c2["n"] == 2 and c2["score_sd"] is not None and c2["score_sd"] > 40.0

    md = render_summary_markdown(summary)
    assert "SmolVLA" in md and "±" in md and "EPH" in md


# ---------------------------------------------------------------------------
# 4. Automated OpenCV whiteboard ink clearance (accuracy + lighting invariance)
# ---------------------------------------------------------------------------


def test_whiteboard_clearance_accuracy_and_lighting_invariance(tmp_path):
    strokes = [
        ((60, 70), (260, 70), (20, 20, 20)),  # black stroke
        ((60, 120), (260, 120), (180, 30, 30)),  # blue dry-erase stroke
        ((60, 170), (260, 170), (25, 25, 190)),  # red dry-erase stroke
    ]
    before = _make_whiteboard_image(strokes=strokes)
    after_none = _make_whiteboard_image(strokes=strokes)
    after_half = _make_whiteboard_image(strokes=strokes[:1])
    after_all = _make_whiteboard_image(strokes=[])
    # Strong brightness drop (0.65x) + warm yellow chromaticity shift (T2-L2 lighting OOD).
    after_all_dark_warm = _make_whiteboard_image(
        strokes=[], brightness_scale=0.65, color_tint=(0.82, 0.96, 1.08)
    )

    r_none = compute_whiteboard_clearance(before, after_none)
    r_half = compute_whiteboard_clearance(before, after_half)
    debug_file = tmp_path / "wb_debug.png"
    r_all = compute_whiteboard_clearance(before, after_all, debug_output=debug_file)
    r_lit = compute_whiteboard_clearance(before, after_all_dark_warm)

    assert r_none.clearance_ratio < 0.05 and not r_none.reached_s4
    assert 0.55 <= r_half.clearance_ratio <= 0.78 and not r_half.reached_s4
    assert r_all.clearance_ratio >= 0.95 and r_all.reached_s4
    assert r_lit.clearance_ratio >= 0.90 and r_lit.reached_s4
    assert debug_file.is_file()


def test_episode_whiteboard_clearance_from_mp4_and_parquet(tmp_path):
    strokes = [((70, 90), (250, 90), (25, 25, 25)), ((70, 150), (250, 150), (25, 25, 25))]
    before = _make_whiteboard_image(strokes=strokes)
    after = _make_whiteboard_image(strokes=[])
    states = np.zeros((10, 18), dtype=np.float32)

    ds_mp4 = _write_synthetic_alohamini_dataset(
        tmp_path / "ds_mp4", [states], with_video_images=[(before, after)], embed_parquet_jpeg=False
    )
    res_mp4 = compute_episode_whiteboard_clearance(ds_mp4 / "episodes" / "episode_000000")
    assert res_mp4.camera == "forward" and res_mp4.clearance_ratio >= 0.90 and res_mp4.reached_s4

    ds_pq = _write_synthetic_alohamini_dataset(
        tmp_path / "ds_pq", [states], with_video_images=[(before, after)], embed_parquet_jpeg=True
    )
    res_pq = compute_episode_whiteboard_clearance(ds_pq / "episodes" / "episode_000000")
    assert res_pq.camera == "forward" and res_pq.clearance_ratio >= 0.90 and res_pq.reached_s4


# ---------------------------------------------------------------------------
# 5. Parquet trajectory, timing, L_demo, latency & safety extraction
# ---------------------------------------------------------------------------


def test_extract_metrics_alohamini_episodes_and_lerobot_v3(tmp_path):
    # 31 frames at 30 Hz -> duration = 1.0 s.
    # Both shoulder_lift axes are Host arm coordinates, distinct from the 600 mm lift.
    # Move lift_axis.height_mm (index 17) linearly 0 -> 300 (delta = 0.5 in dimensionless space)
    # Move x.vel (index 14) constantly at 1.0 m/s for 1.0 s (integrated displacement = 1.0 m -> 1.0)
    n = 31
    ep0 = np.zeros((n, 18), dtype=np.float32)
    ep0[:, 1] = np.linspace(0.0, 60.0, n)
    ep0[:, 8] = np.linspace(0.0, -80.0, n)
    ep0[:, 14] = 1.0
    ep0[:, 17] = np.linspace(0.0, 300.0, n)

    ds_native = _write_synthetic_alohamini_dataset(tmp_path / "native", [ep0, ep0[-1:]], fps=30)
    # An immediate stop has a nonzero shoulder pose but no measured displacement.
    stopped = extract_episode_metrics(ds_native, 1, task_id="T1")
    assert stopped.frame_count == 1 and stopped.path_length == 0.0
    assert stopped.grasp_attempts is None and stopped.auto_retries is None

    # T1 uses both arms: hypot(0.6, -0.8) == 1.0.
    m_t1 = extract_episode_metrics(ds_native, 0, task_id="T1")
    assert m_t1.duration_s == pytest.approx(1.0, abs=1e-3)
    assert m_t1.path_length == pytest.approx(1.0, abs=1e-3)
    assert m_t1.p95_inference_ms is not None and m_t1.p95_inference_ms >= 15.0
    assert m_t1.joint_hold_events == 2
    assert "lift_axis.height_mm" not in m_t1.active_dimensions

    # T2 active_groups = (arm_left, arm_right, lift_axis) -> L == hypot(1.0, 0.5) = 1.1180
    m_t2 = extract_episode_metrics(ds_native, 0, task_id="T2")
    assert m_t2.path_length == pytest.approx(math.hypot(1.0, 0.5), abs=1e-3)

    # T4 active_groups = (arm_left, arm_right, base) -> L == hypot(1.0, 1.0) = 1.4142
    m_t4 = extract_episode_metrics(ds_native, 0, task_id="T4")
    assert m_t4.path_length == pytest.approx(math.hypot(1.0, 1.0), abs=1e-3)

    # LeRobot v3 dataset calibration & refs round-trip.
    ep1 = np.zeros_like(ep0)
    ep1[:, 0] = np.linspace(-100.0, 100.0, n)
    ds_v3 = _write_synthetic_lerobot_v3_dataset(tmp_path / "v3", [ep0, ep1], fps=30)
    ref = calibrate_demo_reference(ds_v3, "T1")
    assert ref.episode_count == 2
    assert ref.median_t_demo_s == pytest.approx(1.0, abs=0.01)
    assert ref.median_l_demo == pytest.approx(1.5, abs=0.01)

    refs_file = save_demo_refs(tmp_path / "demo_refs.json", {"T1": ref})
    loaded = load_demo_refs(refs_file)
    assert loaded["T1"].median_l_demo == ref.median_l_demo


def test_path_units_from_v3_metadata_and_explicit_feature_units(tmp_path):
    from alohamini.calibration.joint_space import StandardJointSpace

    names = state_names("alohamini2pro")
    spec = StandardJointSpace.from_model("alohamini2pro")
    lo, hi = spec.joints["left_shoulder_lift"].position_limits
    ep = np.zeros((2, len(names)))
    ep[1, 1] = (hi - lo) / 2
    ep[1, 8] = -0.5
    ep[:, 16] = np.pi / 2
    ep[1, 17] = 300
    root = _write_synthetic_lerobot_v3_dataset(tmp_path / "units", [ep], fps=1)
    units = ["normalized[-100,100]"] * len(names)
    units[1], units[8], units[16], units[17] = "rad", "standard", "rad/s", "mm"
    sidecar = root / "meta" / "alohamini.json"
    sidecar.write_text(json.dumps({"state_units": units}))
    assert extract_episode_metrics(root, 0, task_id="T2").path_length == pytest.approx(
        math.hypot(1, 0.5, 0.5), abs=1e-4
    )
    assert extract_episode_metrics(root, 0, task_id="T4").path_length == pytest.approx(1.5)

    # A field-specific declaration wins over the sidecar. Other fields keep their units.
    p = root / "meta" / "info.json"
    info = json.loads(p.read_text())
    info["features"]["observation.state"]["units"] = {names[8]: "normalized[-100,100]"}
    p.write_text(json.dumps(info))
    assert extract_episode_metrics(root, 0, task_id="T1").path_length == pytest.approx(
        math.hypot(1, 0.005), abs=1e-4
    )


def test_calibrate_demo_aggregates_unrounded_paths(tmp_path, monkeypatch):
    from alohamini.benchmark import cli, dataset_metrics

    episodes = []
    for shoulder in (10.004, 10.004, 10.01):
        states = np.zeros((2, 18))
        states[1, 1] = shoulder
        episodes.append(states)
    root = _write_synthetic_lerobot_v3_dataset(tmp_path / "recalibrate", episodes)
    custom = tmp_path / "custom.json"
    builtin = tmp_path / "builtin.json"
    monkeypatch.setattr(cli, "BUILTIN_DEMO_REFS_PATH", builtin)
    monkeypatch.setattr(dataset_metrics, "BUILTIN_DEMO_REFS_PATH", builtin)
    args = ["benchmark", "calibrate-demo", str(root), "--task", "T1", "--output", str(custom)]
    assert main([*args, "--update-builtin"]) == 0
    for path in (custom, builtin):
        ref = load_demo_refs(path)["T1"]
        assert ref.path_metric_version == 2
        assert ref.mean_l_demo == 0.1001
        assert ref.p10_l_demo == 0.1
        assert ref.p90_l_demo == 0.1001


# ---------------------------------------------------------------------------
# 6. CLI `alohamini benchmark` & mocked live `alohamini evaluate --benchmark2pro`
# ---------------------------------------------------------------------------


def test_cli_benchmark_subcommands(tmp_path):
    # list
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert main(["benchmark", "list", "--no-semantic", "--format", "json"]) == 0
    listed = json.loads(buf.getvalue())
    assert listed["count"] == 36

    # export-suite
    suite_file = tmp_path / "cards.yaml"
    with contextlib.redirect_stdout(io.StringIO()):
        assert main(["benchmark", "export-suite", "--output", str(suite_file)]) == 0
    assert suite_file.is_file()

    # score-dataset + report
    strokes = [((60, 100), (260, 100), (15, 15, 15))]
    before = _make_whiteboard_image(strokes=strokes)
    after = _make_whiteboard_image(strokes=[])
    ep_t1 = np.zeros((30, 18), dtype=np.float32)
    ep_t1[:, 1] = np.linspace(0.0, 80.0, 30)
    ep_t2 = np.zeros((45, 18), dtype=np.float32)
    ep_t2[:, 17] = np.linspace(0.0, 240.0, 45)
    ds = _write_synthetic_alohamini_dataset(
        tmp_path / "eval_ds",
        [ep_t1, ep_t2],
        fps=30,
        with_video_images=[(before, before), (before, after)],
    )
    ann = tmp_path / "ann.jsonl"
    ann.write_text(
        "\n".join(
            [
                json.dumps(
                    {"episode_index": 0, "card_id": "T1-L0-01", "stage": "S4", "round_index": 1}
                ),
                json.dumps(
                    {"episode_index": 1, "card_id": "T2-L0-01", "stage": "S2", "round_index": 1}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "scored"
    custom_refs = save_demo_refs(
        tmp_path / "custom_refs.json", {"T1": calibrate_demo_reference(ds, "T1", max_episodes=1)}
    )
    with contextlib.redirect_stdout(io.StringIO()):
        assert (
            main(
                [
                    "benchmark",
                    "score-dataset",
                    str(ds),
                    "--annotations",
                    str(ann),
                    "--refs",
                    str(custom_refs),
                    "--output",
                    str(out_dir),
                    "--model-name",
                    "OpenWAM",
                ]
            )
            == 0
        )
    scored = load_results_jsonl(out_dir / "results.jsonl")
    assert len(scored) == 2
    assert scored[0].sr == 1 and scored[0].l_actual == pytest.approx(0.8, abs=0.02)
    assert scored[0].l_demo == 0.8 and scored[1].l_demo == 9.1332
    # T2 episode auto-detected >=85% ink clearance from video and promoted S2 -> S4!
    assert scored[1].sr == 1 and scored[1].stage == "S4" and scored[1].clearance_ratio >= 0.90

    rep_md = tmp_path / "merged.md"
    with contextlib.redirect_stdout(io.StringIO()):
        assert (
            main(["benchmark", "report", str(out_dir / "results.jsonl"), "--output", str(rep_md)])
            == 0
        )
    assert "OpenWAM" in rep_md.read_text(encoding="utf-8")


class _ContextEvaluationClient(EvaluationClient):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self, *, include_images=False):
        self.clock.sleep(0.01)
        return super().read(include_images=include_images)

    def send_command(self, action, *, based_on):
        submitted = super().send_command(action, based_on=based_on)
        # Simulate actuators smoothly tracking commanded targets during fixed.restore / eval.
        for k, v in action.items():
            if k in self.state.payload:
                self.state.payload[k] = float(v)
        return submitted


def test_evaluate_benchmark2pro_end_to_end_mocked(tmp_path, monkeypatch):
    clock = Clock()
    client = _ContextEvaluationClient(clock)
    names = state_names("alohamini2pro")
    policy = Mock()
    policy.task = "initial"
    policy.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
    seen_tasks: list[str] = []

    def select_action(snap):
        seen_tasks.append(policy.task)
        action = {name: snap.payload[name] for name in names}
        action["arm_left_shoulder_lift.pos"] += 1.0
        return action

    policy.select_action.side_effect = select_action
    factory_calls = 0

    def factory():
        nonlocal factory_calls
        factory_calls += 1
        return policy

    # Use short H_max suite so mocked clock finishes quickly.
    short_cards = []
    for c in filter_cards(card_ids=["T1-L0-01", "T1-S-01"]):
        d = c.to_dict()
        d["h_max_s"] = 0.2
        d["t_demo_s"] = 0.05
        short_cards.append(d)
    suite_file = tmp_path / "short_suite.json"
    suite_file.write_text(json.dumps({"version": "test", "cards": short_cards}), encoding="utf-8")

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "ws"))
    out_dir = tmp_path / "bench_out"

    with (
        patch("alohamini.benchmark.runner._resolve_policy_factory", return_value=factory),
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.evaluation.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.evaluation.stop_owned_robot"),
        patch("alohamini.apps.teleoperation.stop_owned_robot"),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        rc = main(
            [
                "evaluate",
                "--benchmark2pro",
                "--host",
                "127.0.0.1",
                "--robot_model",
                "alohamini2pro",
                "--policy",
                "dummy.mod:factory",
                "--model-name",
                "TestVLA",
                "--dataset",
                "bench_smoke",
                "--benchmark-suite",
                str(suite_file),
                "--benchmark-repeats",
                "2",
                "--benchmark-output",
                str(out_dir),
                "--benchmark-non-interactive",
            ]
        )

    assert rc == 0
    # Policy loaded once across all 4 episodes (2 cards x 2 rounds).
    assert factory_calls == 1
    assert any("red bowl" in t.lower() for t in seen_tasks)
    # Non-interactive Pickup without an objective verifier MUST NOT fabricate S4 / SR=1!
    assert not (out_dir / "results.jsonl").exists()
    pending_file = out_dir / "pending_annotations.jsonl"
    assert pending_file.is_file()
    pending = [
        json.loads(line)
        for line in pending_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(pending) == 4
    assert {p["round_index"] for p in pending} == {1, 2}
    assert all(p["stage"] is None and p["status"] == "pending_judgment" for p in pending)
    assert all(p["l_actual"] is not None and p["t_actual_s"] >= 0 for p in pending)
    for p in pending:
        assert p["frame_count"] > 1
        assert p["l_actual"] == pytest.approx((p["frame_count"] - 1) / 100, abs=1e-4)
        assert p["l_demo"] == 4.0453
    assert (out_dir / "summary.md").is_file()
    assert (out_dir / "summary.xlsx").is_file()
    manifest = json.loads(
        (tmp_path / "ws" / "datasets" / "bench_smoke" / "meta" / "benchmark2pro.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(manifest["episodes"]) == 4

    # Feeding unedited pending_annotations.jsonl (stage=null) to score_saved_dataset must reject!
    from alohamini.benchmark.runner import score_saved_dataset

    ds_dir = tmp_path / "ws" / "datasets" / "bench_smoke"
    with pytest.raises(ValueError, match="unset stage"):
        score_saved_dataset(ds_dir, pending_file, output_dir=tmp_path / "scored_pending")

    # Once a human fills in S4 / S2, score_saved_dataset scores cleanly & preserves diagnostics.
    filled_ann = tmp_path / "filled_annotations.jsonl"
    filled_rows = []
    for idx, row in enumerate(pending):
        row = dict(row)
        row["stage"] = "S4" if idx % 2 == 0 else "S2"
        filled_rows.append(json.dumps(row))
    filled_ann.write_text("\n".join(filled_rows) + "\n", encoding="utf-8")
    scored_res = score_saved_dataset(ds_dir, filled_ann, output_dir=tmp_path / "scored_pending")
    assert scored_res["trial_count"] == 4
    scored_recs = load_results_jsonl(tmp_path / "scored_pending" / "results.jsonl")
    assert [r.sr for r in scored_recs] == [1, 0, 1, 0]
    assert all(
        r.timing_source == "wall_clock" and r.frame_count is not None and r.frame_count > 0
        for r in scored_recs
    )


def test_evaluate_benchmark2pro_interactive_and_resume(tmp_path, monkeypatch):
    from alohamini.benchmark.runner import run_benchmark2pro

    clock = Clock()
    client = _ContextEvaluationClient(clock)
    names = state_names("alohamini2pro")
    policy = Mock()
    policy.task = "init"
    policy.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
    policy.select_action.side_effect = lambda snap: {name: snap.payload[name] for name in names}

    short_cards = []
    for c in filter_cards(card_ids=["T1-L0-01", "T1-L0-02"]):
        d = c.to_dict()
        d["h_max_s"] = 0.15
        d["t_demo_s"] = 0.05
        short_cards.append(d)
    suite_file = tmp_path / "two_cards.json"
    suite_file.write_text(json.dumps({"version": "test", "cards": short_cards}), encoding="utf-8")
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "ws"))
    out_dir = tmp_path / "resume_out"

    # First run: complete card 1 with Level-1 violation, then quit before card 2.
    prompts_run1 = iter(["", "s4 v=1", "q"])
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.evaluation.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.evaluation.stop_owned_robot"),
        patch("alohamini.apps.teleoperation.stop_owned_robot"),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        r1 = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy,
            dataset_name="bench_part1",
            model_name="ACT",
            suite_path=suite_file,
            output_dir=out_dir,
            input_fn=lambda _: next(prompts_run1),
        )
    assert r1["trial_count"] == 1
    first_rec = load_results_jsonl(out_dir / "results.jsonl")[0]
    assert first_rec.card_id == "T1-L0-01" and first_rec.sr == 0 and first_rec.score == 35.0

    # Second run with resume=True: automatically skips card 1 and runs only card 2.
    # Step-by-step fill-in wizard inputs: ready="", stage="4", violations="", grasp_retries="".
    prompts_run2 = iter(["", "4", "", ""])
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.evaluation.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.evaluation.stop_owned_robot"),
        patch("alohamini.apps.teleoperation.stop_owned_robot"),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        r2 = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy,
            dataset_name="bench_part2",
            model_name="ACT",
            suite_path=suite_file,
            output_dir=out_dir,
            resume=True,
            input_fn=lambda _: next(prompts_run2),
        )
    assert r2["trial_count"] == 2
    all_recs = load_results_jsonl(out_dir / "results.jsonl")
    assert [r.card_id for r in all_recs] == ["T1-L0-01", "T1-L0-02"]
    assert all_recs[1].sr == 1 and all_recs[1].score >= 70.0


def test_builtin_demo_refs_loaded_automatically():
    from alohamini.benchmark import load_builtin_demo_refs

    refs = load_builtin_demo_refs()
    assert set(refs.keys()) == {"T1", "T2", "T3", "T4", "T5", "T6"}
    for tid in ("T1", "T2", "T3", "T4", "T5", "T6"):
        assert refs[tid].status == "calibrated"
        assert refs[tid].path_metric_version == 2
        assert refs[tid].median_l_demo is not None and refs[tid].median_l_demo > 0
        pose = refs[tid].initial_pose
        assert pose is not None and len(pose) == 18
        assert pose["x.vel"] == 0.0 and pose["y.vel"] == 0.0 and pose["theta.vel"] == 0.0
        assert "lift_axis.height_mm" in pose
        assert 0.0 <= pose["lift_axis.height_mm"] <= 600.0
        for dim, val in pose.items():
            if dim.endswith("_gripper.pos"):
                assert 0.0 <= val <= 100.0
            elif dim.endswith(".pos"):
                assert -100.0 <= val <= 100.0
    assert refs["T1"].initial_pose["lift_axis.height_mm"] == pytest.approx(569.77, abs=0.1)
    assert refs["T2"].initial_pose["lift_axis.height_mm"] == pytest.approx(0.0, abs=0.01)
    assert refs["T6"].initial_pose["lift_axis.height_mm"] == pytest.approx(299.84, abs=0.1)
    assert refs["T2"].dataset_name == "wipe_whiteboard_01"
    assert [refs[k].median_l_demo for k in sorted(refs)] == [
        4.0453,
        9.1332,
        20.3860,
        14.9468,
        19.8740,
        5.7963,
    ]

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert main(["benchmark", "refs", "--format", "json"]) == 0
    parsed = json.loads(buf.getvalue())
    assert parsed["T1"]["dataset_name"] == "pickup_fixh_570mm_rgb"


def test_early_stop_event_terminates_run_evaluation_before_h_max():
    import threading

    from alohamini.apps.evaluation import run_evaluation

    clock = Clock()
    client = _ContextEvaluationClient(clock)
    names = state_names("alohamini2pro")
    policy = Mock()
    policy.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
    stop_event = threading.Event()
    calls = 0

    def select_action(snap):
        nonlocal calls
        calls += 1
        if calls >= 5:
            stop_event.set()
        return {name: snap.payload[name] for name in names}

    policy.select_action.side_effect = select_action
    with (
        patch("alohamini.apps.evaluation.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.evaluation.stop_owned_robot"),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        count = run_evaluation(
            client, policy, "alohamini2pro", fps=30, duration_s=45.0, stop_event=stop_event
        )
    # Stopped cleanly before submitting the 5th command (~0.13s) instead of running out full 45s!
    assert count == 4
    assert clock.now < 1.0


def test_task_picker_card_first_order_redo_and_multisession_append(tmp_path, monkeypatch):
    from alohamini.benchmark.runner import run_benchmark2pro

    clock = Clock()
    client = _ContextEvaluationClient(clock)
    names = state_names("alohamini2pro")
    policy = Mock()
    policy.task = "pick up the red bowl"
    policy.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
    policy.select_action.side_effect = lambda snap: {name: snap.payload[name] for name in names}

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "ws"))
    out_dir = tmp_path / "shared_model_out"

    # Session 1: No --benchmark-tasks -> interactive picker chooses "1" (T1), tier L2 (1 card),
    # repeats=2 card-first, triggers 'redo' on Round 1 then scores both repeats cleanly!
    # Also uses built-in demo_refs_v1.json automatically (T1 L_demo = 4.0453)!
    # Inputs: picker="1", ready="", stage="redo",
    #         ready="", stage="4", viol="", retry="",
    #         ready="", stage="3", viol="", retry=""
    sess1_inputs = iter(["1", "", "redo", "", "4", "", "", "", "3", "", ""])
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.evaluation.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.evaluation.stop_owned_robot"),
        patch("alohamini.apps.teleoperation.stop_owned_robot"),
        # Patch run_evaluation to avoid waiting full H_max in mocked clock test.
        patch("alohamini.apps.evaluation.run_evaluation", return_value=6) as mock_eval,
        contextlib.redirect_stdout(io.StringIO()),
    ):
        r1 = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy,
            dataset_name="sess1_t1",
            model_name="ACT",
            tiers=["L2"],
            repeats=2,
            order="card",
            output_dir=out_dir,
            input_fn=lambda _: next(sess1_inputs),
        )
    # 3 total eval calls (1 redo + 2 kept), only 2 kept records in results.jsonl!
    assert mock_eval.call_count == 3
    assert r1["trial_count"] == 2
    recs1 = load_results_jsonl(out_dir / "results.jsonl")
    assert [(r.card_id, r.round_index) for r in recs1] == [("T1-L2-01", 1), ("T1-L2-01", 2)]
    # Built-in T1 L_demo loaded automatically without --benchmark-refs!
    assert recs1[0].l_demo == pytest.approx(4.0453, abs=1e-4)

    # Session 2: Separate single-task checkpoint runs T3-L2 into the SAME output_dir
    # WITHOUT --benchmark-resume -> MUST preserve Session 1's T1 records (never overwrite!).
    # Step-by-step inputs: ready="", stage="4", violations="", grasp_retries=""
    sess2_inputs = iter(["", "4", "", ""])
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.evaluation.stop_owned_robot"),
        patch("alohamini.apps.teleoperation.stop_owned_robot"),
        patch("alohamini.apps.evaluation.run_evaluation", return_value=8),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        r2 = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy,
            dataset_name="sess2_t3",
            model_name="ACT",
            tasks=["T3"],
            tiers=["L2"],
            repeats=1,
            output_dir=out_dir,
            input_fn=lambda _: next(sess2_inputs),
        )
    assert r2["trial_count"] == 3
    all_recs = load_results_jsonl(out_dir / "results.jsonl")
    assert [(r.card_id, r.round_index) for r in all_recs] == [
        ("T1-L2-01", 1),
        ("T1-L2-01", 2),
        ("T3-L2-01", 1),
    ]
    assert all_recs[2].l_demo == pytest.approx(20.386, abs=1e-4)


def test_minimal_cli_and_suite_imports_stay_stdlib_only():
    import subprocess
    import sys

    code = (
        "import sys; "
        "from alohamini.benchmark import default_cards, load_builtin_demo_refs; "
        "import alohamini.benchmark.checkpoints, alohamini.benchmark.session, "
        "alohamini.benchmark.manifest, alohamini.benchmark.wizard, alohamini.benchmark.runner; "
        "assert len(default_cards()) == 40; "
        "assert len(load_builtin_demo_refs()) == 6; "
        "heavy = [m for m in ('cv2', 'numpy', 'pyarrow', 'torch') if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_drop_frame_monotonic_timing_and_gripper_retry_estimation(tmp_path):
    from alohamini.benchmark import estimate_gripper_retries

    # 30 Hz nominal, 60 frames = 2.0 s of frame_duration_s,
    # but real safety.jsonl monotonic clock spans 4.0 s (50% dropped frames!).
    n = 60
    ep = np.zeros((n, 18), dtype=np.float32)
    # Gripper left (idx 6): closed (10) -> open (80) -> close (20) -> open (80) -> close (15) -> 2!
    # re-opens (80) for 10 frames, closes again (15) for 10 frames, opens (85) -> 2 grasp cycles!
    ep[:, 6] = 10.0
    ep[5:15, 6] = 80.0
    ep[15:25, 6] = 20.0
    ep[25:35, 6] = 80.0
    ep[35:45, 6] = 15.0
    ep[45:60, 6] = 85.0

    ds_dir = _write_synthetic_alohamini_dataset(tmp_path / "drop_ds", [ep], fps=30)
    # Overwrite safety.jsonl with real wall timestamps spanning 4.0 s despite only 60 frames!
    ep_dir = ds_dir / "episodes" / "episode_000000"
    safety_lines = []
    for i in range(n):
        t_real = 1000.0 + (4.0 * i) / (n - 1)
        safety_lines.append(
            json.dumps(
                {
                    "episode_index": 0,
                    "frame_index": i,
                    "host_timing": {"state_sample_monotonic_s": t_real},
                    "safety": {"joint_hold_events": 0},
                }
            )
        )
    (ep_dir / "safety.jsonl").write_text("\n".join(safety_lines) + "\n", encoding="utf-8")

    m = extract_episode_metrics(ds_dir, 0, task_id="T1", target_count=1)
    assert m.timing_source == "safety_monotonic"
    assert m.duration_s == pytest.approx(4.0, abs=0.02)
    assert m.frame_duration_s == pytest.approx(2.0, abs=0.02)
    assert m.grasp_attempts == 2
    assert m.auto_retries == 1

    # T2 whiteboard returns (None, None) for gripper retries.
    names = state_names("alohamini2pro")
    assert estimate_gripper_retries(ep, names, [None] * 18, 30.0, task_id="T2") == (None, None)


def test_stdlib_xlsx_export_and_add_result_backfill(tmp_path):
    import zipfile

    out_dir = tmp_path / "backfill_out"
    with contextlib.redirect_stdout(io.StringIO()):
        rc1 = main(
            [
                "benchmark",
                "add-result",
                str(out_dir),
                "--model-name",
                "SmolVLA",
                "--card",
                "T1-L0-01",
                "--round",
                "1",
                "--stage",
                "S4",
                "--time",
                "8.5",
                "--path-length",
                "3.5",
                "--retries",
                "0",
            ]
        )
        rc2 = main(
            [
                "benchmark",
                "add-result",
                str(out_dir),
                "--model-name",
                "SmolVLA",
                "--card",
                "T3-L0-01",
                "--round",
                "1",
                "--stage",
                "S3",
                "--time",
                "65.0",
                "--completed-items",
                "2",
            ]
        )
    assert rc1 == 0 and rc2 == 0
    recs = load_results_jsonl(out_dir / "results.jsonl")
    assert len(recs) == 2
    assert recs[0].sr == 1 and recs[0].l_demo == pytest.approx(4.0453, abs=1e-4)
    assert recs[1].sr == 0 and recs[1].score == 45.0

    xlsx = out_dir / "summary.xlsx"
    assert xlsx.is_file()
    with zipfile.ZipFile(xlsx) as zf:
        names = set(zf.namelist())
        assert {
            "[Content_Types].xml",
            "xl/workbook.xml",
            "xl/styles.xml",
            "xl/worksheets/sheet1.xml",
            "xl/worksheets/sheet2.xml",
            "xl/worksheets/sheet3.xml",
        }.issubset(names)
        s2_xml = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
        assert "T1-L0-01" in s2_xml and "T3-L0-01" in s2_xml
        assert "<v>4.0453</v>" in s2_xml and "<v>20.386</v>" in s2_xml

    # Report --xlsx-output also writes valid xlsx cleanly.
    merged_xlsx = tmp_path / "merged.xlsx"
    with contextlib.redirect_stdout(io.StringIO()):
        rc3 = main(
            [
                "benchmark",
                "report",
                str(out_dir / "results.jsonl"),
                "--xlsx-output",
                str(merged_xlsx),
            ]
        )
    assert rc3 == 0 and merged_xlsx.is_file()


def test_auto_reset_runs_real_fixed_restore_and_converges(tmp_path, monkeypatch):
    """Exercise REAL unmocked alohamini.fixed.restore() + validate() against a simulated client."""
    from alohamini.benchmark.runner import run_benchmark2pro

    clock = Clock()

    class TrackingResetClient(_ContextEvaluationClient):
        def read(self, *, include_images=False):
            # Advance clock slightly on each poll so fresh-request checks pass.
            self.clock.sleep(0.02)
            return super().read(include_images=include_images)

        def send_command(self, action, *, based_on):
            submitted = super().send_command(action, based_on=based_on)
            # Simulate actuators tracking commanded ramp targets.
            for k, v in action.items():
                if k in self.state.payload:
                    self.state.payload[k] = float(v)
            return submitted

    client = TrackingResetClient(clock)
    names = state_names("alohamini2pro")
    initial_pan = float(client.state.payload["arm_left_shoulder_pan.pos"])
    initial_lift = float(client.state.payload["lift_axis.height_mm"])

    policy = Mock()
    policy.task = "init"
    policy.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
    policy.select_action.side_effect = lambda snap: {name: snap.payload[name] for name in names}

    def fake_run_eval(cli, *_args, **_kwargs):
        # Displace arm and lift during episode 1 so real fixed.restore() must actively ramp back!
        cli.state.payload["arm_left_shoulder_pan.pos"] = initial_pan + 8.0
        cli.state.payload["lift_axis.height_mm"] = initial_lift + 12.0
        return 5

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "ws"))
    out_dir = tmp_path / "reset_out"
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", side_effect=fake_run_eval),
        patch("alohamini.fixed.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.teleoperation.stop_owned_robot") as stop_reset,
        contextlib.redirect_stdout(stdout_buf),
        contextlib.redirect_stderr(stderr_buf),
    ):
        res = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy,
            dataset_name="auto_reset_real_restore_ds",
            model_name="ACT",
            card_ids=["T1-L0-01", "T1-L0-02"],
            auto_reset=True,
            output_dir=out_dir,
            non_interactive=True,
            judge_fn=lambda card, metrics, cv: {"stage": "S3", "notes": "sim-judge"},
        )
    # Zero fallback error from real fixed.validate / fixed.restore, and confirmed ready!
    assert "自动平滑复位未完成" not in stderr_buf.getvalue()
    assert "Unsupported fixed-dimension configuration" not in stderr_buf.getvalue()
    assert "Fixed targets ready" in stdout_buf.getvalue()
    # Real multi-step ramp commands converged to T1 dataset initial_pose before BOTH episodes!
    assert len(client.sent) >= 10
    last_reset_cmd = client.sent[-1][1]
    assert last_reset_cmd["arm_left_shoulder_pan.pos"] == pytest.approx(-2.0, abs=0.5)
    assert last_reset_cmd["lift_axis.height_mm"] == pytest.approx(569.77, abs=0.5)
    # Post-restore measured hold cleanup MUST run once per episode (Ep1 + Ep2 = 2 calls)!
    assert stop_reset.call_count == 2
    stop_reset.assert_any_call(client, "alohamini2pro", client.sent[-1][2])
    # judge_fn scored both episodes honestly as S3 (clean_failure, SR=0) without fabricating S4!
    assert res["trial_count"] == 2 and res["pending_count"] == 0
    recs = load_results_jsonl(out_dir / "results.jsonl")
    assert all(r.sr == 0 and r.stage == "S3" and r.timing_source == "wall_clock" for r in recs)

    # auto_reset=False MUST NOT call _capture_initial_reset_config unnecessarily!
    clock2 = Clock()
    client2 = _ContextEvaluationClient(clock2)
    with (
        patch("alohamini.client.HostClient", return_value=client2),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock2.now),
        patch("alohamini.apps.evaluation.run_evaluation", return_value=3),
        patch("alohamini.benchmark.runner._capture_initial_reset_config") as capture_mock,
        contextlib.redirect_stdout(io.StringIO()),
    ):
        run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy,
            dataset_name="no_auto_reset_ds",
            model_name="ACT",
            card_ids=["T1-L0-01"],
            auto_reset=False,
            output_dir=tmp_path / "no_reset_out",
            non_interactive=True,
        )
    capture_mock.assert_not_called()


def test_t2_non_interactive_zero_action_and_live_post_retract_photo(tmp_path, monkeypatch):
    """Verify G3 zero-action T2 gets zero free points, and non-interactive T2 uses retract photo."""
    import cv2

    from alohamini.benchmark.runner import run_benchmark2pro

    strokes = [((60, 70), (260, 70), (20, 20, 20)), ((60, 140), (260, 140), (20, 20, 20))]
    dirty_bgr = _make_whiteboard_image(strokes=strokes)
    clean_bgr = _make_whiteboard_image(strokes=[])
    dirty_rgb = cv2.cvtColor(dirty_bgr, cv2.COLOR_BGR2RGB)
    clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
    names = state_names("alohamini2pro")
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "ws"))

    # Case A: Zero-action policy on T2 (clearance = 0.0, l_actual = 0.0) in non-interactive mode.
    # MUST NOT fabricate S2 (25 free points)! Must go to pending_annotations.jsonl with r=0.0.
    clock_a = Clock()

    class StaticDirtyPhotoClient(_ContextEvaluationClient):
        def read(self, *, include_images=False):
            self.clock.sleep(0.02)
            snap = super().read(include_images=include_images)
            if include_images:
                snap.images = {"left_wrist": clean_rgb, "forward": dirty_rgb}
            return snap

    client_a = StaticDirtyPhotoClient(clock_a)
    policy_a = Mock()
    policy_a.task = "wipe"
    policy_a.robot_metadata = copy.deepcopy(client_a.state.payload["_robot_metadata"])
    policy_a.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}

    def zero_motion_eval(_cli, _pol, _rm, *, dataset=None, **_kw):
        from alohamini.datasets.record import motor_feedback_frame

        # Dataset records zero joint motion (L_actual = 0.0).
        if dataset is not None:
            fb = motor_feedback_frame(dataset.features, {})
            for _ in range(4):
                dataset.add_frame(
                    {"observation.state": [0.0] * len(names), "action": [0.0] * len(names), **fb},
                    {},
                    {},
                )
        return 4

    out_a = tmp_path / "t2_zero_out"
    with (
        patch("alohamini.client.HostClient", return_value=client_a),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock_a.now),
        patch("alohamini.fixed.time.monotonic", side_effect=lambda: clock_a.now),
        patch("alohamini.fixed.time.sleep", side_effect=clock_a.sleep),
        patch("alohamini.apps.teleoperation.stop_owned_robot"),
        patch("alohamini.apps.evaluation.run_evaluation", side_effect=zero_motion_eval),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        res_a = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy_a,
            dataset_name="t2_zero_ds",
            model_name="ZeroPol",
            card_ids=["T2-L0-01"],
            auto_reset=True,
            output_dir=out_a,
            non_interactive=True,
        )
    assert res_a["trial_count"] == 0 and res_a["pending_count"] == 1
    assert not (out_a / "results.jsonl").exists()
    pending_a = [
        json.loads(line)
        for line in (out_a / "pending_annotations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(pending_a) == 1
    assert pending_a[0]["stage"] is None and pending_a[0]["status"] == "pending_judgment"
    assert pending_a[0]["clearance_ratio"] == pytest.approx(0.0, abs=0.05)

    # Case B: Non-interactive T2 with real arm motion + unobstructed post-retract live photo!
    # Dataset boundary frames remain dirty (simulating arm occlusion before retract), while
    # client.read(include_images=True) returns clean_rgb AFTER _reset_robot_to_initial retracts!
    clock_b = Clock()

    class RetractPhotoClient(_ContextEvaluationClient):
        def __init__(self, clk):
            super().__init__(clk)
            self.wiped = False
            self.retracted = False

        def read(self, *, include_images=False):
            snap = super().read(include_images=include_images)
            if include_images:
                snap.images = {
                    "forward": clean_rgb if (self.wiped and self.retracted) else dirty_rgb
                }
            return snap

        def send_command(self, action, *, based_on):
            submitted = super().send_command(action, based_on=based_on)
            # T2 dataset initial_pose arm_left_shoulder_pan.pos is -15.08.
            if self.wiped and abs(self.state.payload["arm_left_shoulder_pan.pos"] - (-15.08)) < 1.0:
                self.retracted = True
            return submitted

    client_b = RetractPhotoClient(clock_b)
    policy_b = Mock()
    policy_b.task = "wipe"
    policy_b.robot_metadata = copy.deepcopy(client_b.state.payload["_robot_metadata"])
    policy_b.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}

    def moving_wipe_eval(cli, _pol, _rm, *, dataset=None, **_kw):
        from alohamini.datasets.record import motor_feedback_frame

        cli.state.payload["arm_left_shoulder_pan.pos"] = 6.0
        cli.wiped = True
        cli.retracted = False
        if dataset is not None:
            fb = motor_feedback_frame(dataset.features, {})
            for step in range(4):
                st = [0.0] * len(names)
                st[0] = float(step * 2.0)
                dataset.add_frame({"observation.state": st, "action": st, **fb}, {}, {})
        return 4

    out_b = tmp_path / "t2_retract_out"
    with (
        patch("alohamini.client.HostClient", return_value=client_b),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock_b.now),
        patch("alohamini.fixed.time.monotonic", side_effect=lambda: clock_b.now),
        patch("alohamini.fixed.time.sleep", side_effect=clock_b.sleep),
        patch("alohamini.apps.teleoperation.stop_owned_robot"),
        patch("alohamini.apps.evaluation.run_evaluation", side_effect=moving_wipe_eval),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        res_b = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy_b,
            dataset_name="t2_retract_ds",
            model_name="WipePol",
            card_ids=["T2-L0-01"],
            auto_reset=True,
            output_dir=out_b,
            non_interactive=True,
        )
    assert client_b.retracted is True
    assert res_b["trial_count"] == 1 and res_b["pending_count"] == 0
    recs_b = load_results_jsonl(out_b / "results.jsonl")
    assert recs_b[0].sr == 1 and recs_b[0].stage == "S4" and recs_b[0].clearance_ratio >= 0.90


def test_non_interactive_resume_pending_dedup_and_null_safe_score_merge(tmp_path, monkeypatch):
    """Verify --benchmark-resume skips pending cards, upserts dedup, and score-dataset merges."""
    from alohamini.benchmark.runner import backfill_result, run_benchmark2pro, score_saved_dataset

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "ws"))
    out_dir = tmp_path / "shared_out"
    names = state_names("alohamini2pro")

    # Pre-seed out_dir with an already-scored T2 result that score_saved_dataset MUST preserve.
    backfill_result(
        out_dir,
        model_name="ACT",
        card_id="T2-L0-01",
        stage="S4",
        t_actual_s=28.0,
        l_actual=8.5,
        clearance_ratio=0.94,
    )

    clock = Clock()
    client = _ContextEvaluationClient(clock)
    policy = Mock()
    policy.task = "pick"
    policy.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
    policy.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}

    def record_eval(_cli, _pol, _rm, *, dataset=None, **_kw):
        from alohamini.datasets.record import motor_feedback_frame

        if dataset is not None:
            fb = motor_feedback_frame(dataset.features, {})
            for step in range(4):
                st = [0.0] * len(names)
                st[0] = float(step * 1.5)
                dataset.add_frame({"observation.state": st, "action": st, **fb}, {}, {})
        return 4

    # Run 1: T1-L0-01 -> creates 1 pending annotation.
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", side_effect=record_eval) as eval1,
        contextlib.redirect_stdout(io.StringIO()),
    ):
        r1 = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy,
            dataset_name="pending_ds_1",
            model_name="ACT",
            card_ids=["T1-L0-01"],
            auto_reset=False,
            output_dir=out_dir,
            non_interactive=True,
        )
    assert eval1.call_count == 1 and r1["pending_count"] == 1

    # Run 2 (resume=True) on [T1-L0-01, T1-L0-02]: MUST skip pending T1-L0-01!
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", side_effect=record_eval) as eval2,
        contextlib.redirect_stdout(io.StringIO()),
    ):
        r2 = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy,
            dataset_name="pending_ds_2",
            model_name="ACT",
            card_ids=["T1-L0-01", "T1-L0-02"],
            auto_reset=False,
            output_dir=out_dir,
            non_interactive=True,
            resume=True,
        )
    assert eval2.call_count == 1 and r2["pending_count"] == 2

    # Run 3 (resume=False) on [T1-L0-01]: MUST upsert in place (still 2 unique rows, no dups).
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", side_effect=record_eval),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        r3 = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy,
            dataset_name="pending_ds_3",
            model_name="ACT",
            card_ids=["T1-L0-01"],
            auto_reset=False,
            output_dir=out_dir,
            non_interactive=True,
            resume=False,
        )
    assert r3["pending_count"] == 2
    pending_rows = [
        json.loads(line)
        for line in (out_dir / "pending_annotations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["card_id"] for row in pending_rows] == ["T1-L0-01", "T1-L0-02"]

    # Score pending_ds_2 (episode 0 = T1-L0-02) with explicit JSON nulls in optional fields!
    null_ann = tmp_path / "null_fields_ann.jsonl"
    null_ann.write_text(
        json.dumps(
            {
                "episode_index": 0,
                "card_id": "T1-L0-02",
                "model_name": "ACT",
                "round_index": None,
                "stage": "S4",
                "t_actual_s": None,
                "l_actual": None,
                "l_demo": None,
                "retries": None,
                "timing_source": None,
                "safety_violation": None,
                "task_violations": None,
                "total_items": None,
                "source": None,
                "notes": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ds2 = tmp_path / "ws" / "datasets" / "pending_ds_2"
    merged = score_saved_dataset(ds2, null_ann, output_dir=out_dir)
    # Pre-existing T2-L0-01 result MUST be preserved alongside newly scored T1-L0-02!
    assert merged["trial_count"] == 2
    final_recs = load_results_jsonl(out_dir / "results.jsonl")
    assert {r.card_id for r in final_recs} == {"T2-L0-01", "T1-L0-02"}
    t1_rec = next(r for r in final_recs if r.card_id == "T1-L0-02")
    assert t1_rec.sr == 1
    assert t1_rec.l_actual is not None and t1_rec.l_actual > 0
    assert t1_rec.l_demo == pytest.approx(4.0453, abs=1e-4)
    assert t1_rec.timing_source in ("safety_monotonic", "parquet_timestamp", "parquet_frames")


def test_reset_finishes_strictly_before_inference_and_excludes_prep_from_timing(
    tmp_path, monkeypatch
):
    """Prove reset completes BEFORE inference on Ep1 & Ep2 and prep time is excluded from T."""
    import alohamini.fixed as fixed_mod
    from alohamini.benchmark.runner import run_benchmark2pro

    clock = Clock()
    client = _ContextEvaluationClient(clock)
    # Deliberately start far away from T1 dataset initial_pose (lift=100 vs 569.77, pan=30 vs -2).
    client.state.payload["arm_left_shoulder_pan.pos"] = 30.0
    client.state.payload["lift_axis.height_mm"] = 100.0
    names = state_names("alohamini2pro")

    events: list[str] = []
    orig_restore = fixed_mod.restore

    def tracked_restore(*args, **kwargs):
        events.append("restore_start")
        res = orig_restore(*args, **kwargs)
        events.append("restore_end")
        return res

    policy = Mock()
    policy.task = "init"
    policy.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])

    def on_policy_reset():
        # By the time policy.reset() runs, robot MUST ALREADY be at T1 dataset initial_pose!
        assert client.state.payload["lift_axis.height_mm"] == pytest.approx(569.77, abs=2.0)
        assert client.state.payload["arm_left_shoulder_pan.pos"] == pytest.approx(-2.0, abs=2.0)
        events.append("policy_reset")

    def on_select_action(snap):
        if not events or events[-1] != "select_action":
            events.append("select_action")
        # Move arm slightly during inference so Ep2 also has to actively reset back.
        out = {n: snap.payload[n] for n in names}
        out["arm_left_shoulder_pan.pos"] = 15.0
        return out

    policy.reset.side_effect = on_policy_reset
    policy.select_action.side_effect = on_select_action

    # Short suite (0.2s episodes) + 15s artificial internal prep delay before on_episode_start!
    short_cards = []
    for c in filter_cards(card_ids=["T1-L0-01", "T1-L0-02"]):
        d = c.to_dict()
        d["h_max_s"] = 0.2
        d["t_demo_s"] = 0.05
        short_cards.append(d)
    suite_file = tmp_path / "order_suite.json"
    suite_file.write_text(json.dumps({"version": "test", "cards": short_cards}), encoding="utf-8")
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "ws"))
    out_dir = tmp_path / "order_out"

    from alohamini.apps.evaluation import run_evaluation as real_run_evaluation

    def delayed_prep_eval(*args, **kwargs):
        # Simulate 15s internal fixed.restore / warmup before run_evaluation starts its clock!
        clock.sleep(15.0)
        return real_run_evaluation(*args, **kwargs)

    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.restore", side_effect=tracked_restore),
        patch("alohamini.fixed.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.evaluation.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.time.sleep", side_effect=clock.sleep),
        patch("alohamini.benchmark.runner.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", side_effect=delayed_prep_eval),
        patch("alohamini.apps.evaluation.stop_owned_robot"),
        patch("alohamini.apps.teleoperation.stop_owned_robot"),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy,
            dataset_name="order_timing_ds",
            model_name="ACT",
            suite_path=suite_file,
            auto_reset=True,
            output_dir=out_dir,
            non_interactive=True,
            judge_fn=lambda card, metrics, cv: {"stage": "S4"},
        )

    # Strictly: reset_start -> reset_end -> policy_reset -> select_action on BOTH Ep1 and Ep2!
    assert events == [
        "restore_start",
        "restore_end",
        "policy_reset",
        "select_action",
        "restore_start",
        "restore_end",
        "policy_reset",
        "select_action",
    ]
    # Pre-eval 15.0s prep delay MUST NOT contaminate T_actual (episode duration is only 0.2s)!
    recs = load_results_jsonl(out_dir / "results.jsonl")
    assert len(recs) == 2
    assert all(r.t_actual_s <= 0.25 for r in recs)


def test_step_by_step_judgment_wizard_and_startup_repeat_prompt(tmp_path, monkeypatch):
    """Test startup repeat prompt (repeats=None) and fill-in-the-blank per-task wizard."""
    from alohamini.benchmark.runner import run_benchmark2pro

    clock = Clock()
    client = _ContextEvaluationClient(clock)
    names = state_names("alohamini2pro")
    policy = Mock()
    policy.task = "init"
    policy.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
    policy.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "ws"))
    out_dir = tmp_path / "wizard_out"

    # repeats=None triggers interactive repeat question -> user enters "2" -> runs 2 rounds on T3!
    # Round 1: ready="", stage="3" -> multi-item k="2" -> violations="" (0) -> grasp retries="1"
    # Round 2: ready="", stage="0" -> violations="" (0) (skips k and grasp retries!)
    wizard_inputs = iter(["2", "", "3", "2", "", "1", "", "0", ""])
    stdout_buf = io.StringIO()
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", return_value=5),
        contextlib.redirect_stdout(stdout_buf),
    ):
        res = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy,
            dataset_name="wizard_t3_ds",
            model_name="ACT",
            card_ids=["T3-L0-01"],
            repeats=None,
            auto_reset=False,
            output_dir=out_dir,
            input_fn=lambda _: next(wizard_inputs),
        )
    assert res["trial_count"] == 2
    out_txt = stdout_buf.getvalue()
    # Task-specific T3 rubric printed cleanly before prompt!
    assert "拼块" in out_txt
    recs = load_results_jsonl(out_dir / "results.jsonl")
    assert [(r.round_index, r.stage, r.completed_items, r.retries) for r in recs] == [
        (1, "S3", 2, 1),
        (2, "S0", None, 0),
    ]
    assert recs[0].score == 45.0 and recs[1].score == 0.0


def test_benchmark_manifest_hot_swaps_policies_and_per_task_initial_poses(tmp_path, monkeypatch):
    """Test --benchmark-manifest switching per-task policies, fixed dims, and dataset poses."""
    from alohamini.benchmark.runner import load_benchmark_manifest, run_benchmark2pro

    clock = Clock()
    client = _ContextEvaluationClient(clock)
    names = state_names("alohamini2pro")
    meta = copy.deepcopy(client.state.payload["_robot_metadata"])

    pol_t1 = Mock()
    pol_t1.task = "t1"
    pol_t1.asynchronous = True
    pol_t1.robot_metadata = copy.deepcopy(meta)
    # Simulate --fixed-current arm_right on T1: right shoulder pan locked at +12.0!
    pol_t1.fixed_dimensions = {
        "version": 1,
        "targets": {"arm_right_shoulder_pan.pos": 12.0},
    }
    pol_t1.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}

    pol_t6 = Mock()
    pol_t6.task = "t6"
    pol_t6.asynchronous = False
    pol_t6.robot_metadata = copy.deepcopy(meta)
    pol_t6.fixed_dimensions = None
    pol_t6.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}

    seen_eval_policies: list[tuple[str, float, float]] = []

    def inspect_eval(cli, pol, _rm, **_kw):
        seen_eval_policies.append(
            (
                pol.task,
                float(cli.state.payload["lift_axis.height_mm"]),
                float(cli.state.payload["arm_right_shoulder_pan.pos"]),
            )
        )
        return 4

    manifest_file = tmp_path / "run.json"
    manifest_file.write_text(
        json.dumps(
            {
                "model_name": "ACT_PerTask",
                "tasks": {
                    "T1": {"policy": "dummy:t1"},
                    "T6": {"policy": "dummy:t6"},
                },
            }
        ),
        encoding="utf-8",
    )
    factory_map = {"dummy:t1": lambda: pol_t1, "dummy:t6": lambda: pol_t6}
    with patch(
        "alohamini.benchmark.runner._resolve_policy_factory",
        side_effect=lambda spec: factory_map[spec] if isinstance(spec, str) else spec,
    ):
        loaded = load_benchmark_manifest(manifest_file)
    assert loaded["model_name"] == "ACT_PerTask"

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "ws"))
    out_dir = tmp_path / "manifest_out"
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.fixed.time.sleep", side_effect=clock.sleep),
        patch("alohamini.apps.teleoperation.stop_owned_robot"),
        patch("alohamini.apps.evaluation.run_evaluation", side_effect=inspect_eval),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        res = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            task_policy_factories=loaded["task_policy_factories"],
            manifest_initial_poses=loaded["task_initial_poses"],
            dataset_name="manifest_swap_ds",
            model_name=loaded["model_name"],
            card_ids=["T1-L0-01", "T6-L0-01"],
            auto_reset=True,
            output_dir=out_dir,
            non_interactive=True,
            judge_fn=lambda card, metrics, cv: {"stage": "S4"},
        )
    assert res["trial_count"] == 2
    # pol_t1 was closed cleanly when swapping to T6!
    assert pol_t1.close.call_count >= 1
    assert len(seen_eval_policies) == 2
    # T1 started at T1 dataset lift (569.77) while respecting pol_t1's fixed arm_right pan (+12.0)!
    assert "bowl" in seen_eval_policies[0][0].lower()
    assert seen_eval_policies[0][1] == pytest.approx(569.77, abs=1.0)
    assert seen_eval_policies[0][2] == pytest.approx(12.0, abs=1.0)
    # T6 switched to T6 dataset lift (299.84) and T6 dataset arm_right pan (-1.83)!
    assert seen_eval_policies[1][1] == pytest.approx(299.84, abs=1.0)
    assert seen_eval_policies[1][2] == pytest.approx(-1.83, abs=1.0)


def test_auditor_p0_p1_regressions(tmp_path, monkeypatch):
    """Hard regression tests for all P0/P1/P2 audit findings."""
    from alohamini.benchmark.runner import (
        _parse_init_pose_override,
        _prompt_episode_judgment,
        load_benchmark_manifest,
        run_benchmark2pro,
    )

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "ws"))
    names = state_names("alohamini2pro")

    # P0-1: --fixed-current MUST bind AFTER reset to the task dataset pose, NEVER to startup pose!
    clock1 = Clock()
    client1 = _ContextEvaluationClient(clock1)
    client1.state.payload["arm_right_shoulder_pan.pos"] = 45.0
    client1.state.payload["lift_axis.height_mm"] = 100.0
    bound_snapshots: list[tuple[float, float]] = []

    policy1 = Mock()
    policy1.task = "t1"
    policy1.fixed_dimensions = None
    policy1.fixed_current = ["arm_right", "base"]
    policy1.robot_metadata = copy.deepcopy(client1.state.payload["_robot_metadata"])
    policy1.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}

    def fake_bind_fixed_current(snap, _client_id):
        bound_snapshots.append(
            (
                float(snap.payload["arm_right_shoulder_pan.pos"]),
                float(snap.payload["lift_axis.height_mm"]),
            )
        )

    policy1.bind_fixed_current = fake_bind_fixed_current
    with (
        patch("alohamini.client.HostClient", return_value=client1),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock1.now),
        patch("alohamini.fixed.time.monotonic", side_effect=lambda: clock1.now),
        patch("alohamini.fixed.time.sleep", side_effect=clock1.sleep),
        patch("alohamini.benchmark.runner.time.monotonic", side_effect=lambda: clock1.now),
        patch("alohamini.benchmark.runner.time.sleep", side_effect=clock1.sleep),
        patch("alohamini.apps.teleoperation.stop_owned_robot"),
        patch("alohamini.apps.evaluation.run_evaluation", return_value=4),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy1,
            dataset_name="p01_ds",
            model_name="ACT",
            card_ids=["T1-L0-01"],
            auto_reset=True,
            output_dir=tmp_path / "p01_out",
            non_interactive=True,
            judge_fn=lambda c, m, cv: {"stage": "S4"},
        )
    assert len(bound_snapshots) == 1
    assert bound_snapshots[0][0] == pytest.approx(-0.56, abs=1.0)
    assert bound_snapshots[0][1] == pytest.approx(569.77, abs=1.0)

    # P0-2: T2 safety e-stop MUST skip post-episode auto-retract!
    clock2 = Clock()
    client2 = _ContextEvaluationClient(clock2)
    policy2 = Mock()
    policy2.task = "t2"
    policy2.fixed_dimensions = None
    policy2.robot_metadata = copy.deepcopy(client2.state.payload["_robot_metadata"])
    policy2.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}

    class FakeSafetyWatcher:
        def __init__(self, *_a, **_kw):
            self.reason = "safety"

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    with (
        patch("alohamini.client.HostClient", return_value=client2),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock2.now),
        patch("alohamini.benchmark.runner._EpisodeHotkeyWatcher", FakeSafetyWatcher),
        patch("alohamini.benchmark.runner._reset_robot_to_initial", return_value=True) as rst_mock,
        patch("alohamini.apps.evaluation.run_evaluation", return_value=2),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy2,
            dataset_name="p02_ds",
            model_name="ACT",
            card_ids=["T2-L0-01"],
            auto_reset=True,
            output_dir=tmp_path / "p02_out",
            non_interactive=True,
        )
    # Pre-episode reset ran ONCE; post-episode T2 retract MUST NOT run after safety e-stop!
    assert rst_mock.call_count == 1
    assert load_results_jsonl(tmp_path / "p02_out" / "results.jsonl")[0].safety_violation == 1

    # P0-3: Reset failure in non-interactive mode MUST abort instead of starting inference!
    clock3 = Clock()
    client3 = _ContextEvaluationClient(clock3)
    with (
        patch("alohamini.client.HostClient", return_value=client3),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock3.now),
        patch("alohamini.benchmark.runner._reset_robot_to_initial", return_value=False),
        patch("alohamini.apps.evaluation.run_evaluation") as eval_never,
        contextlib.redirect_stdout(io.StringIO()),
        pytest.raises(RuntimeError, match="Auto-reset failed"),
    ):
        run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy2,
            dataset_name="p03_ds",
            model_name="ACT",
            card_ids=["T1-L0-01"],
            auto_reset=True,
            output_dir=tmp_path / "p03_out",
            non_interactive=True,
        )
    eval_never.assert_not_called()

    # P1-1: Manifest coerces temporal_ensemble_coeff="none" -> None & resolves relative paths!
    ckpt_dir = tmp_path / "rel_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "policy.json").write_text("{}", encoding="utf-8")
    seen_builder: list[dict] = []

    def fake_builder(ckpt_path, *, ckpt_device=None, ckpt_overrides=None):
        seen_builder.append({"ckpt": ckpt_path, "device": ckpt_device, "ov": ckpt_overrides})
        return lambda: policy2

    m_file = tmp_path / "m_coerce.json"
    m_file.write_text(
        json.dumps(
            {
                "defaults": {"temporal_ensemble_coeff": "none", "calibration_mode": None},
                "tasks": {"T1": {"checkpoint": "rel_ckpt", "fixed_dataset": "sub/ds"}},
            }
        ),
        encoding="utf-8",
    )
    load_benchmark_manifest(m_file, checkpoint_factory_builder=fake_builder)
    assert seen_builder[0]["ov"]["temporal_ensemble_coeff"] is None
    assert "calibration_mode" not in seen_builder[0]["ov"]
    assert seen_builder[0]["ov"]["fixed_dataset"] == str((tmp_path / "sub/ds").resolve())

    # P1-5 & P2-3: Out-of-range shortcut re-prompts, and T2 manual "1%" parses as 0.01!
    with pytest.raises(ValueError, match="completed_items"):
        parse_operator_tag("s3 k=4/3", default_total_items=3)
    with pytest.raises(ValueError, match="non-negative"):
        parse_operator_tag("s4 v=-1")

    t2_card = filter_cards(card_ids=["T2-L0-01"])[0]
    t2_inputs = iter(["2", "1%", ""])
    with contextlib.redirect_stdout(io.StringIO()):
        parsed_t2, redo_t2 = _prompt_episode_judgment(
            lambda _: next(t2_inputs),
            card=t2_card,
            round_idx=1,
            repeats=1,
            t_actual=20.0,
            l_actual=5.0,
            auto_clearance=None,
            auto_retries=None,
            early_reason=None,
        )
    assert not redo_t2 and parsed_t2["clearance_ratio"] == pytest.approx(0.01, abs=1e-6)

    # P1-6: 0-frame episode MUST record episode_index=None (never colliding with card 2's ep 0)!
    clock6 = Clock()
    client6 = _ContextEvaluationClient(clock6)
    call_n = 0

    def zero_then_four(_cli, _pol, _rm, *, dataset=None, **_kw):
        nonlocal call_n
        from alohamini.datasets.record import motor_feedback_frame

        call_n += 1
        if call_n == 2 and dataset is not None:
            fb = motor_feedback_frame(dataset.features, {})
            for step in range(4):
                st = [0.0] * len(names)
                st[0] = float(step)
                dataset.add_frame({"observation.state": st, "action": st, **fb}, {}, {})
            return 4
        return 0

    with (
        patch("alohamini.client.HostClient", return_value=client6),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock6.now),
        patch("alohamini.apps.evaluation.run_evaluation", side_effect=zero_then_four),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=lambda: policy2,
            dataset_name="p16_zero_frame_ds",
            model_name="ACT",
            card_ids=["T1-L0-01", "T1-L0-02"],
            auto_reset=False,
            output_dir=tmp_path / "p16_out",
            non_interactive=True,
            judge_fn=lambda c, m, cv: {"stage": "S4"},
        )
    recs16 = load_results_jsonl(tmp_path / "p16_out" / "results.jsonl")
    assert recs16[0].episode_index is None and recs16[1].episode_index == 0

    # P1-9: K=1 summary includes exact Wilson 95% CI in aggregate + Markdown!
    s1 = aggregate_results(recs16)
    ar1 = s1["models"]["ACT"]["all_recorded"]
    assert ar1["sr_ci95_low"] is not None and ar1["sr_ci95_high"] == 100.0
    md1 = render_summary_markdown(s1)
    assert "Wilson 95% CI" in md1 and "%" in md1

    # P2-4: Misspelled pose dimension in --benchmark-init-pose is rejected up front!
    with pytest.raises(ValueError, match="Unknown pose dimension"):
        _parse_init_pose_override({"lift_axis_height_mm": 400.0})
    with pytest.raises(ValueError, match="must be 0.0"):
        _parse_init_pose_override({"x.vel": 0.5})


def test_startup_wizard_helpers_and_checkpoint_discovery(tmp_path):
    """Verify smart model-name inference, slug safety, checkpoint & manifest discovery."""
    from alohamini.benchmark.runner import (
        _discover_local_checkpoints,
        _discover_saved_manifests,
        _resolve_checkpoint_dir,
        _sanitize_slug,
        infer_default_model_name,
    )

    runs = tmp_path / "runs"
    c1 = runs / "pickup_run_01" / "checkpoint"
    c1.mkdir(parents=True)
    (c1 / "policy.json").write_text(json.dumps({"kind": "custom_a"}), encoding="utf-8")

    c2 = runs / "multitask_run_02" / "checkpoints" / "050000" / "pretrained_model"
    c2.mkdir(parents=True)
    (c2 / "policy.json").write_text(json.dumps({"kind": "custom_b"}), encoding="utf-8")

    assert infer_default_model_name(c1) == "pickup_run_01"
    assert infer_default_model_name(c2) == "multitask_run_02"
    assert infer_default_model_name("pkg.policies:make_policy") == "make_policy"
    assert _sanitize_slug("../bad / model") == "bad_model"
    assert _resolve_checkpoint_dir(runs / "pickup_run_01") == c1.resolve()

    found = _discover_local_checkpoints(runs)
    assert len(found) == 2
    assert {item["kind"] for item in found} == {"custom_a", "custom_b"}

    logs = tmp_path / "logs"
    m_dir = logs / "bench_demo"
    m_dir.mkdir(parents=True)
    (m_dir / "run_manifest.json").write_text(
        json.dumps({"model_name": "DemoPol", "tasks": {"T1": {"checkpoint": str(c1)}}}),
        encoding="utf-8",
    )
    manifests = _discover_saved_manifests(logs)
    assert len(manifests) == 1
    assert manifests[0]["model_name"] == "DemoPol"
    assert manifests[0]["tasks"] == ["T1"]


def test_startup_wizard_per_task_manifest_autosave_resume_and_abort(tmp_path, monkeypatch):
    """Test zero-flag interactive startup wizard: per-task m mode, manifest autosave, f1 reuse,
    auto-resume prompt, and q-abort leaving zero side effects.
    """
    from alohamini.benchmark.runner import run_benchmark2pro

    ws = tmp_path / "ws"
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(ws))
    runs = ws / "runs"
    ckpt_t1 = runs / "t1_pickup_pol" / "checkpoint"
    ckpt_t1.mkdir(parents=True)
    (ckpt_t1 / "policy.json").write_text(json.dumps({"kind": "pol_a"}), encoding="utf-8")
    ckpt_t6 = runs / "t6_mugrack_pol" / "checkpoint"
    ckpt_t6.mkdir(parents=True)
    (ckpt_t6 / "policy.json").write_text(json.dumps({"kind": "pol_b"}), encoding="utf-8")

    clock = Clock()
    client = _ContextEvaluationClient(clock)
    names = state_names("alohamini2pro")
    loaded_ckpts: list[str] = []

    def fake_ckpt_builder(ckpt_path, *, ckpt_device=None, ckpt_overrides=None):
        def _load():
            loaded_ckpts.append(str(Path(ckpt_path).resolve()))
            p = Mock()
            p.task = "init"
            p.checkpoint = str(ckpt_path)
            p.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
            p.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}
            return p

        return _load

    # 1) Abort at final confirm ('q') -> MUST NOT touch HostClient or create output_dir/manifest!
    abort_inputs = iter(
        [
            "1",  # Step 1: task T1
            str(runs / "t1_pickup_pol"),  # Step 2: run root auto-resolves to .../checkpoint
            "std",  # Step 3: skip semantic S cards
            "1",  # Step 4: 1 repeat
            "q",  # Plan confirm: cancel!
        ]
    )
    host_mock = Mock(return_value=client)
    with (
        patch("alohamini.client.HostClient", host_mock),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        aborted = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            checkpoint_factory_builder=fake_ckpt_builder,
            interactive_setup=True,
            prompt_model_name=True,
            prompt_tiers=True,
            prompt_output_dir=True,
            repeats=None,
            auto_reset=False,
            input_fn=lambda _: next(abort_inputs),
        )
    assert aborted["aborted"] is True and aborted["trial_count"] == 0
    assert host_mock.call_count == 0
    assert not (ws / "logs" / "bench_t1_pickup_pol").exists()

    # 2) Multi-task 'm' mode: pick T1 & T6, assign ckpt per task, edit name to DualPol via 'e',
    # auto-save run_manifest.json, and record full episode outcome in meta/benchmark2pro.json!
    run1_inputs = iter(
        [
            "1 6",  # Step 1: tasks T1, T6
            "m",  # Step 2: per-task mode
            str(ckpt_t1),  # T1 checkpoint
            str(runs / "t6_mugrack_pol"),  # T6 run dir (auto-resolves /checkpoint!)
            "L2",  # Step 3: only L2 tier (T1-L2-01 + T6-L2-01)
            "1",  # Step 4: 1 repeat
            "e",  # Plan confirm -> edit name / output / inference!
            "DualPol",  # New model name (auto-updates default out dir -> logs/bench_DualPol)
            "",  # Accept default logs/bench_DualPol
            "",  # Keep CLI inference overrides
            "",  # Confirm refreshed plan: start!
            # Episode 1 (T1-L2-01): ready="", stage="4", viol="", retries=""
            "",
            "4",
            "",
            "",
            # Task switch T1 -> T6: Enter
            "",
            # Episode 2 (T6-L2-01): ready="", stage="3", viol="", retries=""
            "",
            "3",
            "",
            "",
        ]
    )
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", return_value=5),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        r1 = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            checkpoint_factory_builder=fake_ckpt_builder,
            manifest_defaults={"device": "cuda", "n_action_steps": 1},
            interactive_setup=True,
            prompt_model_name=True,
            prompt_tiers=True,
            prompt_output_dir=True,
            repeats=None,
            auto_reset=False,
            dataset_name="wiz_dual_run1",
            input_fn=lambda _: next(run1_inputs),
        )
    out_dir = ws / "logs" / "bench_DualPol"
    assert Path(r1["output_dir"]) == out_dir.resolve()
    assert r1["trial_count"] == 2
    assert loaded_ckpts == [str(ckpt_t1.resolve()), str(ckpt_t6.resolve())]
    saved_manifest = out_dir / "run_manifest.json"
    assert saved_manifest.is_file()
    m_data = json.loads(saved_manifest.read_text(encoding="utf-8"))
    assert m_data["model_name"] == "DualPol"
    assert m_data["defaults"] == {"device": "cuda", "n_action_steps": 1}
    assert set(m_data["tasks"]) == {"T1", "T6"}
    bm_meta = json.loads(
        (ws / "datasets" / "wiz_dual_run1" / "meta" / "benchmark2pro.json").read_text(
            encoding="utf-8"
        )
    )
    assert bm_meta["episodes"][0]["stage"] == "S4"
    assert bm_meta["episodes"][0]["sr"] == 1
    assert "n_action_steps=1" in bm_meta["episodes"][0]["inference_summary"]

    # 3) Second run picks saved manifest via 'f1', detects 2/2 overlap, confirms auto-resume ->
    # finishes immediately without connecting to HostClient!
    run2_inputs = iter(
        [
            "a",  # Step 1: all 6 tasks -> narrowed to manifest's T1, T6 automatically!
            "f1",  # Step 2: reuse saved bench_DualPol/run_manifest.json (auto model_name=DualPol)
            "L2",  # Step 3: L2 tier
            "1",  # Step 4: 1 repeat
            "",  # Overlap detected (2/2) -> Enter = Yes (resume & skip completed)
        ]
    )
    host_mock2 = Mock(return_value=client)
    stdout_buf2 = io.StringIO()
    with (
        patch("alohamini.client.HostClient", host_mock2),
        contextlib.redirect_stdout(stdout_buf2),
    ):
        r2 = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            checkpoint_factory_builder=fake_ckpt_builder,
            interactive_setup=True,
            prompt_model_name=True,
            prompt_tiers=True,
            prompt_output_dir=True,
            repeats=None,
            auto_reset=False,
            input_fn=lambda _: next(run2_inputs),
        )
    assert host_mock2.call_count == 0
    assert r2["trial_count"] == 2
    assert "均已完成" in stdout_buf2.getvalue()


def test_zero_flag_cli_launch_interactive_vs_non_interactive(tmp_path, monkeypatch, capsys):
    """CLI allows zero-flag interactive --benchmark2pro launch while rejecting non-interactive."""
    ws = tmp_path / "ws"
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(ws))
    ckpt = ws / "runs" / "my_eval_pol" / "checkpoint"
    ckpt.mkdir(parents=True)
    (ckpt / "policy.json").write_text(json.dumps({"kind": "demo"}), encoding="utf-8")

    # Non-interactive without policy/manifest MUST still fail loudly with non-zero exit code.
    bad_rc = main(
        [
            "evaluate",
            "--host",
            "127.0.0.1",
            "--robot_model",
            "alohamini2pro",
            "--benchmark2pro",
            "--benchmark-non-interactive",
        ]
    )
    assert bad_rc != 0
    assert "non-interactive" in capsys.readouterr().err

    # Zero-flag interactive CLI launches streamlined 4-step startup wizard and exits 0 on 'q'.
    cli_inputs = iter(["1", "1", "L0", "1", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(cli_inputs))
    out_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf):
        rc = main(
            [
                "evaluate",
                "--host",
                "127.0.0.1",
                "--robot_model",
                "alohamini2pro",
                "--benchmark2pro",
            ]
        )
    assert rc == 0
    txt = out_buf.getvalue()
    assert "AlohaMini-Bench 启动配置" in txt
    assert "my_eval_pol" in txt
    assert "已取消本次评测" in txt


def test_startup_wizard_auditor_edge_cases(tmp_path, monkeypatch):
    """Regression coverage for all P1/P2 edge cases found during UX/security audit."""
    from alohamini.benchmark.runner import (
        _infer_task_hint,
        _prompt_model_name,
        _prompt_output_dir,
        _prompt_tier_scope,
        _resolve_checkpoint_dir,
        _save_generated_manifest,
        _StartupAborted,
        run_benchmark2pro,
    )

    ws = tmp_path / "ws"
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(ws))
    runs = ws / "runs"
    step_ckpt = runs / "step_only_run" / "checkpoints" / "020000" / "pretrained_model"
    step_ckpt.mkdir(parents=True)
    (step_ckpt / "policy.json").write_text(json.dumps({"kind": "demo"}), encoding="utf-8")

    # P2-8: Both policy.json path and step-only run dir resolve cleanly.
    assert _resolve_checkpoint_dir(step_ckpt / "policy.json") == step_ckpt.resolve()
    assert _resolve_checkpoint_dir(runs / "step_only_run") == step_ckpt.resolve()

    # P2-9: Ancestor dirs like /track/ or /template/ never false-match rack/plate.
    assert _infer_task_hint(None, "demo", extra_hint="/home/ann/track/template/my_pol") is None
    assert _infer_task_hint(None, "pickup_v2") == "T1"

    # P1-1: Invalid tier input prints visible error instead of silent re-prompt.
    tier_inputs = iter(["L3", "S", "L0"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        chosen_tiers, inc_sem = _prompt_tier_scope(lambda _: next(tier_inputs), has_semantic=False)
    assert chosen_tiers == ["L0"] and inc_sem is False
    assert "输入无效" in buf.getvalue()
    assert "不含 S 语义题卡" in buf.getvalue()

    # P1-2: Exact 'q' aborts Steps 3 & 6; names with 'q' still work; non-dir file rejected.
    with pytest.raises(_StartupAborted):
        _prompt_model_name(lambda _: "q", default_name="MyPol")
    assert _prompt_model_name(lambda _: "QwenVLA", default_name="MyPol") == "QwenVLA"
    not_a_dir = tmp_path / "existing.txt"
    not_a_dir.write_text("hi", encoding="utf-8")
    out_inputs = iter([str(not_a_dir), "q"])
    out_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), pytest.raises(_StartupAborted):
        _prompt_output_dir(lambda _: next(out_inputs), default_dir=tmp_path / "def")
    assert "不是目录" in out_buf.getvalue()

    # P1-5: Nested Path objects in manifest_defaults serialize cleanly.
    saved = _save_generated_manifest(
        tmp_path / "m_out",
        model_name="NestedPol",
        defaults={
            "fixed_dataset": tmp_path / "ds",
            "goal_images": {"forward": tmp_path / "goal.png"},
        },
        task_entries={"T1": {"checkpoint": str(step_ckpt)}},
    )
    loaded_json = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded_json["defaults"]["goal_images"]["forward"] == str(tmp_path / "goal.png")

    # P1-3 & P1-4: Disjoint manifest, checkpoint-only CLI + module:factory, unknown cards,
    # and Final Confirm typo/no rejection all behave safely without connecting to HostClient.
    with pytest.raises(ValueError, match="No benchmark2pro cards matched"):
        run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            card_ids=["NONEXISTENT-99"],
            interactive_setup=True,
            input_fn=lambda _: "1",
        )

    disjoint_manifest = tmp_path / "only_t6.json"
    disjoint_manifest.write_text(
        json.dumps({"tasks": {"T6": {"checkpoint": str(step_ckpt)}}}), encoding="utf-8"
    )
    host_mock = Mock()
    edge_inputs = iter(
        [
            "math:fabs",  # Rejected by has_checkpoint_cli_options=True!
            str(disjoint_manifest),  # Rejected because disjoint from T1!
            str(step_ckpt / "policy.json"),  # Accepted as checkpoint!
            "L0",  # Tiers
            "1",  # Repeats
            "maybe",  # Final confirm invalid -> must re-prompt, NOT connect!
            "n",  # Final confirm 'n' -> abort safely!
        ]
    )
    edge_buf = io.StringIO()
    with (
        patch("alohamini.client.HostClient", host_mock),
        contextlib.redirect_stdout(edge_buf),
    ):
        res = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            tasks=["T1"],
            checkpoint_factory_builder=lambda p, **_kw: lambda: None,
            has_checkpoint_cli_options=True,
            interactive_setup=True,
            prompt_model_name=True,
            prompt_tiers=True,
            prompt_output_dir=True,
            repeats=None,
            input_fn=lambda _: next(edge_inputs),
        )
    assert res["aborted"] is True
    assert host_mock.call_count == 0
    edge_txt = edge_buf.getvalue()
    assert "原生权重专属参数" in edge_txt
    assert "无交集" in edge_txt
    assert "输入无效，请按回车/y 开始" in edge_txt


def test_dataset_indexed_discovery_ema_plan_edit_and_vocab_hint(tmp_path, monkeypatch):
    """Test dataset-filtered discovery, checkpoint-ema, d/keyword/all search, plan edit 'e',
    inference override parsing, and trained task vocabulary mismatch warning.
    """
    from alohamini.benchmark.runner import (
        _discover_local_checkpoints,
        _parse_inference_override_input,
        infer_default_model_name,
        run_benchmark2pro,
    )

    ws = tmp_path / "ws"
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(ws))
    runs = ws / "runs"

    # Build 3 checkpoints across 2 datasets, including a checkpoint-ema variant!
    c_t1 = runs / "act_fixh570_demo" / "checkpoint"
    c_t1.mkdir(parents=True)
    (c_t1 / "policy.json").write_text(
        json.dumps(
            {
                "kind": "act",
                "training": {
                    "dataset": "/home/ubuntu/Alohamini_workspace/datasets/pickup_fixh_570mm_rgb"
                },
                "config": {
                    "chunk_size": 100,
                    "n_action_steps": 100,
                    "temporal_ensemble_coeff": None,
                    "output_features": {"action": {"shape": [18]}},
                },
            }
        ),
        encoding="utf-8",
    )
    c_t1_ema = runs / "jam_fixh570_demo" / "checkpoint-ema"
    c_t1_ema.mkdir(parents=True)
    (c_t1_ema / "policy.json").write_text(
        json.dumps(
            {
                "kind": "jam",
                "training": {
                    "dataset": "/home/lyt/Alohamini_workspace/datasets/pickup_fixh_570mm_rgb"
                },
                "config": {
                    "chunk_size": 8,
                    "n_action_steps": 8,
                    "output_features": {"action": {"shape": [7]}},
                },
            }
        ),
        encoding="utf-8",
    )
    c_t6 = runs / "openwam_lift_demo" / "checkpoint"
    c_t6.mkdir(parents=True)
    (c_t6 / "policy.json").write_text(
        json.dumps(
            {
                "kind": "openwam",
                "training": {"dataset": "/home/ubuntu/Alohamini_workspace/datasets/lift_axis_01"},
                "config": {
                    "chunk_size": 32,
                    "n_action_steps": 32,
                    "output_features": {"action": {"shape": [18]}},
                },
            }
        ),
        encoding="utf-8",
    )

    # Create local training dataset meta/tasks.jsonl so trained vocabulary hint triggers!
    ds_meta = ws / "datasets" / "pickup_fixh_570mm_rgb" / "meta"
    ds_meta.mkdir(parents=True)
    (ds_meta / "tasks.jsonl").write_text(
        '{"task_index": 0, "task": "pick up the blue-bowl"}\n'
        '{"task_index": 1, "task": "pick up the red-bowl"}\n',
        encoding="utf-8",
    )

    found = _discover_local_checkpoints(runs)
    assert len(found) == 3
    ema_entry = next(x for x in found if x["kind"] == "jam")
    assert ema_entry["is_ema"] is True
    assert ema_entry["dataset"] == "pickup_fixh_570mm_rgb"
    assert ema_entry["action_dim"] == 7
    assert infer_default_model_name(c_t1_ema) == "jam_fixh570_demo"

    # Inference override parser validation
    parsed_ov = _parse_inference_override_input(
        "n_action_steps=20 te=0.01 fixed=base fixed_current=arm_right",
        robot_model="alohamini2pro",
    )
    assert parsed_ov == {
        "n_action_steps": 20,
        "temporal_ensemble_coeff": 0.01,
        "fixed_dimensions": ["base"],
        "fixed_current": ["arm_right"],
    }
    with pytest.raises(ValueError, match="未知 fixed"):
        _parse_inference_override_input("fixed=bad_axis", robot_model="alohamini2pro")

    # End-to-end startup flow: T1 auto-filters out lift_axis_01, user tests 'd' dataset picker,
    # '/ema' filter, selects EMA checkpoint #1, edits inference overrides via 'e', and cancels!
    built_calls: list[tuple[str, dict | None]] = []

    def tracking_builder(ckpt_path, *, ckpt_device=None, ckpt_overrides=None):
        built_calls.append((str(ckpt_path), dict(ckpt_overrides) if ckpt_overrides else None))
        return lambda: None

    inputs = iter(
        [
            "1",  # Step 1: task T1 -> auto-filters to pickup_fixh_570mm_rgb
            "d",  # Open dataset list
            "d:lift_axis",  # Filter by dataset name
            "/ema",  # Search by /ema -> matches ONLY jam_fixh570_demo/checkpoint-ema
            "1",  # Pick #1 from filtered list
            "L0",  # Step 3: tier L0
            "1",  # Step 4: 1 repeat
            "e",  # Plan confirm -> edit!
            "JAM_EMA_Custom",  # Rename policy
            "",  # Keep auto-updated default output dir
            "n_action_steps=3 te=none fixed=base",  # Edit inference overrides
            "q",  # Cancel cleanly after verifying refreshed plan!
        ]
    )
    buf = io.StringIO()
    host_mock = Mock()
    with (
        patch("alohamini.client.HostClient", host_mock),
        contextlib.redirect_stdout(buf),
    ):
        res = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            checkpoint_factory_builder=tracking_builder,
            execution_summary={"type": "sync", "continuity": "blend"},
            interactive_setup=True,
            prompt_model_name=True,
            prompt_tiers=True,
            prompt_output_dir=True,
            repeats=None,
            input_fn=lambda _: next(inputs),
        )
    assert res["aborted"] is True
    assert host_mock.call_count == 0
    txt = buf.getvalue()
    assert "已匹配 T1 数据集" in txt
    assert "jam_fixh570_demo/checkpoint-ema" in txt
    assert "EMA | pickup_fixh_570mm_rgb | 7D" in txt
    assert "pick up the blue-bowl" in txt
    assert "题卡指令与训练词表句式不同" in txt
    assert "n_action_steps=3/8 | te=none | exec=sync/blend | fixed=base" in txt
    assert built_calls[-1][1] == {
        "n_action_steps": 3,
        "temporal_ensemble_coeff": None,
        "fixed_dimensions": ["base"],
    }


def test_capture_live_camera_bgr_decodes_host_jpeg_bytes():
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from alohamini.benchmark.runner import _capture_live_camera_bgr

    # Real Host 5556 JPEG wire convention encodes an RGB array via OpenCV imencode:
    # pure red in RGB is (255, 0, 0), which decodes to BGR (0, 0, 255).
    rgb_red = np.zeros((16, 24, 3), dtype=np.uint8)
    rgb_red[:, :, 0] = 255
    ok, encoded = cv2.imencode(".jpg", rgb_red, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    snap = SimpleNamespace(images={"forward": encoded.tobytes()})
    client = SimpleNamespace(refresh=lambda *, include_images=False: snap)

    result = _capture_live_camera_bgr(client, "forward", timeout_s=0.2)
    assert result is not None
    bgr, chosen = result
    assert chosen == "forward"
    assert bgr.shape == (16, 24, 3)
    assert int(bgr[8, 12, 2]) > 230  # Red channel in BGR
    assert int(bgr[8, 12, 0]) < 25  # Blue channel in BGR


def test_startup_wizard_v2_auditor_p0_p1_p2_fixes(tmp_path, monkeypatch):
    """Hard regression tests covering all P0/P1/P2 findings from Startup-UX v2 audit."""
    from alohamini.benchmark.runner import (
        _discover_local_checkpoints,
        _normalize_dataset_name,
        _parse_inference_override_input,
        infer_default_model_name,
        load_benchmark_manifest,
        run_benchmark2pro,
    )
    from alohamini.fixed import dimensions

    ws = tmp_path / "ws"
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(ws))
    runs = ws / "runs"

    # P1-2: Real symlink checkpoint-ema -> checkpoints/000860/ema_pretrained_model + step export
    real_ema_target = runs / "jam_real" / "checkpoints" / "000860" / "ema_pretrained_model"
    real_ema_target.mkdir(parents=True)
    (real_ema_target / "policy.json").write_text(
        json.dumps(
            {
                "kind": "jam",
                "training": {"dataset": r"C:\data\pickup_fixh_570mm_rgb", "weights": "ema"},
                "config": {"output_features": {"action": {"shape": [7]}}},
            }
        ),
        encoding="utf-8",
    )
    ema_link = runs / "jam_real" / "checkpoint-ema"
    ema_link.symlink_to(real_ema_target)
    step_export = runs / "intact_real" / "checkpoint-000860"
    step_export.mkdir(parents=True)
    (step_export / "policy.json").write_text(
        json.dumps(
            {
                "kind": "intact",
                "training": {"dataset": "/home/lyt/datasets/lift_axis_01"},
            }
        ),
        encoding="utf-8",
    )
    run_kw_ckpt = runs / "my_run_demo" / "checkpoint"
    run_kw_ckpt.mkdir(parents=True)
    (run_kw_ckpt / "policy.json").write_text(
        json.dumps({"kind": "act", "training": {"dataset": "/data/pickup_fixh_570mm_rgb"}}),
        encoding="utf-8",
    )

    assert infer_default_model_name(ema_link) == "jam_real"
    assert infer_default_model_name(step_export) == "intact_real"
    # P2-3: Path traversal & Windows path normalization
    assert _normalize_dataset_name("..") is None
    assert _normalize_dataset_name(".") is None
    assert _normalize_dataset_name(r"C:\data\pickup_fixh_570mm_rgb") == "pickup_fixh_570mm_rgb"

    found = _discover_local_checkpoints(runs)
    jam_item = next(x for x in found if x["kind"] == "jam")
    assert jam_item["is_ema"] is True
    assert jam_item["dataset"] == "pickup_fixh_570mm_rgb"
    assert jam_item["label"] == "jam_real/checkpoint-ema"

    # P0-2: fixed=none / fixed_current=none map to None (NOT []), empty raises ValueError
    cleared = _parse_inference_override_input(
        "fixed=none fixed_current=clear", robot_model="alohamini2pro"
    )
    assert cleared == {
        "fixed_dimensions": None,
        "fixed_dataset": None,
        "fixed_current": None,
    }
    assert dimensions(cleared["fixed_dimensions"], "alohamini2pro") == []
    with pytest.raises(ValueError, match="不能为空"):
        _parse_inference_override_input("fixed=", robot_model="alohamini2pro")
    with pytest.raises(ValueError, match="不能为空"):
        _parse_inference_override_input("fixed_current=,", robot_model="alohamini2pro")

    # P1-3 & P1-4: d + Enter, d99, bare d:, d -> d:lift_axis, and Linux root collision /run!
    # Also P1-1: transactional 'e' edit rejects async-blend n_action_steps & overlapping fixed
    # without poisoning effective_overrides!
    seen_builder_calls: list[tuple[str, str | None, dict | None]] = []

    def strict_builder(ckpt_path, *, ckpt_device=None, ckpt_overrides=None):
        ov = dict(ckpt_overrides or {})
        assert "device" not in ov, "device must be passed via ckpt_device, never ckpt_overrides!"
        if "n_action_steps" in ov:
            raise ValueError("Async blend uses --inference.replan_interval_s")
        seen_builder_calls.append((str(ckpt_path), ckpt_device, ov))
        return lambda: None

    wizard_inputs = iter(
        [
            "1",  # Step 1: T1
            "d",  # Open dataset list
            "",  # Enter returns cleanly (NO bogus error!)
            "d99",  # Out-of-range handled cleanly
            "d:",  # Bare d: handled cleanly
            "d",  # Open dataset list again
            "d:lift_axis",  # Must strip d: and match intact_real/checkpoint-000860!
            "/run",  # Linux /run dir exists on OS, MUST still search keyword 'run'!
            "1",  # Pick #1 -> my_run_demo/checkpoint
            "L0",  # Step 3: tier L0
            "1",  # Step 4: repeat 1
            "e",  # Plan edit!
            "",  # Keep model name
            "",  # Keep output dir
            "n_action_steps=20",  # Rejected by strict_builder -> MUST NOT poison state!
            "fixed=base fixed_current=base",  # Rejected overlap -> MUST NOT poison state!
            "fixed=base",  # Succeeds cleanly!
            "q",  # Cancel cleanly
        ]
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            checkpoint_factory_builder=strict_builder,
            manifest_defaults={"device": "cuda"},
            interactive_setup=True,
            prompt_model_name=True,
            prompt_tiers=True,
            prompt_output_dir=True,
            repeats=None,
            input_fn=lambda _: next(wizard_inputs),
        )
    assert res["aborted"] is True
    txt = buf.getvalue()
    assert "未找到有效 checkpoint" not in txt
    assert "intact_real/checkpoint-000860" in txt
    assert "my_run_demo/checkpoint" in txt
    assert "不能重叠" in txt
    assert seen_builder_calls[-1][1] == "cuda"
    assert seen_builder_calls[-1][2] == {"fixed_dimensions": ["base"]}
    assert "n_action_steps=20" not in txt

    # P0-1 & P2-2: Real CLI with --device cpu + --policy.path + omitted --model-name/output ->
    # Plan confirm triggers (P2-2) and 'e' edit passes real _make_checkpoint_factory AND invokes
    # load_checkpoint() cleanly with single device='cpu' (never double-kwarg TypeError)!
    captured_np_kwargs: list[dict] = []

    def fake_native_policy(path, **kw):
        captured_np_kwargs.append(dict(kw))
        raise RuntimeError("sentinel-stop-after-args-check")

    cli_inputs = iter(["e", "", "", "n_action_steps=5 fixed=none", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(cli_inputs))
    cli_buf = io.StringIO()
    with (
        patch("alohamini.learning.policy.NativePolicy", side_effect=fake_native_policy),
        contextlib.redirect_stdout(cli_buf),
    ):
        rc = main(
            [
                "evaluate",
                "--host",
                "127.0.0.1",
                "--robot_model",
                "alohamini2pro",
                "--policy.path",
                str(run_kw_ckpt),
                "--device",
                "cpu",
                "--fixed-dimensions",
                "base",
                "--benchmark2pro",
                "--benchmark-tasks",
                "T1",
                "--benchmark-tiers",
                "L0",
                "--benchmark-repeats",
                "1",
            ]
        )
    assert rc != 0  # Hit sentinel RuntimeError inside fake_native_policy (NOT TypeError!)
    assert len(captured_np_kwargs) == 1
    assert captured_np_kwargs[0]["device"] == "cpu"
    assert captured_np_kwargs[0]["n_action_steps"] == 5
    assert captured_np_kwargs[0]["fixed_dimensions"] is None
    cli_txt = cli_buf.getvalue()
    assert "n_action_steps=5" in cli_txt

    # P2-1: load_benchmark_manifest returns per-task overrides for Plan Summary & metadata.
    m_file = tmp_path / "m.json"
    m_file.write_text(
        json.dumps(
            {
                "model_name": "ManPol",
                "defaults": {"n_action_steps": 15},
                "tasks": {
                    "T1": {"checkpoint": str(run_kw_ckpt), "fixed_dimensions": ["lift_axis"]},
                    "T6": {"checkpoint": str(step_export), "n_action_steps": 25},
                },
            }
        ),
        encoding="utf-8",
    )
    loaded_m = load_benchmark_manifest(
        m_file, checkpoint_factory_builder=lambda p, **_kw: lambda: None
    )
    assert loaded_m["task_overrides"]["T1"] == {
        "n_action_steps": 15,
        "fixed_dimensions": ["lift_axis"],
    }
    assert loaded_m["task_overrides"]["T6"] == {"n_action_steps": 25}


def test_eval_identity_isolation_for_ema_steps_and_inference_configs(tmp_path, monkeypatch):
    """P1-1: Separate display model_name from eval_id across EMA, steps, and inference configs."""
    import zipfile

    from alohamini.benchmark.runner import (
        compute_eval_identity,
        default_output_dir_slug,
        run_benchmark2pro,
    )
    from alohamini.benchmark.scoring import EpisodeScore, aggregate_results, load_results_jsonl
    from alohamini.datasets.record import state_names

    ws = tmp_path / "ws"
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(ws))
    runs = ws / "runs"

    step400 = runs / "jam" / "checkpoints" / "000400" / "pretrained_model"
    step860_std = runs / "jam" / "checkpoints" / "000860" / "pretrained_model"
    step860_ema = runs / "jam" / "checkpoints" / "000860" / "ema_pretrained_model"
    for p, weights_tag in (
        (step400, "standard"),
        (step860_std, "standard"),
        (step860_ema, "ema"),
    ):
        p.mkdir(parents=True)
        (p / "policy.json").write_text(
            json.dumps(
                {
                    "kind": "jam",
                    "training": {"dataset": "pickup_fixh_570mm_rgb", "weights": weights_tag},
                    "config": {"n_action_steps": 8, "chunk_size": 16},
                }
            ),
            encoding="utf-8",
        )
    std_link = runs / "jam" / "checkpoint"
    ema_link = runs / "jam" / "checkpoint-ema"
    std_link.symlink_to(step860_std)
    ema_link.symlink_to(step860_ema)

    id_std = compute_eval_identity(checkpoint_path=std_link)
    id_ema = compute_eval_identity(checkpoint_path=ema_link)
    id_s400 = compute_eval_identity(checkpoint_path=step400)
    id_cfg20 = compute_eval_identity(checkpoint_path=std_link, overrides={"n_action_steps": 20})

    assert len({id_std.eval_id, id_ema.eval_id, id_s400.eval_id, id_cfg20.eval_id}) == 4
    assert id_std.weight_variant == "standard" and id_std.checkpoint_step == "000860"
    assert id_ema.weight_variant == "ema" and id_ema.checkpoint_step == "000860"
    assert id_s400.checkpoint_step == "000400"
    assert default_output_dir_slug("jam", {"T1": id_std}) == "bench_jam"
    assert default_output_dir_slug("jam", {"T1": id_ema}) == "bench_jam_ema"
    assert default_output_dir_slug("jam", {"T1": id_s400}) == "bench_jam_step000400"

    # Run Standard (S4) then EMA (S2) then Standard+n_action_steps=20 (S3) into the SAME dir
    # with resume=True and identical display model_name="jam". None may skip or overwrite another!
    clock = Clock()
    client = _ContextEvaluationClient(clock)
    names = state_names("alohamini2pro")
    shared_out = tmp_path / "shared_bench"

    def _make_pol(ckpt_p: Path):
        def _load():
            p = Mock()
            p.task = "init"
            p.checkpoint = str(ckpt_p)
            p.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
            p.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}
            return p

        return _load

    def _run_one(ckpt_p: Path, stage: str, ds_name: str, *, overrides: dict | None = None) -> dict:
        with (
            patch("alohamini.client.HostClient", return_value=client),
            patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
            patch("alohamini.apps.evaluation.run_evaluation", return_value=5),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return run_benchmark2pro(
                "127.0.0.1",
                "alohamini2pro",
                policy_factory=_make_pol(ckpt_p),
                primary_checkpoint_path=ckpt_p,
                manifest_defaults=overrides,
                model_name="jam",
                card_ids=["T1-L0-01"],
                repeats=1,
                auto_reset=False,
                output_dir=shared_out,
                dataset_name=ds_name,
                non_interactive=True,
                resume=True,
                judge_fn=lambda card, metrics, c: {"stage": stage},
            )

    r_std = _run_one(std_link, "S4", "id_std_run")
    r_ema = _run_one(ema_link, "S2", "id_ema_run")
    r_cfg = _run_one(std_link, "S3", "id_cfg_run", overrides={"n_action_steps": 20})
    assert r_std["trial_count"] == 1
    assert r_ema["trial_count"] == 2
    assert r_cfg["trial_count"] == 3
    assert Path(r_std["run_config_json"]).is_file()
    assert Path(r_ema["run_config_json"]).is_file()
    assert Path(r_cfg["run_config_json"]).is_file()

    # Duplicate EMA run with resume=True skips without connecting to Host or adding run_config.
    host_noop = Mock(return_value=client)
    before_cfgs = sorted((shared_out / "run_configs").glob("*.json"))
    with patch("alohamini.client.HostClient", host_noop):
        r_noop = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=_make_pol(ema_link),
            primary_checkpoint_path=ema_link,
            model_name="jam",
            card_ids=["T1-L0-01"],
            repeats=1,
            auto_reset=False,
            output_dir=shared_out,
            non_interactive=True,
            resume=True,
            judge_fn=lambda card, metrics, c: {"stage": "S0"},
        )
    assert host_noop.call_count == 0
    assert r_noop["run_config_json"] is None
    assert r_noop["trial_count"] == 3
    assert sorted((shared_out / "run_configs").glob("*.json")) == before_cfgs

    recs = load_results_jsonl(shared_out / "results.jsonl")
    assert len(recs) == 3
    assert len({r.eval_id for r in recs}) == 3
    summary = aggregate_results(recs)
    # Conflicting runs on T1 under "jam" MUST be split into 3 distinct model entries!
    assert len(summary["models"]) == 3
    assert any("EMA" in k for k in summary["models"])
    assert any("n_action_steps=20" in k for k in summary["models"])
    # Excel workbook must also contain the disambiguated model labels (never collapsed to "jam").
    with zipfile.ZipFile(shared_out / "summary.xlsx", "r") as zf:
        sheet2 = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
        sheet3 = zf.read("xl/worksheets/sheet3.xml").decode("utf-8")
    for lbl in summary["models"]:
        assert lbl in sheet2
        assert lbl in sheet3

    # Multi-task runs for ONE model (T1 ckpt + T6 ckpt, one eval_id per task) stay grouped cleanly.
    t1_rec = recs[0]
    t6_rec = EpisodeScore.from_dict(
        {
            **t1_rec.to_dict(),
            "card_id": "T6-L0-01",
            "task_id": "T6",
            "model_name": "DualPol",
            "eval_id": "standard-step000500-otherhash",
        }
    )
    t1_dual = EpisodeScore.from_dict({**t1_rec.to_dict(), "model_name": "DualPol"})
    dual_summary = aggregate_results([t1_dual, t6_rec])
    assert list(dual_summary["models"].keys()) == ["DualPol"]


def test_manifest_no_stale_defaults_and_noop_resume_preserves_manifest(tmp_path, monkeypatch):
    """P1-2: Prevent stale defaults leakage across runs and preserve manifest on 0-trial resume."""
    from alohamini.benchmark.runner import (
        _save_generated_manifest,
        load_benchmark_manifest,
        run_benchmark2pro,
    )
    from alohamini.datasets.record import state_names

    out = tmp_path / "manifest_dir"
    c1 = tmp_path / "t1_std"
    c1_ema = tmp_path / "t1_ema"
    c3 = tmp_path / "t3_std"
    for p in (c1, c1_ema, c3):
        p.mkdir()
        (p / "policy.json").write_text(json.dumps({"kind": "jam"}), encoding="utf-8")

    # Run 1 writes T1 + T3 with top-level default n_action_steps=20.
    m_path = _save_generated_manifest(
        out,
        model_name="Jam",
        defaults={"n_action_steps": 20, "device": "cuda"},
        task_entries={"T1": {"checkpoint": str(c1)}, "T3": {"checkpoint": str(c3)}},
    )
    # Run 2 updates ONLY T1 to EMA with temporal_ensemble_coeff=0.01 (NO n_action_steps=20!).
    _save_generated_manifest(
        out,
        model_name="Jam",
        defaults={"temporal_ensemble_coeff": 0.01},
        task_entries={"T1": {"checkpoint": str(c1_ema)}},
    )
    raw2 = json.loads(m_path.read_text(encoding="utf-8"))
    assert "defaults" not in raw2
    loaded2 = load_benchmark_manifest(
        m_path, checkpoint_factory_builder=lambda p, **_kw: lambda: None
    )
    assert loaded2["task_overrides"]["T1"] == {"temporal_ensemble_coeff": 0.01}
    assert loaded2["task_overrides"]["T3"] == {"n_action_steps": 20}

    # Run 3 updates ALL tasks with no defaults -> top-level defaults stays absent, zero stale keys!
    _save_generated_manifest(
        out,
        model_name="Jam",
        defaults={},
        task_entries={"T1": {"checkpoint": str(c1_ema)}, "T3": {"checkpoint": str(c3)}},
    )
    raw3 = json.loads(m_path.read_text(encoding="utf-8"))
    assert "defaults" not in raw3
    loaded3 = load_benchmark_manifest(
        m_path, checkpoint_factory_builder=lambda p, **_kw: lambda: None
    )
    assert loaded3["task_overrides"]["T1"] == {}
    assert loaded3["task_overrides"]["T3"] == {}

    # End-to-end 0-trial resume MUST NOT overwrite existing run_manifest.json!
    ws = tmp_path / "ws"
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(ws))
    run_out = ws / "logs" / "bench_KeepMe"
    clock = Clock()
    client = _ContextEvaluationClient(clock)
    names = state_names("alohamini2pro")

    def fake_builder(ckpt_path, *, ckpt_device=None, ckpt_overrides=None):
        def _load():
            p = Mock()
            p.task = "init"
            p.checkpoint = str(ckpt_path)
            p.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
            p.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}
            return p

        return _load

    # Execute 2 trials in per-task 'm' mode (T1 + T3) so run_manifest.json is created.
    inputs_run1 = iter(
        [
            "1 3",  # Step 1: T1, T3 (multi-task enables 'm' mode)
            "m",  # Step 2: per-task manifest mode
            str(c1),  # T1 ckpt
            str(c3),  # T3 ckpt
            "L2",  # Step 3: L2 tier (T1-L2-01, T3-L2-01)
            "1",  # Step 4: 1 repeat
            "",  # Confirm plan
            "",  # Ready T1-L2-01
            "4",  # Stage S4
            "",  # Violations
            "",  # Retries
            "",  # Task switch T1 -> T3
            "",  # Ready T3-L2-01
            "4",  # Stage S4
            "",  # Violations
            "",  # Retries
        ]
    )
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", return_value=4),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            checkpoint_factory_builder=fake_builder,
            manifest_defaults={"n_action_steps": 12},
            model_name="KeepMe",
            output_dir=run_out,
            interactive_setup=True,
            prompt_tiers=True,
            repeats=None,
            auto_reset=False,
            dataset_name="keep_manifest_run1",
            input_fn=lambda _: next(inputs_run1),
        )
    saved_m = run_out / "run_manifest.json"
    sentinel_text = saved_m.read_text(encoding="utf-8")
    assert '"n_action_steps": 12' in sentinel_text

    # Now re-run with resume=True (same ckpt + same n_action_steps=12 -> 0 remaining trials)
    # and add a sentinel marker inside run_manifest.json to verify it is NEVER overwritten!
    patched_manifest = json.loads(sentinel_text)
    patched_manifest["sentinel"] = "untouched"
    saved_m.write_text(json.dumps(patched_manifest, indent=2) + "\n", encoding="utf-8")

    inputs_run2 = iter(["1 3", "m", str(c1), str(c3), "L2", "1"])
    host_noop = Mock(return_value=client)
    with (
        patch("alohamini.client.HostClient", host_noop),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        res_noop = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            checkpoint_factory_builder=fake_builder,
            manifest_defaults={"n_action_steps": 12},
            model_name="KeepMe",
            output_dir=run_out,
            interactive_setup=True,
            prompt_tiers=True,
            repeats=None,
            auto_reset=False,
            resume=True,
            resume_explicit=True,
            input_fn=lambda _: next(inputs_run2),
        )
    assert host_noop.call_count == 0
    assert res_noop["run_config_json"] is None
    assert json.loads(saved_m.read_text(encoding="utf-8"))["sentinel"] == "untouched"


def test_discover_local_checkpoints_independent_ema_and_step_fallback(tmp_path):
    """P2-1: Presence of top-level checkpoint must never hide EMA under checkpoints/<step>/."""
    from alohamini.benchmark.runner import _discover_local_checkpoints

    runs = tmp_path / "runs"

    # Case 1: top-level checkpoint exists, EMA only under checkpoints/000860/ema_pretrained_model.
    r1_std = runs / "run_std_plus_step_ema" / "checkpoint"
    r1_ema = runs / "run_std_plus_step_ema" / "checkpoints" / "000860" / "ema_pretrained_model"
    for p, w in ((r1_std, "standard"), (r1_ema, "ema")):
        p.mkdir(parents=True)
        (p / "policy.json").write_text(
            json.dumps({"kind": "jam", "training": {"weights": w}}), encoding="utf-8"
        )

    # Case 2: neither top-level dir exists; both pretrained_model & ema_pretrained_model under step.
    r2_std = runs / "run_step_both" / "checkpoints" / "000500" / "pretrained_model"
    r2_ema = runs / "run_step_both" / "checkpoints" / "000500" / "ema_pretrained_model"
    for p, w in ((r2_std, "standard"), (r2_ema, "ema")):
        p.mkdir(parents=True)
        (p / "policy.json").write_text(
            json.dumps({"kind": "act", "training": {"weights": w}}), encoding="utf-8"
        )

    # Case 3: top-level checkpoint-ema exists, standard only under checkpoints/000300/.
    r3_ema = runs / "run_ema_plus_step_std" / "checkpoint-ema"
    r3_std = runs / "run_ema_plus_step_std" / "checkpoints" / "000300" / "pretrained_model"
    for p, w in ((r3_ema, "ema"), (r3_std, "standard")):
        p.mkdir(parents=True)
        (p / "policy.json").write_text(
            json.dumps({"kind": "intact", "training": {"weights": w}}), encoding="utf-8"
        )

    found = _discover_local_checkpoints(runs)
    by_label = {item["label"]: item for item in found}

    assert "run_std_plus_step_ema/checkpoint" in by_label
    assert not by_label["run_std_plus_step_ema/checkpoint"]["is_ema"]
    r1_ema_key = "run_std_plus_step_ema/checkpoints/000860/ema_pretrained_model"
    assert r1_ema_key in by_label
    assert by_label[r1_ema_key]["is_ema"]
    assert by_label[r1_ema_key]["step"] == "000860"

    assert "run_step_both/checkpoints/000500/pretrained_model" in by_label
    assert not by_label["run_step_both/checkpoints/000500/pretrained_model"]["is_ema"]
    assert "run_step_both/checkpoints/000500/ema_pretrained_model" in by_label
    assert by_label["run_step_both/checkpoints/000500/ema_pretrained_model"]["is_ema"]

    assert "run_ema_plus_step_std/checkpoint-ema" in by_label
    assert by_label["run_ema_plus_step_std/checkpoint-ema"]["is_ema"]
    assert "run_ema_plus_step_std/checkpoints/000300/pretrained_model" in by_label
    assert not by_label["run_ema_plus_step_std/checkpoints/000300/pretrained_model"]["is_ema"]


def test_reviewer_edge_cases_identity_backfill_markdown_and_ema_tokens(tmp_path):
    """Regression tests for reviewer P1/P2 findings: execution/qplanner identity, TE normalization,
    add-result eval_id updates, Markdown table escaping, token-bounded EMA, flat EMA step dirs,
    and same-second run_config uniqueness.
    """
    import os
    import re

    from alohamini.benchmark.cli import main as bench_cli_main
    from alohamini.benchmark.runner import (
        _discover_local_checkpoints,
        _resolve_checkpoint_dir,
        _save_run_config,
        backfill_result,
        compute_eval_identity,
    )
    from alohamini.benchmark.scoring import (
        EpisodeOutcome,
        aggregate_results,
        load_results_jsonl,
        render_summary_markdown,
        score_episode,
        write_results_jsonl,
    )

    runs = tmp_path / "runs"
    # 1) Token-bounded EMA detection: semantic/kinematics must NOT be misclassified as EMA!
    sem_ckpt = runs / "smolvla_semantic"
    sem_ckpt.mkdir(parents=True)
    (sem_ckpt / "policy.json").write_text(
        json.dumps(
            {
                "kind": "smolvla",
                "config": {"n_action_steps": 8, "temporal_ensemble_coeff": None},
            }
        ),
        encoding="utf-8",
    )
    kin_ckpt = runs / "act_kinematics"
    kin_ckpt.mkdir(parents=True)
    (kin_ckpt / "policy.json").write_text(
        json.dumps({"kind": "act", "config": {"temporal_ensemble_coeff": 0}}), encoding="utf-8"
    )
    id_sem = compute_eval_identity(checkpoint_path=sem_ckpt)
    assert id_sem.weight_variant == "standard" and id_sem.dir_suffix == ""
    id_kin = compute_eval_identity(checkpoint_path=kin_ckpt)
    assert id_kin.weight_variant == "standard" and id_kin.dir_suffix == ""

    # 2) temporal_ensemble_coeff canonicalization: explicit none == null == checkpoint; 0 == 0.0.
    id_sem_te_none = compute_eval_identity(
        checkpoint_path=sem_ckpt, overrides={"temporal_ensemble_coeff": None}
    )
    id_sem_te_ckpt = compute_eval_identity(
        checkpoint_path=sem_ckpt, overrides={"temporal_ensemble_coeff": "checkpoint"}
    )
    assert id_sem.eval_id == id_sem_te_none.eval_id == id_sem_te_ckpt.eval_id
    id_kin_te_zero = compute_eval_identity(
        checkpoint_path=kin_ckpt, overrides={"temporal_ensemble_coeff": 0.0}
    )
    assert id_kin.eval_id == id_kin_te_zero.eval_id

    # 3) Async replan_interval_s and qplanner MUST produce distinct eval_ids!
    id_replan_02 = compute_eval_identity(
        checkpoint_path=sem_ckpt,
        execution_summary={"type": "async", "continuity": "blend", "replan_interval_s": 0.2},
    )
    id_replan_08 = compute_eval_identity(
        checkpoint_path=sem_ckpt,
        execution_summary={"type": "async", "continuity": "blend", "replan_interval_s": 0.8},
    )
    id_qplan = compute_eval_identity(
        checkpoint_path=sem_ckpt,
        execution_summary={"type": "sync", "continuity": "none", "qplanner": {"path": "/tmp/q"}},
    )
    assert len({id_sem.eval_id, id_replan_02.eval_id, id_replan_08.eval_id, id_qplan.eval_id}) == 4
    assert "replan=0.2s" in (id_replan_02.inference_summary or "")
    assert "qplanner=q" in (id_qplan.inference_summary or "")

    # 4) Flat EMA step dir does not shadow standard pretrained_model; _resolve_checkpoint_dir
    # also resolves EMA-only step exports.
    flat_run = runs / "flat_ema_run"
    std_sub = flat_run / "checkpoints" / "000860" / "pretrained_model"
    ema_flat = flat_run / "checkpoints" / "000860-ema"
    std_sub.mkdir(parents=True)
    ema_flat.mkdir(parents=True)
    (std_sub / "policy.json").write_text(
        json.dumps({"kind": "jam", "training": {"weights": "standard"}}), encoding="utf-8"
    )
    (ema_flat / "policy.json").write_text(
        json.dumps({"kind": "jam", "training": {"weights": "ema"}}), encoding="utf-8"
    )
    os.utime(std_sub / "policy.json", (1000, 1000))
    os.utime(ema_flat / "policy.json", (2000, 2000))
    found = _discover_local_checkpoints(runs)
    flat_labels = {
        item["label"]: item["is_ema"] for item in found if "flat_ema_run" in item["label"]
    }
    assert flat_labels == {
        "flat_ema_run/checkpoints/000860/pretrained_model": False,
        "flat_ema_run/checkpoints/000860-ema": True,
    }
    ema_only_run = runs / "ema_only_step"
    ema_only_target = ema_only_run / "checkpoints" / "000400" / "ema_pretrained_model"
    ema_only_target.mkdir(parents=True)
    (ema_only_target / "policy.json").write_text(json.dumps({"kind": "jam"}), encoding="utf-8")
    assert _resolve_checkpoint_dir(ema_only_run) == ema_only_target.resolve()

    # 5) backfill_result / add-result updates existing eval_id in place, clears pending,
    # and raises on ambiguity unless --eval-id is given.
    out_dir = tmp_path / "backfill_out"
    rec_std = score_episode(
        EpisodeOutcome(
            card_id="T1-L0-01",
            task_id="T1",
            tier="L0",
            model_name="Jam",
            stage="S2",
            t_actual_s=15.0,
            eval_id=id_sem.eval_id,
            weight_variant="standard",
            checkpoint_step="000860",
            inference_summary="n_action_steps=8 | te=none",
        )
    )
    write_results_jsonl([rec_std], out_dir / "results.jsonl")
    (out_dir / "pending_annotations.jsonl").write_text(
        json.dumps(
            {
                "model_name": "Jam",
                "eval_id": id_sem.eval_id,
                "round_index": 1,
                "card_id": "T1-L0-01",
                "task_id": "T1",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    backfill_result(out_dir, model_name="Jam", card_id="T1-L0-01", stage="S4", t_actual_s=12.0)
    updated_recs = load_results_jsonl(out_dir / "results.jsonl")
    assert len(updated_recs) == 1
    assert updated_recs[0].stage == "S4"
    assert updated_recs[0].eval_id == id_sem.eval_id
    assert not (out_dir / "pending_annotations.jsonl").exists()

    # Add a second conflicting variant -> bare backfill must raise; --eval-id succeeds!
    rec_ema = score_episode(
        EpisodeOutcome(
            card_id="T1-L0-01",
            task_id="T1",
            tier="L0",
            model_name="Jam",
            stage="S1",
            t_actual_s=18.0,
            eval_id="ema-step000860-deadbeef01",
            weight_variant="ema",
            checkpoint_step="000860",
            inference_summary="n_action_steps=8 | te=0.01",
        )
    )
    write_results_jsonl([updated_recs[0], rec_ema], out_dir / "results.jsonl")
    with pytest.raises(ValueError, match="Multiple eval_id variants"):
        backfill_result(out_dir, model_name="Jam", card_id="T1-L0-01", stage="S3")
    rc = bench_cli_main(
        [
            "add-result",
            str(out_dir),
            "--model-name",
            "Jam",
            "--card",
            "T1-L0-01",
            "--stage",
            "S4",
            "--eval-id",
            "ema-step000860-deadbeef01",
        ]
    )
    assert rc == 0
    recs_after = load_results_jsonl(out_dir / "results.jsonl")
    assert len(recs_after) == 2
    assert next(r for r in recs_after if r.eval_id == "ema-step000860-deadbeef01").stage == "S4"

    # 6) Markdown table header columns must ALWAYS match delimiter columns (no unescaped '|').
    pipe_rec = score_episode(
        EpisodeOutcome(
            card_id="T1-L0-01",
            task_id="T1",
            tier="L0",
            model_name="A|B",
            stage="S4",
            t_actual_s=10.0,
        )
    )
    md = render_summary_markdown(aggregate_results([*recs_after, pipe_rec]))
    table_lines = [ln for ln in md.splitlines() if ln.startswith("|")]
    for idx, ln in enumerate(table_lines):
        if ":---" in ln:
            hdr_cols = len(re.findall(r"(?<!\\)\|", table_lines[idx - 1]))
            sep_cols = len(re.findall(r"(?<!\\)\|", ln))
            assert hdr_cols == sep_cols, f"Broken Markdown table:\n{table_lines[idx - 1]}\n{ln}"

    # 7) _save_run_config never overwrites same-second snapshot.
    cfg1 = _save_run_config(
        out_dir,
        stamp="20261228_120000",
        model_name="Jam",
        task_identities={"T1": id_sem},
        defaults=None,
        execution_summary=None,
        tasks=["T1"],
        tiers=["L0"],
        repeats=1,
        order="card",
        auto_reset=True,
    )
    cfg2 = _save_run_config(
        out_dir,
        stamp="20261228_120000",
        model_name="Jam",
        task_identities={"T1": id_sem},
        defaults=None,
        execution_summary=None,
        tasks=["T1"],
        tiers=["L1"],
        repeats=1,
        order="card",
        auto_reset=True,
    )
    assert cfg1 != cfg2 and cfg1.is_file() and cfg2.is_file()
    assert json.loads(cfg1.read_text(encoding="utf-8"))["tiers"] == ["L0"]
    assert json.loads(cfg2.read_text(encoding="utf-8"))["tiers"] == ["L1"]


def test_checkpoint_pinning_and_post_load_verification_prevent_symlink_drift(tmp_path, monkeypatch):
    """P1-1 follow-up: Pin resolved checkpoint at selection time and verify loaded identity."""
    from alohamini.benchmark.runner import run_benchmark2pro
    from alohamini.benchmark.scoring import load_results_jsonl
    from alohamini.datasets.record import state_names

    ws = tmp_path / "ws"
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(ws))
    runs = ws / "runs"
    step400 = runs / "jam" / "checkpoints" / "000400" / "pretrained_model"
    step860 = runs / "jam" / "checkpoints" / "000860" / "pretrained_model"
    for p, step_num in ((step400, 400), (step860, 860)):
        p.mkdir(parents=True)
        (p / "policy.json").write_text(
            json.dumps(
                {
                    "kind": "jam",
                    "training": {"dataset": "pickup_fixh_570mm_rgb", "step": step_num},
                    "config": {"n_action_steps": 8},
                }
            ),
            encoding="utf-8",
        )
    live_link = runs / "jam" / "checkpoint"
    live_link.symlink_to(step400)

    clock = Clock()
    client = _ContextEvaluationClient(clock)
    names = state_names("alohamini2pro")
    loaded_paths: list[str] = []

    def fake_builder(ckpt_path, *, ckpt_device=None, ckpt_overrides=None):
        def _load():
            resolved_now = str(Path(ckpt_path).resolve())
            loaded_paths.append(resolved_now)
            p = Mock()
            p.task = "init"
            p.checkpoint = resolved_now
            p.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
            p.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}
            return p

        return _load

    # Part A: During wizard plan confirmation, training advances symlink 000400 -> 000860.
    # Because wizard pins the resolved directory at selection time, it MUST load & record 000400!
    step_answers = iter(["1", "1", "L2", "1", "", "", "4", "", ""])

    def racing_input(prompt: str) -> str:
        if "确认开始并连接机器人" in prompt:
            live_link.unlink()
            live_link.symlink_to(step860)
        return next(step_answers)

    out_a = tmp_path / "pinned_out"
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", return_value=5),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        res_a = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            checkpoint_factory_builder=fake_builder,
            interactive_setup=True,
            prompt_model_name=True,
            prompt_tiers=True,
            output_dir=out_a,
            repeats=None,
            auto_reset=False,
            dataset_name="pin_symlink_run_a",
            input_fn=racing_input,
        )
    assert loaded_paths == [str(step400.resolve())]
    recs_a = load_results_jsonl(out_a / "results.jsonl")
    assert len(recs_a) == 1
    assert recs_a[0].checkpoint_step == "000400"
    assert recs_a[0].checkpoint_path == str(step400.resolve())
    cfg_a = json.loads(Path(res_a["run_config_json"]).read_text(encoding="utf-8"))
    assert cfg_a["identities"]["T1"]["checkpoint_step"] == "000400"
    assert cfg_a["card_ids"] == ["T1-L2-01"]
    assert "policy_source" in cfg_a

    # Part B: Even if an external custom factory ignores pinning and loads 000860 when 000400
    # was planned, post-load verification MUST update identity so results record 000860!
    def drifting_factory():
        p = Mock()
        p.task = "init"
        p.checkpoint = str(step860.resolve())
        p.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
        p.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}
        return p

    out_b = tmp_path / "drift_out"
    stderr_buf = io.StringIO()
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", return_value=5),
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(stderr_buf),
    ):
        res_b = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=drifting_factory,
            primary_checkpoint_path=step400,
            model_name="jam",
            card_ids=["T1-L2-01"],
            repeats=1,
            auto_reset=False,
            output_dir=out_b,
            dataset_name="pin_symlink_run_b",
            non_interactive=True,
            judge_fn=lambda card, metrics, c: {"stage": "S4"},
        )
    recs_b = load_results_jsonl(out_b / "results.jsonl")
    assert recs_b[0].checkpoint_step == "000860"
    assert recs_b[0].checkpoint_path == str(step860.resolve())
    cfg_b = json.loads(Path(res_b["run_config_json"]).read_text(encoding="utf-8"))
    assert cfg_b["identities"]["T1"]["checkpoint_step"] == "000860"
    assert "实际加载权重身份与计划不同" in stderr_buf.getvalue()

    # A post-load resume refreshes Excel without another trial or a stale L_demo.
    import zipfile

    (out_b / "summary.xlsx").unlink()
    with patch("alohamini.client.HostClient") as host:
        resumed = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=drifting_factory,
            primary_checkpoint_path=step400,
            model_name="jam",
            card_ids=["T1-L2-01"],
            repeats=1,
            auto_reset=False,
            output_dir=out_b,
            non_interactive=True,
            resume=True,
        )
    host.assert_not_called()
    with zipfile.ZipFile(resumed["summary_xlsx"]) as zf:
        assert b"<v>4.0453</v>" in zf.read("xl/worksheets/sheet2.xml")


def test_backfill_preserves_original_safety_violations_timing_and_diagnostics(tmp_path):
    """P1-2 follow-up: Field-level backfill must preserve safety violations and measurements."""
    from alohamini.benchmark.cli import main as bench_cli_main
    from alohamini.benchmark.scoring import (
        EpisodeOutcome,
        load_results_jsonl,
        score_episode,
        write_results_jsonl,
    )

    out_dir = tmp_path / "bf_preserve"
    orig = score_episode(
        EpisodeOutcome(
            card_id="T1-L0-01",
            task_id="T1",
            tier="L0",
            model_name="Jam",
            stage="S0",
            t_actual_s=12.4,
            safety_violation=1,
            task_violations=0,
            l_actual=1.5,
            l_demo=1.2,
            retries=3,
            effective_fps=29.8,
            p95_inference_ms=18.5,
            joint_hold_events=2,
            frame_count=372,
            frame_duration_s=12.4,
            timing_source="wall_clock",
            grasp_attempts=4,
            episode_index=0,
            dataset_root="/tmp/fake_ds",
            source="real",
            notes="hit table",
            eval_id="standard-step000860-abcdef1234",
            weight_variant="standard",
            checkpoint_step="000860",
        )
    )
    assert orig.sr == 0 and orig.score == 0.0
    write_results_jsonl([orig], out_dir / "results.jsonl")

    # Updating ONLY --stage S4 via CLI must NOT wipe safety_violation, timing, trajectory, etc.!
    rc = bench_cli_main(
        [
            "add-result",
            str(out_dir),
            "--model-name",
            "Jam",
            "--card",
            "T1-L0-01",
            "--stage",
            "S4",
        ]
    )
    assert rc == 0
    recs = load_results_jsonl(out_dir / "results.jsonl")
    assert len(recs) == 1
    r = recs[0]
    assert r.eval_id == "standard-step000860-abcdef1234"
    assert r.stage == "S4"
    assert r.safety_violation == 1
    assert r.sr == 0 and r.score == 0.0
    assert r.t_actual_s == pytest.approx(12.4)
    assert r.l_actual == pytest.approx(1.5)
    assert r.retries == 3
    assert r.frame_count == 372
    assert r.timing_source == "wall_clock"
    assert r.grasp_attempts == 4
    assert r.p95_inference_ms == pytest.approx(18.5)
    assert r.joint_hold_events == 2
    assert r.dataset_root == "/tmp/fake_ds"
    assert r.notes == "hit table"

    # Explicitly clearing --safety-violation 0 allows clean success while keeping measurements!
    rc2 = bench_cli_main(
        [
            "add-result",
            str(out_dir),
            "--model-name",
            "Jam",
            "--card",
            "T1-L0-01",
            "--stage",
            "S4",
            "--safety-violation",
            "0",
        ]
    )
    assert rc2 == 0
    r2 = load_results_jsonl(out_dir / "results.jsonl")[0]
    assert r2.safety_violation == 0
    assert r2.sr == 1 and r2.score > 70.0
    assert r2.t_actual_s == pytest.approx(12.4)
    assert r2.l_actual == pytest.approx(1.5)
    assert r2.l_demo == pytest.approx(1.2)
    assert r2.retries == 3
    assert r2.frame_count == 372

    # An explicitly remeasured trajectory must also use the current reference.
    ep = np.zeros((4, 18))
    ep[:, 8] = [0, -100, 100, -100]
    dataset = _write_synthetic_lerobot_v3_dataset(tmp_path / "remeasure", [ep])
    args = ["add-result", str(out_dir), "--model-name", "Jam", "--card", "T1-L0-01"]
    assert (
        bench_cli_main([*args, "--stage", "S4", "--dataset", str(dataset), "--episode", "0"]) == 0
    )
    updated = load_results_jsonl(out_dir / "results.jsonl")[0]
    assert updated.l_actual == 5.0 and updated.l_demo == 4.0453
    assert updated.e_path == 0.8091

    # Upgrading multi-item card S2(k=1/4) -> S4 without --completed-items must not keep k=1!
    t5_orig = score_episode(
        EpisodeOutcome(
            card_id="T5-L0-01",
            task_id="T5",
            tier="L0",
            model_name="Jam",
            stage="S2",
            t_actual_s=20.0,
            completed_items=1,
            total_items=4,
            eval_id="standard-step000860-abcdef1234",
        )
    )
    write_results_jsonl([r2, t5_orig], out_dir / "results.jsonl")
    rc3 = bench_cli_main(
        [
            "add-result",
            str(out_dir),
            "--model-name",
            "Jam",
            "--card",
            "T5-L0-01",
            "--stage",
            "S4",
        ]
    )
    assert rc3 == 0
    t5_up = next(
        rec for rec in load_results_jsonl(out_dir / "results.jsonl") if rec.card_id == "T5-L0-01"
    )
    assert t5_up.sr == 1 and t5_up.completed_items == 4 and t5_up.t_actual_s == pytest.approx(20.0)


def test_score_saved_dataset_reads_each_record_own_dataset_root(tmp_path):
    """P1-3 follow-up: Offline scorer must read each record's own dataset_root, not mix runs."""
    from alohamini.benchmark.runner import score_saved_dataset
    from alohamini.benchmark.scoring import load_results_jsonl

    ds_std = _write_synthetic_alohamini_dataset(
        tmp_path / "ds_std",
        [np.linspace(0.0, 1.0, 10)[:, None] * np.ones((1, 18), dtype=np.float32)],
    )
    ds_ema = _write_synthetic_alohamini_dataset(
        tmp_path / "ds_ema",
        [np.linspace(0.0, 2.0, 25)[:, None] * np.ones((1, 18), dtype=np.float32)],
    )

    ann = tmp_path / "pending_annotations.jsonl"
    ann.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "episode_index": 0,
                        "card_id": "T1-L0-01",
                        "model_name": "Jam",
                        "eval_id": "standard-step000860-11111111",
                        "weight_variant": "standard",
                        "stage": "S4",
                        "dataset_root": str(ds_std),
                    }
                ),
                json.dumps(
                    {
                        "episode_index": 0,
                        "card_id": "T1-L0-01",
                        "model_name": "Jam",
                        "eval_id": "ema-step000860-22222222",
                        "weight_variant": "ema",
                        "stage": "S4",
                        "dataset_root": str(ds_ema),
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "offline_out"
    score_saved_dataset(ds_std, ann, output_dir=out_dir)
    recs = {r.weight_variant: r for r in load_results_jsonl(out_dir / "results.jsonl")}
    assert recs["standard"].frame_count == 10
    assert recs["standard"].dataset_root == str(ds_std.resolve())
    assert recs["ema"].frame_count == 25
    assert recs["ema"].dataset_root == str(ds_ema.resolve())

    # Missing per-record dataset_root must raise instead of silently falling back to CLI root!
    bad_ann = tmp_path / "bad_ann.jsonl"
    bad_ann.write_text(
        json.dumps(
            {
                "episode_index": 0,
                "card_id": "T1-L0-01",
                "model_name": "Jam",
                "stage": "S4",
                "dataset_root": str(tmp_path / "does_not_exist"),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="missing dataset_root"):
        score_saved_dataset(ds_std, bad_ann, output_dir=tmp_path / "bad_out")


def test_aggregate_results_prevents_collision_with_literal_disambiguated_model_name(tmp_path):
    """P2-1 follow-up: Auto-generated 'Jam [EMA]' must NEVER collide with literal 'Jam [EMA]'."""
    import zipfile

    from alohamini.benchmark.excel_export import write_summary_xlsx
    from alohamini.benchmark.scoring import (
        EpisodeOutcome,
        aggregate_results,
        disambiguate_model_labels,
        score_episode,
    )

    r_std = score_episode(
        EpisodeOutcome(
            card_id="T1-L0-01",
            task_id="T1",
            tier="L0",
            model_name="Jam",
            stage="S4",
            t_actual_s=10.0,
            eval_id="standard-step000860-11111111",
            weight_variant="standard",
            checkpoint_step="000860",
        )
    )
    r_ema = score_episode(
        EpisodeOutcome(
            card_id="T1-L0-01",
            task_id="T1",
            tier="L0",
            model_name="Jam",
            stage="S2",
            t_actual_s=20.0,
            eval_id="ema-step000860-22222222",
            weight_variant="ema",
            checkpoint_step="000860",
        )
    )
    r_literal = score_episode(
        EpisodeOutcome(
            card_id="T1-L0-01",
            task_id="T1",
            tier="L0",
            model_name="Jam [EMA]",
            stage="S0",
            t_actual_s=30.0,
            eval_id="standard-step000500-33333333",
            weight_variant="standard",
            checkpoint_step="000500",
        )
    )
    records = [r_std, r_ema, r_literal]
    lmap = disambiguate_model_labels(records)
    assert len(set(lmap.values())) == 3
    summary = aggregate_results(records)
    assert len(summary["models"]) == 3
    assert all(entry["total_trials"] == 1 for entry in summary["models"].values())
    xlsx = write_summary_xlsx(records, tmp_path / "collision_free.xlsx")
    with zipfile.ZipFile(xlsx, "r") as zf:
        s2 = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
        s3 = zf.read("xl/worksheets/sheet3.xml").decode("utf-8")
    for lbl in summary["models"]:
        assert lbl in s2 and lbl in s3


def test_round2_reviewer_hot_swap_resume_and_mixed_manifest_identity(tmp_path, monkeypatch):
    """Regression tests for Round-2 reviewer findings: policy_spec+checkpoint resume, hot-swap
    run_config updates, EMA->standard drift classification, and mixed CLI+manifest isolation.
    """
    from alohamini.benchmark.runner import run_benchmark2pro
    from alohamini.benchmark.scoring import load_results_jsonl
    from alohamini.datasets.record import state_names

    ws = tmp_path / "ws"
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(ws))
    runs = ws / "runs"
    step400_std = runs / "jam" / "checkpoints" / "000400" / "pretrained_model"
    step860_std = runs / "jam" / "checkpoints" / "000860" / "pretrained_model"
    ema_link = runs / "jam" / "checkpoint-ema"
    for p, step_num in ((step400_std, 400), (step860_std, 860)):
        p.mkdir(parents=True)
        (p / "policy.json").write_text(
            json.dumps(
                {
                    "kind": "jam",
                    "training": {"weights": "standard", "step": step_num},
                }
            ),
            encoding="utf-8",
        )
    ema_link.symlink_to(step400_std)

    clock = Clock()
    client = _ContextEvaluationClient(clock)
    names = state_names("alohamini2pro")

    def _pol_for(ckpt_p: Path):
        def _load():
            p = Mock()
            p.task = "init"
            p.checkpoint = str(ckpt_p.resolve())
            p.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
            p.select_action.side_effect = lambda snap: {n: snap.payload[n] for n in names}
            return p

        return _load

    # 1) --policy spec returning a policy with .checkpoint: resume skips without re-running!
    out_spec = tmp_path / "out_spec"
    with (
        patch(
            "alohamini.benchmark.runner._resolve_policy_factory",
            return_value=_pol_for(step400_std),
        ),
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", return_value=4),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        r1 = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory="pkg.mod:make_native",
            model_name="SpecPol",
            card_ids=["T1-L2-01"],
            repeats=1,
            auto_reset=False,
            output_dir=out_spec,
            dataset_name="r2_spec_run1",
            non_interactive=True,
            judge_fn=lambda c, m, cl: {"stage": "S4"},
        )
    assert r1["trial_count"] == 1
    host_noop = Mock(return_value=client)
    with (
        patch(
            "alohamini.benchmark.runner._resolve_policy_factory",
            return_value=_pol_for(step400_std),
        ),
        patch("alohamini.client.HostClient", host_noop),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        r2 = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory="pkg.mod:make_native",
            model_name="SpecPol",
            card_ids=["T1-L2-01"],
            repeats=1,
            auto_reset=False,
            output_dir=out_spec,
            non_interactive=True,
            resume=True,
            judge_fn=lambda c, m, cl: {"stage": "S0"},
        )
    assert host_noop.call_count == 0
    assert r2["trial_count"] == 1

    # 2) Hot-swap updates run_config.json in place AND mixed primary policy_spec does not leak!
    out_hs = tmp_path / "out_hs"
    with (
        patch(
            "alohamini.benchmark.runner._resolve_policy_factory",
            side_effect=lambda f: f if callable(f) else _pol_for(step400_std),
        ),
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", return_value=4),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        res_hs = run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory="pkg.mod:unused_default",
            task_policy_factories={"T1": _pol_for(step400_std), "T6": _pol_for(step860_std)},
            model_name="HotSwap",
            card_ids=["T1-L2-01", "T6-L2-01"],
            repeats=1,
            auto_reset=False,
            output_dir=out_hs,
            dataset_name="r2_hotswap_run",
            non_interactive=True,
            judge_fn=lambda c, m, cl: {"stage": "S4"},
        )
    cfg_hs = json.loads(Path(res_hs["run_config_json"]).read_text(encoding="utf-8"))
    assert cfg_hs["identities"]["T1"]["checkpoint_step"] == "000400"
    assert cfg_hs["identities"]["T6"]["checkpoint_step"] == "000860"
    assert "policy_specs" not in cfg_hs

    # 3) Planned EMA display_path drifting to loaded standard checkpoint -> classified 'standard'!
    out_drift = tmp_path / "out_drift"
    with (
        patch("alohamini.client.HostClient", return_value=client),
        patch("alohamini.client.time.monotonic", side_effect=lambda: clock.now),
        patch("alohamini.apps.evaluation.run_evaluation", return_value=4),
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        run_benchmark2pro(
            "127.0.0.1",
            "alohamini2pro",
            policy_factory=_pol_for(step860_std),
            primary_checkpoint_path=step400_std,
            primary_checkpoint_display_path=ema_link,
            model_name="DriftStd",
            card_ids=["T1-L2-01"],
            repeats=1,
            auto_reset=False,
            output_dir=out_drift,
            dataset_name="r2_drift_std",
            non_interactive=True,
            judge_fn=lambda c, m, cl: {"stage": "S4"},
        )
    drift_rec = load_results_jsonl(out_drift / "results.jsonl")[0]
    assert drift_rec.weight_variant == "standard"
    assert drift_rec.checkpoint_step == "000860"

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
    # Move arm_left_shoulder_pan (index 0) linearly 0 -> 100 (delta = 1.0 in dimensionless space)
    # Move lift_axis.height_mm (index 17) linearly 0 -> 300 (delta = 0.5 in dimensionless space)
    # Move x.vel (index 14) constantly at 1.0 m/s for 1.0 s (integrated displacement = 1.0 m -> 1.0)
    n = 31
    ep0 = np.zeros((n, 18), dtype=np.float32)
    ep0[:, 0] = np.linspace(0.0, 100.0, n)
    ep0[:, 14] = 1.0
    ep0[:, 17] = np.linspace(0.0, 300.0, n)

    ds_native = _write_synthetic_alohamini_dataset(tmp_path / "native", [ep0], fps=30)
    # T1 active_groups = (arm_left, arm_right) -> only index 0 moves => L == 1.0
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
    ep1 = ep0.copy()
    ep1[:, 0] = np.linspace(0.0, 200.0, n)
    ds_v3 = _write_synthetic_lerobot_v3_dataset(tmp_path / "v3", [ep0, ep1], fps=30)
    ref = calibrate_demo_reference(ds_v3, "T1")
    assert ref.episode_count == 2
    assert ref.median_t_demo_s == pytest.approx(1.0, abs=0.01)
    assert ref.median_l_demo == pytest.approx(1.5, abs=0.01)

    refs_file = save_demo_refs(tmp_path / "demo_refs.json", {"T1": ref})
    loaded = load_demo_refs(refs_file)
    assert loaded["T1"].median_l_demo == ref.median_l_demo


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
    ep_t1[:, 0] = np.linspace(0.0, 80.0, 30)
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
    with contextlib.redirect_stdout(io.StringIO()):
        assert (
            main(
                [
                    "benchmark",
                    "score-dataset",
                    str(ds),
                    "--annotations",
                    str(ann),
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
        return {name: snap.payload[name] for name in names}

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
    prompts_run2 = iter(["", "s4"])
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
        assert refs[tid].median_l_demo is not None and refs[tid].median_l_demo > 0
    assert refs["T2"].dataset_name == "wipe_whiteboard_01"
    assert refs["T2"].median_l_demo == pytest.approx(8.2993, abs=1e-4)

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
    # Also uses built-in demo_refs_v1.json automatically (T1 L_demo = 3.1473)!
    # Inputs: picker="1", ready="", tag="redo", ready="", tag="s4", ready="", tag="s3"
    sess1_inputs = iter(["1", "", "redo", "", "s4", "", "s3"])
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
    assert recs1[0].l_demo == pytest.approx(3.1473, abs=1e-4)

    # Session 2: Separate single-task checkpoint runs T3-L2 into the SAME output_dir
    # WITHOUT --benchmark-resume -> MUST preserve Session 1's T1 records (never overwrite!).
    sess2_inputs = iter(["", "s4"])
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
    assert all_recs[2].l_demo == pytest.approx(16.5359, abs=1e-4)


def test_minimal_cli_and_suite_imports_stay_stdlib_only():
    import subprocess
    import sys

    code = (
        "import sys; "
        "from alohamini.benchmark import default_cards, load_builtin_demo_refs; "
        "assert len(default_cards()) == 40; "
        "assert len(load_builtin_demo_refs()) == 6; "
        "heavy = [m for m in ('cv2', 'numpy', 'pyarrow') if m in sys.modules]; "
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
    assert recs[0].sr == 1 and recs[0].l_demo == pytest.approx(3.1473, abs=1e-4)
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
    # Real multi-step ramp commands moved displaced arm & lift smoothly back before episode 2!
    assert len(client.sent) >= 10
    last_reset_cmd = client.sent[-1][1]
    assert last_reset_cmd["arm_left_shoulder_pan.pos"] == pytest.approx(initial_pan, abs=0.5)
    assert last_reset_cmd["lift_axis.height_mm"] == pytest.approx(initial_lift, abs=0.5)
    # Post-restore measured hold cleanup MUST run with the exact returned lease identity!
    stop_reset.assert_called_once_with(client, "alohamini2pro", client.sent[-1][2])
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
            self.retracted = False

        def read(self, *, include_images=False):
            self.clock.sleep(0.02)
            snap = super().read(include_images=include_images)
            if include_images:
                snap.images = {"forward": clean_rgb if self.retracted else dirty_rgb}
            return snap

        def send_command(self, action, *, based_on):
            submitted = super().send_command(action, based_on=based_on)
            for k, v in action.items():
                if k in self.state.payload:
                    self.state.payload[k] = float(v)
            if abs(self.state.payload["arm_left_shoulder_pan.pos"]) < 0.5:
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
    assert t1_rec.l_demo == pytest.approx(3.1473, abs=1e-4)
    assert t1_rec.timing_source in ("safety_monotonic", "parquet_timestamp", "parquet_frames")

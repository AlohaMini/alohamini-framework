"""Parquet trajectory, timing, L_demo calibration, and safety metrics for AlohaMini datasets.

Supports both native `alohamini-episodes` (episodes/episode_XXXXXX/frames.parquet)
and `LeRobot v3` (data/chunk-*/*.parquet) datasets from real robots or EmbodiChain simulation.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from .suite import get_task

if TYPE_CHECKING:
    import numpy as np

# Characteristic workspace scales for base velocity integration into dimensionless path length.
_BASE_LINEAR_SCALE_M = 1.0
_BASE_ANGULAR_SCALE_DEG = 90.0
_BASE_ANGULAR_SCALE_RAD = math.pi / 2.0


@dataclass(frozen=True)
class EpisodeMetrics:
    episode_index: int
    frame_count: int
    duration_s: float
    path_length: float
    effective_fps: float | None
    p95_inference_ms: float | None
    joint_hold_events: int
    active_dimensions: tuple[str, ...]
    dataset_format: str
    frame_duration_s: float | None = None
    timing_source: str = "parquet_timestamp"
    grasp_attempts: int | None = None
    auto_retries: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


BUILTIN_DEMO_REFS_PATH = Path(__file__).resolve().parent / "assets" / "demo_refs_v1.json"
PATH_METRIC_VERSION = 2


@dataclass(frozen=True)
class DemoReference:
    task_id: str
    dataset_root: str
    episode_count: int
    median_t_demo_s: float
    mean_t_demo_s: float
    median_l_demo: float | None
    mean_l_demo: float | None
    p10_l_demo: float | None
    p90_l_demo: float | None
    active_groups: tuple[str, ...]
    dataset_format: str
    dataset_name: str = ""
    status: str = "calibrated"
    initial_pose: dict[str, float] | None = None
    path_metric_version: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> DemoReference:
        def _opt_float(val) -> float | None:
            return None if val is None else float(val)

        raw_pose = data.get("initial_pose")
        pose = (
            {str(k): float(v) for k, v in raw_pose.items()}
            if isinstance(raw_pose, dict) and raw_pose
            else None
        )

        return cls(
            task_id=str(data["task_id"]),
            dataset_root=str(data.get("dataset_root") or data.get("dataset_name") or ""),
            episode_count=int(data["episode_count"]),
            median_t_demo_s=float(data["median_t_demo_s"]),
            mean_t_demo_s=float(data["mean_t_demo_s"]),
            median_l_demo=_opt_float(data.get("median_l_demo")),
            mean_l_demo=_opt_float(data.get("mean_l_demo")),
            p10_l_demo=_opt_float(data.get("p10_l_demo")),
            p90_l_demo=_opt_float(data.get("p90_l_demo")),
            active_groups=tuple(data["active_groups"]),
            dataset_format=str(data.get("dataset_format", "unknown")),
            dataset_name=str(
                data.get("dataset_name") or Path(str(data.get("dataset_root", ""))).name
            ),
            status=str(
                data.get(
                    "status",
                    "calibrated"
                    if data.get("median_l_demo") is not None
                    else "pending_calibration",
                )
            ),
            initial_pose=pose,
            path_metric_version=data.get("path_metric_version"),
        )


def _load_info(dataset_root: Path) -> tuple[dict, str]:
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing meta/info.json in dataset: {dataset_root}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("format") == "alohamini-episodes":
        return info, "alohamini-episodes"
    if str(info.get("codebase_version", "")).startswith("v3"):
        return info, "lerobot-v3"
    raise ValueError(f"Unsupported dataset format in {info_path}")


def _state_field_names(info: dict) -> list[str]:
    feature = info.get("features", {}).get("observation.state", {})
    names = feature.get("names")
    if isinstance(names, dict):
        names = names.get("motors")
    if isinstance(names, list) and all(isinstance(n, str) for n in names):
        return names
    shape = feature.get("shape", [])
    if len(shape) == 1 and isinstance(shape[0], int) and shape[0] > 0:
        return [f"state[{i}]" for i in range(shape[0])]
    raise ValueError("meta/info.json is missing observation.state feature names")


def _state_field_units(info: dict, names: Sequence[str], root: Path) -> list[str | None]:
    """Prefer feature units, filling missing fields from the AlohaMini v3 sidecar."""

    def aligned(units) -> list[str | None]:
        if isinstance(units, dict):
            return [units.get(name) for name in names]
        if isinstance(units, list) and len(units) == len(names):
            return units
        return [None] * len(names)

    units = aligned(info["features"]["observation.state"].get("units"))
    sidecar = root / "meta" / "alohamini.json"
    if not all(units) and sidecar.is_file():
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        fallback = aligned(metadata.get("state_units"))
        return [unit or other for unit, other in zip(units, fallback, strict=True)]
    return units


def _group_of_field(name: str) -> str:
    if name.startswith("arm_left") or name.startswith("left_"):
        return "arm_left"
    if name.startswith("arm_right") or name.startswith("right_"):
        return "arm_right"
    if name in ("x.vel", "y.vel", "theta.vel") or name.startswith("base_"):
        return "base"
    if name.partition(".")[0] in ("lift_axis", "vertical_move"):
        return "lift_axis"
    return "other"


def _standard_joint_spans(robot_model: str) -> dict[str, tuple[float, bool]]:
    """Map host/joint field names to (physical_span_divisor, is_gripper) from StandardJointSpace."""
    try:
        from alohamini.calibration.joint_space import StandardJointSpace

        spec = StandardJointSpace.from_model(robot_model)
    except Exception:
        return {}
    spans: dict[str, tuple[float, bool]] = {}
    for joint_name, coord in spec.joints.items():
        lo, hi = coord.position_limits
        full_span = abs(hi - lo)
        if full_span <= 0:
            continue
        is_gripper = "gripper" in joint_name
        # Revolute arm joints map [-1, 1] (half-span divisor matches Host [-100,100]/100);
        # grippers and lift map [0, 1] (full-span divisor matches Host [0,100]/100 and mm/600).
        divisor = full_span if (is_gripper or coord.unit == "m") else (full_span / 2.0)
        spans[joint_name] = (divisor, is_gripper)
        spans[coord.host_field] = (divisor, is_gripper)
    return spans


def _dimensionless_deltas(
    states: np.ndarray,
    dt_steps: np.ndarray,
    names: Sequence[str],
    units: Sequence[str | None],
    active_indices: Sequence[int],
    *,
    robot_model: str = "alohamini2pro",
) -> np.ndarray:
    """Compute dimensionless per-step deltas across active joints (position diff or velocity*dt)."""
    import numpy as np

    if states.shape[0] < 2 or not active_indices:
        return np.zeros((0, len(active_indices)), dtype=np.float64)

    spans = _standard_joint_spans(robot_model)
    cols: list[np.ndarray] = []
    for idx in active_indices:
        name = names[idx]
        unit = units[idx]
        col = states[:, idx].astype(np.float64)
        if name in ("x.vel", "y.vel"):
            # Velocity in m/s -> integrated displacement in m / characteristic 1.0 m scale.
            step = 0.5 * (col[:-1] + col[1:]) * dt_steps / _BASE_LINEAR_SCALE_M
            cols.append(step)
            continue
        if name == "theta.vel":
            scale = (
                _BASE_ANGULAR_SCALE_RAD
                if unit in ("rad/s", "rad_s", "rad")
                else _BASE_ANGULAR_SCALE_DEG
            )
            step = 0.5 * (col[:-1] + col[1:]) * dt_steps / scale
            cols.append(step)
            continue

        diff = np.diff(col)
        if unit == "rad":
            divisor = spans[name][0] if name in spans else math.pi
        elif unit == "m":
            divisor = spans[name][0] if name in spans else 0.6
        elif unit == "mm" or (not unit and name.endswith("height_mm")):
            divisor = 600.0
        elif unit in ("standard", "normalized", "unitless"):
            divisor = 1.0
        elif unit in ("normalized[-100,100]", "percent"):
            divisor = 100.0
        else:
            # Legacy Host: shoulder_lift is an arm rotation, not the vertical axis.
            divisor = 600.0 if _group_of_field(name) == "lift_axis" else 100.0
        cols.append(diff / divisor)
    return np.column_stack(cols)


def _read_safety_jsonl(episode_dir: Path) -> tuple[float | None, int, float | None]:
    import numpy as np

    safety_path = episode_dir / "safety.jsonl"
    if not safety_path.is_file():
        return None, 0, None
    latencies_ms: list[float] = []
    hold_counts: list[int] = []
    mono_stamps: list[float] = []
    for line in safety_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            continue
        ht = item.get("host_timing")
        if isinstance(ht, dict):
            sm = ht.get("state_sample_monotonic_s")
            if isinstance(sm, (int, float)) and math.isfinite(sm):
                mono_stamps.append(float(sm))
        ct = item.get("client_timing")
        if isinstance(ct, dict):
            s = ct.get("action_sample_started_monotonic_s")
            e = ct.get("action_sample_finished_monotonic_s")
            if isinstance(s, (int, float)) and isinstance(e, (int, float)) and e >= s:
                latencies_ms.append((e - s) * 1000.0)
            if not isinstance(ht, dict) or "state_sample_monotonic_s" not in ht:
                obs_t = ct.get("observation_received_monotonic_s")
                if isinstance(obs_t, (int, float)) and math.isfinite(obs_t):
                    mono_stamps.append(float(obs_t))
        sf = item.get("safety")
        if isinstance(sf, dict):
            ev = sf.get("joint_hold_events")
            if isinstance(ev, int) and ev >= 0:
                hold_counts.append(ev)
    p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else None
    hold_delta = (max(hold_counts) - min(hold_counts)) if hold_counts else 0
    real_dur = None
    if len(mono_stamps) >= 2 and mono_stamps[-1] > mono_stamps[0]:
        real_dur = float(mono_stamps[-1] - mono_stamps[0])
    return (None if p95 is None else round(p95, 2)), int(hold_delta), real_dur


def estimate_gripper_retries(
    states: np.ndarray,
    names: Sequence[str],
    units: Sequence[str | None],
    fps: float,
    *,
    task_id: str | None = None,
    target_count: int = 1,
    robot_model: str = "alohamini2pro",
    close_threshold: float = 0.35,
    open_threshold: float = 0.55,
    min_close_s: float = 0.25,
    min_open_s: float = 0.20,
) -> tuple[int | None, int | None]:
    """Count distinct open->closed grasp cycles on gripper channels with hysteresis debounce.

    Returns (grasp_attempts, retries = max(0, grasp_attempts - target_count)).
    Returns (None, None) for non-grasping tasks (e.g., T2 whiteboard wiping).
    """
    if task_id == "T2" or states.shape[0] < 2 or fps <= 0:
        return None, None
    gripper_indices = [i for i, n in enumerate(names) if "gripper" in n.lower()]
    if not gripper_indices:
        return None, None

    spans = _standard_joint_spans(robot_model)
    min_close_frames = max(1, int(round(min_close_s * fps)))
    min_open_frames = max(1, int(round(min_open_s * fps)))
    total_attempts = 0

    for idx in gripper_indices:
        name = names[idx]
        unit = units[idx]
        raw = states[:, idx].astype(float)
        if unit == "rad" and name in spans:
            try:
                from alohamini.calibration.joint_space import StandardJointSpace

                spec = StandardJointSpace.from_model(robot_model)
                coord = next(
                    (c for k, c in spec.joints.items() if k == name or c.host_field == name), None
                )
                if coord is not None:
                    lo, hi = coord.position_limits
                    norm = (raw - lo) / max(abs(hi - lo), 1e-6)
                else:
                    norm = raw
            except Exception:
                norm = raw
        elif unit in ("standard", "normalized", "unitless"):
            norm = raw
        else:
            # Host gripper format is [0, 100] (0=closed, 100=open).
            norm = raw / 100.0

        # State machine: "init" -> wait for sustained OPEN -> wait for sustained CLOSED (+1 attempt)
        # -> wait for sustained OPEN before next attempt can trigger.
        state = "init"
        open_run = 0
        close_run = 0
        for val in norm:
            if not math.isfinite(val):
                continue
            if state in ("init", "closed"):
                if val >= open_threshold:
                    open_run += 1
                    if open_run >= min_open_frames:
                        state = "open"
                        open_run = 0
                        close_run = 0
                else:
                    open_run = 0
            elif state == "open":
                if val <= close_threshold:
                    close_run += 1
                    if close_run >= min_close_frames:
                        total_attempts += 1
                        state = "closed"
                        close_run = 0
                        open_run = 0
                else:
                    close_run = 0

    retries = max(0, total_attempts - max(1, int(target_count)))
    return int(total_attempts), int(retries)


def list_dataset_episode_ids(dataset_root: str | Path) -> list[int]:
    root = Path(dataset_root).expanduser()
    info, fmt = _load_info(root)
    if fmt == "alohamini-episodes":
        ids: list[int] = []
        ep_dir = root / "episodes"
        if ep_dir.is_dir():
            for child in sorted(ep_dir.iterdir()):
                if (
                    child.is_dir()
                    and re.fullmatch(r"episode_\d{6}", child.name)
                    and (child / "frames.parquet").is_file()
                ):
                    ids.append(int(child.name[8:]))
        return ids

    # LeRobot v3: scan episode_index from meta/episodes or data shards.
    import pyarrow.parquet as pq

    total = info.get("total_episodes")
    if isinstance(total, int) and total > 0:
        return list(range(total))
    seen: set[int] = set()
    for shard in sorted((root / "data").glob("chunk-*/*.parquet")):
        col = pq.read_table(shard, columns=["episode_index"])["episode_index"].to_pylist()
        seen.update(int(v) for v in col)
    return sorted(seen)


def _load_episode_arrays(
    root: Path, info: dict, fmt: str, episode_index: int
) -> tuple[np.ndarray, np.ndarray | None, float | None, int, float | None]:
    import numpy as np
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    if fmt == "alohamini-episodes":
        ep_dir = root / "episodes" / f"episode_{episode_index:06d}"
        parquet_path = ep_dir / "frames.parquet"
        if not parquet_path.is_file():
            raise FileNotFoundError(f"Missing episode parquet: {parquet_path}")
        pf = pq.ParquetFile(parquet_path)
        cols = ["observation.state"]
        if "timestamp" in pf.schema_arrow.names:
            cols.append("timestamp")
        table = pq.read_table(parquet_path, columns=cols)
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
        timestamps = (
            np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
            if "timestamp" in cols
            else None
        )
        p95_ms, holds, real_dur = _read_safety_jsonl(ep_dir)
        return states, timestamps, p95_ms, holds, real_dur

    # LeRobot v3
    paths: list[Path] = []
    meta_ep_files = sorted((root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if meta_ep_files:
        idx_ds = ds.dataset([str(p) for p in meta_ep_files], format="parquet")
        rows = idx_ds.to_table(
            columns=["data/chunk_index", "data/file_index"],
            filter=ds.field("episode_index") == episode_index,
        ).to_pylist()
        if len(rows) == 1:
            rel = info["data_path"].format(
                chunk_index=rows[0]["data/chunk_index"], file_index=rows[0]["data/file_index"]
            )
            paths = [root / rel]
    if not paths:
        paths = sorted((root / "data").glob("chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No Parquet data shards found in {root}")

    dataset = ds.dataset([str(p) for p in paths], format="parquet")
    avail = set(dataset.schema.names)
    cols = ["observation.state"]
    if "timestamp" in avail:
        cols.append("timestamp")
    if "frame_index" in avail:
        cols.append("frame_index")
    table = dataset.to_table(columns=cols, filter=ds.field("episode_index") == episode_index)
    if table.num_rows == 0:
        raise ValueError(f"Episode {episode_index} not found in {root}")
    if "frame_index" in avail:
        order = np.argsort(np.asarray(table["frame_index"].to_pylist(), dtype=np.int64))
    else:
        order = np.arange(table.num_rows)
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)[order]
    timestamps = (
        np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)[order]
        if "timestamp" in avail
        else None
    )
    return states, timestamps, None, 0, None


def _extract_episode_metrics_from_loaded(
    root: Path,
    info: dict,
    fmt: str,
    names: Sequence[str],
    units: Sequence[str | None],
    fps: float,
    active_idx: Sequence[int],
    episode_index: int,
    *,
    task_id: str | None = None,
    target_count: int = 1,
    robot_model: str = "alohamini2pro",
) -> tuple[EpisodeMetrics, np.ndarray]:
    import numpy as np

    states, timestamps, p95_ms, holds, safety_dur = _load_episode_arrays(
        root, info, fmt, episode_index
    )
    n_frames = int(states.shape[0])
    if n_frames == 0:
        raise ValueError(f"Episode {episode_index} in {root} contains 0 frames")

    frame_duration_s = n_frames / fps if fps > 0 else 0.0
    if safety_dur is not None and safety_dur > 0:
        duration_s = safety_dur
        timing_source = "safety_monotonic"
        eff_fps = (n_frames - 1) / duration_s if n_frames >= 2 else None
        dt_steps = np.full(
            max(0, n_frames - 1), duration_s / max(1, n_frames - 1), dtype=np.float64
        )
    elif (
        timestamps is not None
        and n_frames >= 2
        and np.all(np.isfinite(timestamps))
        and float(timestamps[-1] - timestamps[0]) > 0
    ):
        duration_s = float(timestamps[-1] - timestamps[0])
        timing_source = "parquet_timestamp"
        dt_steps = np.clip(np.diff(timestamps), 1e-4, 2.0)
        eff_fps = (n_frames - 1) / duration_s
    else:
        duration_s = frame_duration_s
        timing_source = "frame_count"
        dt_steps = np.full(max(0, n_frames - 1), 1.0 / fps, dtype=np.float64)
        eff_fps = fps if n_frames >= 2 else None

    deltas = _dimensionless_deltas(
        states, dt_steps, names, units, active_idx, robot_model=robot_model
    )
    if deltas.shape[0] > 0:
        step_norms = np.linalg.norm(deltas, axis=1)
        finite_norms = step_norms[np.isfinite(step_norms)]
        path_length = float(np.sum(finite_norms))
    else:
        path_length = 0.0

    grasp_attempts, auto_retries = estimate_gripper_retries(
        states,
        names,
        units,
        eff_fps or fps,
        task_id=task_id,
        target_count=target_count,
        robot_model=robot_model,
    )

    metrics = EpisodeMetrics(
        episode_index=int(episode_index),
        frame_count=n_frames,
        duration_s=round(duration_s, 3),
        path_length=path_length,
        effective_fps=None if eff_fps is None else round(eff_fps, 2),
        p95_inference_ms=p95_ms,
        joint_hold_events=int(holds),
        active_dimensions=tuple(names[i] for i in active_idx),
        dataset_format=fmt,
        frame_duration_s=round(frame_duration_s, 3),
        timing_source=timing_source,
        grasp_attempts=grasp_attempts,
        auto_retries=auto_retries,
    )
    return metrics, states


def extract_episode_metrics(
    dataset_root: str | Path,
    episode_index: int,
    *,
    task_id: str | None = None,
    active_groups: Sequence[str] | None = None,
    target_count: int = 1,
    robot_model: str = "alohamini2pro",
) -> EpisodeMetrics:
    """Extract duration_s (real-clock preferred), dimensionless path_length, retries, and holds."""
    root = Path(dataset_root).expanduser()
    info, fmt = _load_info(root)
    names = _state_field_names(info)
    units = _state_field_units(info, names, root)
    fps = float(info.get("fps") or 30.0)

    if active_groups is None and task_id is not None:
        active_groups = get_task(task_id).active_groups
    if active_groups is not None:
        allowed = set(active_groups)
        active_idx = [i for i, n in enumerate(names) if _group_of_field(n) in allowed]
    else:
        active_idx = list(range(len(names)))
    if not active_idx:
        active_idx = list(range(len(names)))

    metrics, _ = _extract_episode_metrics_from_loaded(
        root,
        info,
        fmt,
        names,
        units,
        fps,
        active_idx,
        episode_index,
        task_id=task_id,
        target_count=target_count,
        robot_model=robot_model,
    )
    # Calibration aggregates full-precision lengths. Round only the public episode result.
    return replace(metrics, path_length=round(metrics.path_length, 4))


def calibrate_demo_reference(
    dataset_root: str | Path,
    task_id: str,
    *,
    robot_model: str = "alohamini2pro",
    max_episodes: int | None = None,
) -> DemoReference:
    """Compute reference T_demo, dimensionless L_demo, and frame-0 initial_pose in one pass."""
    import numpy as np

    root = Path(dataset_root).expanduser().resolve()
    spec = get_task(task_id)
    episode_ids = list_dataset_episode_ids(root)
    if not episode_ids:
        raise ValueError(f"No episodes found in demonstration dataset: {root}")
    if max_episodes is not None:
        episode_ids = episode_ids[: max(1, int(max_episodes))]

    info, fmt = _load_info(root)
    names = _state_field_names(info)
    units = _state_field_units(info, names, root)
    fps = float(info.get("fps") or 30.0)
    allowed = set(spec.active_groups)
    active_idx = [i for i, n in enumerate(names) if _group_of_field(n) in allowed] or list(
        range(len(names))
    )
    # Canonical 18-DoF pose dims: arm positions, base velocities (held at 0.0), and lift height.
    pose_indices = [
        (i, n)
        for i, n in enumerate(names)
        if (
            (n.startswith(("arm_left_", "arm_right_")) and n.endswith(".pos"))
            or n in ("x.vel", "y.vel", "theta.vel", "lift_axis.height_mm")
        )
    ]
    frame0_rows: list[list[float]] = []
    durations: list[float] = []
    lengths: list[float] = []
    for ep_id in episode_ids:
        m, states = _extract_episode_metrics_from_loaded(
            root,
            info,
            fmt,
            names,
            units,
            fps,
            active_idx,
            ep_id,
            task_id=task_id,
            robot_model=robot_model,
        )
        durations.append(m.duration_s)
        lengths.append(m.path_length)
        if states.shape[0] > 0 and pose_indices:
            frame0_rows.append([float(states[0, idx]) for idx, _ in pose_indices])

    initial_pose: dict[str, float] | None = None
    if frame0_rows:
        arr0 = np.asarray(frame0_rows, dtype=np.float64)
        pose_dict: dict[str, float] = {}
        for col_i, (_, name) in enumerate(pose_indices):
            if name in ("x.vel", "y.vel", "theta.vel"):
                pose_dict[name] = 0.0
                continue
            col = arr0[:, col_i]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                continue
            val = float(np.nanmedian(finite))
            if name == "lift_axis.height_mm":
                val = max(0.0, min(600.0, val))
            elif name.endswith("_gripper.pos"):
                val = max(0.0, min(100.0, val))
            elif name.endswith(".pos"):
                val = max(-100.0, min(100.0, val))
            pose_dict[name] = round(val, 2)
        if pose_dict:
            initial_pose = pose_dict

    return DemoReference(
        task_id=task_id,
        dataset_root=root.name,
        dataset_name=root.name,
        episode_count=len(episode_ids),
        median_t_demo_s=round(float(statistics.median(durations)), 2),
        mean_t_demo_s=round(float(statistics.fmean(durations)), 2),
        median_l_demo=round(float(statistics.median(lengths)), 4),
        mean_l_demo=round(float(statistics.fmean(lengths)), 4),
        p10_l_demo=round(float(np.percentile(lengths, 10)), 4),
        p90_l_demo=round(float(np.percentile(lengths, 90)), 4),
        active_groups=spec.active_groups,
        dataset_format=fmt,
        status="calibrated",
        initial_pose=initial_pose,
        path_metric_version=PATH_METRIC_VERSION,
    )


def load_builtin_demo_refs() -> dict[str, DemoReference]:
    """Load the frozen official demonstration references shipped with the package."""
    if not BUILTIN_DEMO_REFS_PATH.is_file():
        return {}
    return load_demo_refs(BUILTIN_DEMO_REFS_PATH)


def load_demo_refs(path: str | Path) -> dict[str, DemoReference]:
    source = Path(path).expanduser()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid demo reference file: {source}")
    entries = payload.get("tasks", payload)
    return {task_id: DemoReference.from_dict(item) for task_id, item in entries.items()}


def save_demo_refs(path: str | Path, refs: dict[str, DemoReference]) -> Path:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "benchmark2pro-v1",
        "tasks": {k: v.to_dict() for k, v in sorted(refs.items())},
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target

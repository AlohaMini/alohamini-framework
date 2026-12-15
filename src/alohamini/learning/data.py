"""Training samples from AlohaMini recordings and their LeRobot v3 exports."""

import atexit
import hashlib
import json
import logging
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction
from functools import wraps
from pathlib import Path
from threading import Lock

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from alohamini.datasets.images import episode_video_path, image_path, image_rgb
from alohamini.datasets.record import StateSelection
from alohamini.datasets.tools import check_dataset, dataset_info
from alohamini.datasets.video_reader import VideoFrameCache
from alohamini.learning.data_index import EpisodeLayout, ordered_indices, recorded_frame
from alohamini.learning.data_store import FileBackedIntSequence, IndexSet, RowStore
from alohamini.learning.logging import log_stage
from alohamini.learning.processor import DEFAULT_IMAGE_SIZE, image_tensor
from alohamini.learning.state import resolve_state, select_state
from alohamini.paths import WorkspacePaths
from alohamini.policies.configuration import PolicyFeature

_CAMERA_POOLS: dict[tuple[int, int], ThreadPoolExecutor] = {}
_CAMERA_POOL_LOCK = Lock()


def _shutdown_camera_pools():
    with _CAMERA_POOL_LOCK:
        pools = list(_CAMERA_POOLS.values())
        _CAMERA_POOLS.clear()
    for pool in pools:
        pool.shutdown(wait=False)


atexit.register(_shutdown_camera_pools)


def _reset_camera_pools_after_fork():
    global _CAMERA_POOLS, _CAMERA_POOL_LOCK
    # A parent thread may have held the lock at fork. Only the calling thread survives.
    _CAMERA_POOLS = {}
    _CAMERA_POOL_LOCK = Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_camera_pools_after_fork)


def _camera_pool(max_workers):
    key = (os.getpid(), max_workers)
    with _CAMERA_POOL_LOCK:
        pool = _CAMERA_POOLS.get(key)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=max_workers)
            _CAMERA_POOLS[key] = pool
        return pool


class DatasetInspection:
    """Reuse an integrity check for unchanged views and ranks within one run.

    May be broadcast to peer ranks, but never persisted or reused across runs.
    File identity, size, modification/change times and directory membership must
    still match before reusing a result.
    """

    def __init__(self):
        self.root = self.stamp = self.report = None
        self.allow_unused_video_tail = False

    @staticmethod
    def snapshot(root):
        result = {}
        for path in [root, *root.rglob("*")]:
            stat = path.lstat()
            result[str(path.relative_to(root))] = (
                stat.st_dev,
                stat.st_ino,
                stat.st_mode,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )
        return result

    def check(self, root, *, allow_unused_video_tail=False):
        stamp = self.snapshot(root)
        if (
            root != self.root
            or stamp != self.stamp
            or allow_unused_video_tail != self.allow_unused_video_tail
        ):
            report = check_dataset(
                root, decode_images=True, allow_unused_video_tail=allow_unused_video_tail
            )
            if self.snapshot(root) != stamp:
                raise RuntimeError(
                    "Dataset changed during integrity inspection; retry on stable data"
                )
            self.root, self.stamp, self.report = root, stamp, report
            self.allow_unused_video_tail = allow_unused_video_tail
        return deepcopy(self.report)


def capture_timeline(root, episode):
    """Read unfiltered Host-clock timing for inspection before training review.

    Run check_dataset first. Camera timestamps describe read completion, not
    exposure. Missing timestamps remain NaN; never substitute the PC clock.
    This view does not resample frames or change state/action pairing.
    """
    if type(episode) is not int or episode < 0:
        raise ValueError("Episode index must be a nonnegative integer")
    root = Path(root).expanduser().resolve()
    info = json.loads((root / "meta/info.json").read_text())
    cameras = info.get("cameras", info["robot_metadata"]["cameras"])
    records = []
    with (root / "episodes" / f"episode_{episode:06d}" / "safety.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("frame_index") is not None:
                records.append(record)
    indices = np.array([r["frame_index"] for r in records], dtype=int)
    stamps = {
        camera: np.array(
            [
                (r.get("host_timing") or {})
                .get("camera_capture_monotonic_s", {})
                .get(camera, np.nan)
                for r in records
            ],
            dtype=float,
        )
        for camera in cameras
    }
    if stamps:
        physical = np.median(np.array(list(stamps.values())), axis=0)
    else:
        physical = np.array(
            [(r.get("host_timing") or {}).get("state_sample_monotonic_s", np.nan) for r in records],
            dtype=float,
        )
    nominal = indices / info["fps"]
    capture = physical - physical[0] if len(physical) else physical
    span = capture[-1] if len(capture) else np.nan
    return {
        "fps": info["fps"],
        "frame_index": indices,
        "nominal_time_s": nominal,
        "capture_time_s": capture,
        "drift_s": capture - nominal,
        "camera_intervals_s": {name: np.diff(values) for name, values in stamps.items()},
        "alignment_error_s": np.array([r.get("alignment_error_s") for r in records], dtype=float),
        "measured_fps": (len(physical) - 1) / span if span > 0 else np.nan,
    }


def inspect_feedback(root, episodes, *, state="joint_velocity,joint_current"):
    """Read raw feedback for review, without constructing or filtering training windows.

    Missing measurements remain NaN in this diagnostic view and are listed by
    episode/frame. These values are never fed into the training Dataset.
    """
    root = Path(root).expanduser().resolve()
    info = json.loads((root / "meta/info.json").read_text())
    source = None
    if info.get("codebase_version") == "v3.0":
        from alohamini.learning.lerobot import LeRobotSource

        source = LeRobotSource(root, info)
        info = source.info
    selection = StateSelection(info, state)
    columns = list(
        dict.fromkeys(
            [key for key, _, _, _ in selection.columns]
            + [mask for _, _, _, mask in selection.columns if mask]
        )
    )
    episodes = list(episodes)
    loaded = source.read_episodes(episodes, columns) if source else None
    values, locations, issues, starts = [], [], [], []
    for episode in episodes:
        rows = (
            next(loaded)[0]
            if source
            else pq.read_table(
                root / "episodes" / f"episode_{episode:06d}" / "frames.parquet", columns=columns
            ).to_pylist()
        )
        starts.append(len(values))
        for frame, row in enumerate(rows):
            try:
                value = selection.frame(row)
            except (KeyError, ValueError, IndexError, TypeError) as exc:
                value = np.full(len(selection.columns), np.nan, dtype=np.float32)
                issues.append({"episode": episode, "frame": frame, "message": str(exc)})
            values.append(value)
            locations.append((episode, frame))
    return {
        "names": selection.feature["names"],
        "units": selection.units,
        "values": np.asarray(values, dtype=np.float32).reshape(-1, len(selection.columns)),
        "locations": locations,
        "episode_starts": starts,
        "issues": issues,
    }


def _numeric_rows(path, columns, batch_rows):
    with pq.ParquetFile(path) as table:
        for batch in table.iter_batches(
            batch_size=batch_rows, columns=list(dict.fromkeys(columns))
        ):
            yield from batch.to_pylist()


def _safety_records(path):
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("frame_index") is not None:
                yield {
                    key: record.get(key)
                    for key in ("host_timing", "safety", "alignment_error_s", "client_timing")
                }


def _close_failed_initialization(initialize):
    """Release private caches even when a caller retains the failure traceback."""

    @wraps(initialize)
    def wrapped(self, *args, **kwargs):
        try:
            return initialize(self, *args, **kwargs)
        except BaseException:
            resources = [self.__dict__.get(key) for key in ("rows", "records", "sample_indices")]
            resources.extend(self.__dict__.get("_used_rows", {}).values())
            for resource in resources:
                if resource is not None:
                    try:
                        resource.close()
                    except Exception:
                        logging.getLogger(__name__).exception("Failed to close dataset cache")
            raise

    return wrapped


class AlohaMiniDataset(Dataset):
    """PyTorch dataset over AlohaMini recordings and their LeRobot v3 exports.

    By default each item is one recorded row. ``delta_indices`` selects per-field
    row offsets, e.g. {"observation.state": [-1, 0], "action": [0, 1, 2]}.
    Windowed fields gain a leading time dimension and a ``<key>_is_pad`` mask;
    boundary values are repeated, as in LeRobot's DatasetReader. Offsets follow
    the episode-local training clock. Optional fps selects whole recorded rows
    on a nearest-frame nominal grid. downsample_rate strides window anchors.

    Only episodes bound windows. All selected fields must be usable throughout
    the selected training rows; invalid values raise with their recorded episode/frame location.
    Safety events never remove samples. ``sample_indices`` maps
    Dataset indices to physical ``rows``/``records``/``locations`` indices.
    Control events and camera intervals do not split windows. Timing
    warnings remain available in ``report`` and raw timestamps in ``records``.
    ``chunk_size`` is shorthand for action offsets range(chunk_size), retained
    for existing ACT/AM-ACT callers. Numeric stored fields can also be selected
    through delta_indices; absent fields such as rewards are never synthesized.
    ``context_fields`` loads and validates additional recorded fields for data
    transforms, without adding them to model inputs or temporal windows.

    Numeric rows and diagnostic records use private file-backed stores. Each
    process lazily opens those files and has a bounded decoded-block cache;
    ``cache_size_mb`` covers both stores, not video decoders or batch tensors.
    Preparation still checks selected values and builds compact sample indices.
    """

    sample_filter = "episode_windows_v2"

    @_close_failed_initialization
    def __init__(
        self,
        root,
        *,
        episodes,
        chunk_size=None,
        delta_indices=None,
        state=StateSelection.DEFAULT,
        exclude_fixed_state=True,
        fixed_dimensions=None,
        cameras=None,
        image_size=DEFAULT_IMAGE_SIZE,
        image_resize_mode="stretch",
        image_pad_value=0.0,
        fps=None,
        downsample_rate=1,
        drop_n_first_frames=0,
        drop_n_last_frames=0,
        review_note="",
        include_task=False,
        include_action=True,
        video_cache_size=8,
        video_backend="pyav",
        camera_workers=0,
        return_uint8=False,
        inspection=None,
        allow_unannotated=False,
        context_fields=(),
        annotation_fields=None,
        loss_metadata_fields=(),
        cache_size_mb=64,
        cache_block_rows=128,
        cache_dir=None,
    ):
        self.root = Path(root).expanduser().resolve()
        if (
            isinstance(cache_size_mb, bool)
            or not isinstance(cache_size_mb, (int, float))
            or (not np.isfinite(cache_size_mb) or cache_size_mb <= 0)
        ):
            raise ValueError("cache_size_mb must be finite and positive")
        if type(cache_block_rows) is not int or cache_block_rows < 1:
            raise ValueError("cache_block_rows must be a positive integer")
        self.cache_size_mb, self.cache_block_rows = cache_size_mb, cache_block_rows
        self.cache_dir = str(
            Path(cache_dir).expanduser().resolve()
            if cache_dir is not None
            else WorkspacePaths().root / "cache" / "datasets"
        )
        if type(camera_workers) is not int or camera_workers < 0:
            raise ValueError("camera_workers must be a nonnegative integer")
        if type(return_uint8) is not bool:
            raise ValueError("return_uint8 must be a boolean")
        if type(exclude_fixed_state) is not bool:
            raise ValueError("exclude_fixed_state must be a boolean")
        self.fixed_state_excluded = exclude_fixed_state
        self.camera_workers = camera_workers
        self.return_uint8 = return_uint8
        self.video_cache = VideoFrameCache(video_cache_size, backend=video_backend)
        with log_stage(f"Checking dataset integrity and media references: {self.root}"):
            self.report = (
                inspection.check(self.root, allow_unused_video_tail=allow_unannotated)
                if inspection is not None
                else check_dataset(
                    self.root, decode_images=True, allow_unused_video_tail=allow_unannotated
                )
            )
        if not self.report["valid"]:
            raise ValueError(f"Dataset integrity check failed: {self.report['issues']}")
        logging.getLogger(__name__).info(
            "Dataset check: errors=%d warnings=%d", self.report["errors"], self.report["warnings"]
        )
        if self.report["warnings"]:
            codes = sorted(
                {issue["code"] for issue in self.report["issues"] if issue["severity"] == "warning"}
            )
            logging.getLogger(__name__).warning(
                "Dataset has %d warning(s): %s. No samples are removed by quality warnings; "
                "original timestamps are preserved. Full report is available as samples.report.",
                self.report["warnings"],
                ", ".join(codes),
            )
        self.review_note = review_note
        self.include_task = include_task
        self.info = dataset_info(self.root)
        self._storage = None
        if self.info.get("codebase_version") == "v3.0":
            from alohamini.learning.lerobot import LeRobotSource

            self._storage = LeRobotSource(self.root, self.info, allow_unannotated=allow_unannotated)
            self.info = self._storage.info
        elif self.info.get("format") == "alohamini-simulation":
            from alohamini.datasets.simulation import SimulationSource

            self._storage = SimulationSource(self.root)
            self.info = self._storage.info
        self.source_fps = self.info["fps"]
        if fps is not None and (type(fps) is not int or not 0 < fps <= self.source_fps):
            raise ValueError("fps must be a positive integer at or below the recorded FPS")
        if type(downsample_rate) is not int or downsample_rate < 1:
            raise ValueError("downsample_rate must be a positive integer")
        self.downsample_rate = downsample_rate
        self.frame_ratio = Fraction(str(self.source_fps)) / fps if fps else Fraction(1)
        if self.frame_ratio != 1:
            # The storage reader keeps the original FPS for video and timestamp lookup.
            self.info = {**self.info, "fps": fps}
        requested_annotations = {} if annotation_fields is None else annotation_fields
        self.annotation_context = annotation_fields is not None
        if not isinstance(requested_annotations, Mapping) or any(
            not isinstance(key, str) or not key or type(required) is not bool
            for key, required in requested_annotations.items()
        ):
            raise ValueError("annotation_fields must map field names to required booleans")
        missing = {
            key for key, required in requested_annotations.items()
            if required and key not in self.info["features"]
        }
        if missing:
            raise ValueError(f"Required annotation fields are absent: {sorted(missing)}")
        self.annotation_fields = tuple(
            key for key in requested_annotations if key in self.info["features"]
        )
        if self.annotation_context and "timestamp" not in self.info["features"]:
            raise ValueError("Annotations require a recorded timestamp feature")
        self.episodes = list(episodes)
        if not self.episodes or len(set(self.episodes)) != len(self.episodes):
            raise ValueError("Select unique, nonempty episode indices")
        if any(
            type(n) is not int
            or not 0
            <= n
            < (len(self._storage.episodes) if self._storage else self.report["summary"]["episodes"])
            for n in self.episodes
        ):
            raise ValueError("Episode index outside dataset")
        if chunk_size is not None and (type(chunk_size) is not int or chunk_size < 1):
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        if delta_indices is not None and not isinstance(delta_indices, Mapping):
            raise ValueError("delta_indices must map field names to integer row offsets")
        self.delta_indices = {}
        for key, offsets in (delta_indices or {}).items():
            if not isinstance(key, str):
                raise ValueError("Window field names must be strings")
            try:
                offsets = list(offsets)
            except TypeError as exc:
                raise ValueError(f"{key}: offsets must be a nonempty sequence of integers") from exc
            if not offsets or any(type(i) is not int for i in offsets):
                raise ValueError(f"{key}: offsets must be a nonempty sequence of integers")
            self.delta_indices[key] = offsets
        history = self.delta_indices.get("past_action")
        if history is not None and (
            any(i >= 0 for i in history) or history != sorted(set(history))
        ):
            raise ValueError("past_action requires strictly increasing negative row offsets")
        if chunk_size is not None:
            if "action" in self.delta_indices:
                raise ValueError("Specify either chunk_size or action delta_indices, not both")
            self.delta_indices["action"] = list(range(chunk_size))
        self.state = resolve_state(self.info, state)
        if (
            self._storage
            and self.state != "none"
            and (self.info["features"].get("observation.state") != self._storage.original_state)
        ):
            raise ValueError(
                "Selected dataset has no original state coordinates; "
                "use state='none' or export default state"
            )
        from alohamini.learning.action_fields import additional_fixed_fields

        self.extra_fixed = additional_fixed_fields(self.info, fixed_dimensions)
        self.selection = select_state(
            self.info, self.state, exclude_fixed=self.fixed_state_excluded,
            extra_fixed=self.extra_fixed,
        )
        available_cameras = self.info.get("cameras")
        if available_cameras is None:
            available_cameras = self.info["robot_metadata"]["cameras"]
        self.cameras = list(available_cameras if cameras is None else cameras)
        if len(set(self.cameras)) != len(self.cameras) or any(
            c not in available_cameras for c in self.cameras
        ):
            raise ValueError("Select available, unique camera names")
        if len(image_size) != 2 or any(type(n) is not int or n < 32 for n in image_size):
            raise ValueError("image_size must contain height/width >= 32")
        self.image_size = tuple(image_size)
        if image_resize_mode not in ("stretch", "pad") or not 0 <= image_pad_value <= 1:
            raise ValueError("Invalid image resize mode or padding value")
        self.image_resize_mode, self.image_pad_value = image_resize_mode, image_pad_value
        cache_bytes = max(2, int(cache_size_mb * 1024**2))
        record_bytes = max(1, cache_bytes // 5)
        cache_root = Path(self.cache_dir)
        if cache_root.resolve().is_relative_to(self.root):
            raise ValueError("cache_dir must be outside the source dataset directory")
        cache_root.mkdir(parents=True, exist_ok=True)
        self.rows = RowStore(
            cache_bytes=cache_bytes - record_bytes, block_rows=cache_block_rows, root=cache_root
        )
        self.records = RowStore(
            cache_bytes=record_bytes, block_rows=cache_block_rows, root=cache_root
        )
        spans = []
        self.excluded = 0
        self.table_sha256 = {}
        self.input_features = {
            f"observation.images.{c}": PolicyFeature("VISUAL", (3, *self.image_size))
            for c in self.cameras
        }
        if self.selection:
            self.input_features["observation.state"] = PolicyFeature(
                "STATE", tuple(self.selection.feature["shape"])
            )
        self.output_features = {}
        if not include_action and {"action", "past_action"} & self.delta_indices.keys():
            raise ValueError("Observation-only samples cannot request action windows")
        if include_action and "action" in self.info["features"]:
            self.output_features["action"] = PolicyFeature(
                "ACTION", tuple(self.info["features"]["action"]["shape"])
            )
        self.sample_keys = [*self.input_features, *self.output_features]
        for key in self.delta_indices:
            if key == "past_action":
                if "action" not in self.output_features:
                    raise ValueError("past_action requires recorded action")
                continue
            if key in self.sample_keys:
                continue
            feature = self.info["features"].get(key)
            if key == "observation.state" or key.startswith("observation.images."):
                raise ValueError(f"Window field is not selected by state/cameras: {key}")
            if feature is None:
                raise ValueError(f"Window field is not recorded: {key}")
            if feature["dtype"] not in {
                "float16",
                "float32",
                "float64",
                "int8",
                "int16",
                "int32",
                "int64",
                "uint8",
                "uint16",
                "uint32",
                "uint64",
                "bool",
            }:
                raise ValueError(f"Window field must be numeric: {key}")
            self.sample_keys.append(key)
            if key.startswith("observation."):
                self.input_features[key] = PolicyFeature("ENV", tuple(feature["shape"]))
        if not self.sample_keys:
            raise ValueError("Select at least one recorded field")
        if not isinstance(loss_metadata_fields, (list, tuple)) or any(
            not isinstance(key, str) or not key for key in loss_metadata_fields
        ):
            raise ValueError("loss_metadata_fields must name selected numeric fields or task")
        self.loss_metadata_fields = tuple(dict.fromkeys(loss_metadata_fields))
        if any(
            (key == "task" and not include_task)
            or (
                key != "task"
                and (key not in self.sample_keys or key.startswith("observation.images."))
            )
            for key in self.loss_metadata_fields
        ):
            raise ValueError("Loss metadata requires selected numeric fields and an enabled task")
        columns = [k for k in self.sample_keys if k != "observation.state"]
        validity = self.info.get("action_validity_fields", ()) if include_action else ()
        for key in validity:
            feature = self.info["features"].get(key, {})
            if feature.get("dtype") != "bool" or feature.get("shape") not in (
                [1], self.info["features"]["action"]["shape"]
            ):
                raise ValueError("Action validity fields must be scalar or per-coordinate booleans")
            columns.append(key)
        self.context_fields = tuple(context_fields)
        if any(key not in self.info["features"] for key in self.context_fields):
            raise ValueError("Required context field is absent from the recording")
        columns.extend(self.context_fields)
        if self.annotation_context:
            columns.extend((*self.annotation_fields, "timestamp"))
        if include_task:
            columns.append("task")
        if self.selection:
            columns.extend(k for k, _, _, _ in self.selection.columns)
            columns.extend(mask for _, _, _, mask in self.selection.columns if mask)
        for key in self.sample_keys:
            mask = self._feedback_mask(key)
            if mask:
                columns.append(mask)
        logging.getLogger(__name__).info("Loading selected episodes and sample windows")
        if self._storage:
            if hasattr(self._storage, "stream_episodes"):
                loaded = self._storage.stream_episodes(
                    self.episodes, columns, batch_size=cache_block_rows, cache_dir=cache_root
                )
            else:
                loaded = self._storage.read_episodes(self.episodes, columns)
        else:
            loaded = None
        with ExitStack() as source_resources:
            if loaded is not None:
                source_resources.callback(loaded.close)
            for number, episode in enumerate(self.episodes, 1):
                with ExitStack() as episode_resources:
                    directory = self.root / "episodes" / f"episode_{episode:06d}"
                    table_path = directory / "frames.parquet"
                    if self._storage:
                        rows, safety_path, paths = next(loaded)
                    else:
                        safety_path = directory / "safety.jsonl"
                        paths = (table_path, safety_path)
                        rows = _numeric_rows(table_path, columns, cache_block_rows)
                    if hasattr(rows, "close"):
                        episode_resources.callback(rows.close)
                    for path in paths:
                        relative = str(path.relative_to(self.root))
                        if relative not in self.table_sha256:
                            with path.open("rb") as stream:
                                self.table_sha256[relative] = hashlib.file_digest(
                                    stream, "sha256"
                                ).hexdigest()
                    start = len(self.rows)
                    if safety_path is None:
                        pairs = ((row, {}) for row in rows)
                    else:
                        records = _safety_records(safety_path)
                        episode_resources.callback(records.close)
                        pairs = zip(rows, records, strict=True)
                    next_frame = 0
                    for frame, (row, record) in enumerate(pairs):
                        if self.frame_ratio != 1:
                            if frame != next_frame:
                                continue
                            next_frame = recorded_frame(
                                len(self.rows) - start + 1, self.frame_ratio
                            )
                        self.rows.append(row)
                        self.records.append(record)
                    spans.append((episode, start, len(self.rows)))
                    if number % 10 == 0 or number == len(self.episodes):
                        logging.getLogger(__name__).info(
                            "Loaded episodes %d/%d; rows=%d",
                            number,
                            len(self.episodes),
                            len(self.rows),
                        )
        self.rows.finalize()
        self.records.finalize()
        logging.getLogger(__name__).info(
            "File-backed dataset: numeric/diagnostic cache=%.1f MiB per process; block_rows=%d",
            cache_size_mb,
            cache_block_rows,
        )
        layout = EpisodeLayout(spans, self.frame_ratio)
        self.locations = layout.view("location")
        self.segment_starts = layout.view("start")
        self.segment_ends = layout.view("end")
        logging.getLogger(__name__).info("Validating selected fields in every selected episode")
        for i in range(len(self.rows)):
            for key in dict.fromkeys([*self.sample_keys, *self.context_fields]):
                self._validate_field(i, key)
            if self.include_task:
                self._validate_field(i, "task")
        logging.getLogger(__name__).info("Constructing episode-bounded sample windows")
        self.sample_indices = FileBackedIntSequence(root=cache_root)
        self._used_rows = {
            key: IndexSet(len(self.rows), root=cache_root) for key in self.sample_keys
        }
        for name, value in (("drop_n_first_frames", drop_n_first_frames),
                            ("drop_n_last_frames", drop_n_last_frames)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if drop_n_first_frames:
            self.sample_filter = dict(
                type="episode_windows_v3", drop_n_first_frames=drop_n_first_frames,
                drop_n_last_frames=drop_n_last_frames,
            )
        if self.frame_ratio != 1 or downsample_rate != 1:
            self.sample_filter = dict(
                type="episode_windows_v4", source_fps=self.source_fps, fps=self.info["fps"],
                downsample_rate=downsample_rate, drop_n_first_frames=drop_n_first_frames,
                drop_n_last_frames=drop_n_last_frames,
            )
        for i in range(len(self.rows)):
            offset = i - self.segment_starts[i] - drop_n_first_frames
            if (offset < 0 or offset % downsample_rate
                    or i >= self.segment_ends[i] - drop_n_last_frames):
                continue
            windows, padding = self._get_query_indices(i)
            requested = {key: windows.get(key, [i]) for key in self.sample_keys}
            if "action_is_pad" in padding and padding["action_is_pad"].all():
                continue
            if validity:
                action_rows = {*requested.get("action", [i]), *windows.get("past_action", [])}
                if not all(np.all(self.rows[j][key]) for j in action_rows for key in validity):
                    continue
            self.sample_indices.append(i)
            for key, indices in requested.items():
                self._used_rows[key].update(indices)
            if "past_action" in windows:
                self._used_rows["action"].update(windows["past_action"])
        self.excluded = len(self.rows) - len(self.sample_indices)
        self.sample_indices.finalize()
        for indices in self._used_rows.values():
            indices.finalize()
        if not self.sample_indices:
            raise ValueError("No samples for the selected episodes and window configuration")
        logging.getLogger(__name__).info(
            "Samples ready: samples=%d window_excluded=%d quality_filtered=0",
            len(self),
            self.excluded,
        )

    def __len__(self):
        return len(self.sample_indices)

    def _feedback_mask(self, key):
        if key.startswith("observation.motor_"):
            mask = "motor_feedback." + key.removeprefix("observation.motor_") + "_valid"
            if mask in self.info["features"]:
                return mask
        return None

    def _validate_field(self, index, key):
        row, record = self.rows[index], self.records[index]
        try:
            if key.startswith("observation.images."):
                # Media integrity and frame correspondence were checked above.
                return
            if key == "task":
                if not isinstance(row[key], str) or not row[key].strip():
                    raise ValueError("expected nonempty task text")
                return
            if key == "observation.state":
                if self.selection is not None:
                    self.selection.frame(row)
                if key in self.context_fields:
                    values = np.asarray(row[key], dtype=np.float64)
                    if (
                        values.shape != tuple(self.info["features"][key]["shape"])
                        or not np.isfinite(values).all()
                    ):
                        raise ValueError("Invalid numeric observation context")
                if not (
                    self._storage
                    and (
                        self._storage.unannotated
                        or not getattr(self._storage, "has_safety_metadata", True)
                    )
                ) and (
                    key in self.context_fields
                    or any(
                        k == "observation.state"
                        for k, _, _, _ in (self.selection.columns if self.selection else [])
                    )
                ):
                    if (record["safety"] or {}).get("feedback_valid") is not True:
                        raise ValueError("recorded observation.state feedback_valid is not true")
                return
            value = np.asarray(row[key], dtype=np.float64)
            if value.shape != tuple(self.info["features"][key]["shape"]):
                raise ValueError("shape differs from recorded feature definition")
            if not np.isfinite(value).all():
                raise ValueError("contains non-finite values")
            mask = self._feedback_mask(key)
            if mask and (
                np.shape(row[mask]) != value.shape or not np.all(np.asarray(row[mask]) == 1)
            ):
                raise ValueError(f"{mask} marks unavailable measurements")
        except (KeyError, ValueError, IndexError, TypeError) as exc:
            episode, frame = self.locations[index]
            raise ValueError(
                f"Episode {episode}, frame {frame}: {key} unavailable: {exc}. "
                "Repair the data or explicitly select different episodes/input fields. "
                "No samples were silently filtered."
            ) from exc

    def _value(self, index, key):
        row = self.rows[index]
        if key.startswith("observation.images."):
            camera = key.removeprefix("observation.images.")
            return self._image_value(index, camera, row[key])
        if key == "observation.state":
            return torch.from_numpy(self.selection.frame(row))
        # Preserve integer/bool labels; policy preprocessing owns normalization.
        return torch.as_tensor(row[key], dtype=getattr(torch, self.info["features"][key]["dtype"]))

    def _image_value(self, index, camera, reference):
        if self._storage:
            rgb = self._storage.image(reference, camera, video_reader=self.video_cache.read_tensor)
        else:
            episode = self.root / "episodes" / f"episode_{self.locations[index][0]:06d}"
            if isinstance(reference, dict) and "frame_index" in reference:
                rgb = self.video_cache.read_tensor(
                    image_path(episode, camera, reference), reference["frame_index"]
                )
            else:
                rgb = image_rgb(episode, camera, reference)
        return self._decoded_image(rgb)

    def _decoded_image(self, rgb):
        return image_tensor(
            rgb, self.image_size, return_uint8=self.return_uint8,
            resize_mode=self.image_resize_mode, pad_value=self.image_pad_value, owned=True,
        )

    def _image_window(self, key, indices):
        camera = key.removeprefix("observation.images.")
        unique = list(dict.fromkeys(indices))
        refs = [self.rows[i][key] for i in unique]
        if self._storage and all(ref[1] is None and ref[0] == refs[0][0] for ref in refs):
            path, targets = refs[0][0], [ref[2] for ref in refs]
        elif not self._storage and all(
            isinstance(ref, dict) and "frame_index" in ref for ref in refs
        ):
            episode = self.root / "episodes" / f"episode_{self.locations[unique[0]][0]:06d}"
            path = episode_video_path(episode, camera, refs)
            targets = [ref["frame_index"] for ref in refs]
        else:
            values = {
                i: self._image_value(i, camera, ref) for i, ref in zip(unique, refs, strict=True)
            }
            return torch.stack([values[i] for i in indices])
        images = self.video_cache.map_tensors(path, targets, self._decoded_image)
        values = dict(zip(unique, images, strict=True))
        return torch.stack([values[i] for i in indices])

    def observation(self, index):
        """Return the current observation without temporal expansion."""
        row = self.sample_indices[index]
        return {key: self._value(row, key) for key in self.input_features}

    def _get_query_indices(self, index):
        """Query physical row offsets within an episode."""
        start, end = self.segment_starts[index], self.segment_ends[index]
        indices = {
            key: [max(start, min(end - 1, index + delta)) for delta in offsets]
            for key, offsets in self.delta_indices.items()
        }
        padding = {
            f"{key}_is_pad": torch.tensor(
                [index + delta < start or index + delta >= end for delta in offsets],
                dtype=torch.bool,
            )
            for key, offsets in self.delta_indices.items()
        }
        return indices, padding

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        index = self.sample_indices[index]
        indices, sample = self._get_query_indices(index)
        if "past_action" in indices:
            sample["past_action"] = torch.stack(
                [self._value(i, "action") for i in indices["past_action"]]
            )
            sample["sequence_index"] = torch.tensor(index - self.segment_starts[index])
        if self.include_task:
            task = self.rows[index]["task"]
            if not isinstance(task, str) or not task.strip():
                raise ValueError("Language-conditioned samples require a nonempty task")
            sample["task"] = task
        if self.annotation_context:
            sample["_annotations"] = self._annotations(index)

        def field(key):
            if key not in indices:
                return self._value(index, key)
            if key.startswith("observation.images."):
                return self._image_window(key, indices[key])
            values = {i: self._value(i, key) for i in dict.fromkeys(indices[key])}
            return torch.stack([values[i] for i in indices[key]])

        videos = []
        for key in self.sample_keys:
            if self.camera_workers and key.startswith("observation.images."):
                ref = self.rows[index][key]
                # Parquet embedded-image row-group caches remain single-threaded.
                if (self._storage and ref[1] is None) or (
                    not self._storage and isinstance(ref, dict) and "frame_index" in ref
                ):
                    videos.append(key)
                    continue
            sample[key] = field(key)
        if len(videos) > 1 and self.camera_workers > 1:
            self.video_cache.prepare_process()
            pool = _camera_pool(min(self.camera_workers, len(videos)))
            reads = {key: pool.submit(field, key) for key in videos}
            # Finish all reads for this sample before propagating an individual failure.
            wait(reads.values())
            sample.update((key, read.result()) for key, read in reads.items())
        else:
            sample.update((key, field(key)) for key in videos)
        return sample

    def numeric_sample(self, index, keys=None):
        """Read selected numeric windows and masks, without decoding any image."""
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        keys = (
            [k for k in self.sample_keys if not k.startswith("observation.images.")]
            if keys is None else list(keys)
        )
        if not keys or len(set(keys)) != len(keys) or any(
            k not in self.sample_keys or k.startswith("observation.images.") for k in keys
        ):
            raise ValueError("numeric_sample requires selected non-image fields")
        row = self.sample_indices[index]
        indices, padding = self._get_query_indices(row)
        result = {}
        for key in keys:
            result[key] = (
                torch.stack([self._value(i, key) for i in indices[key]])
                if key in indices else self._value(row, key)
            )
            if key + "_is_pad" in padding:
                result[key + "_is_pad"] = padding[key + "_is_pad"]
        return result

    def action_metadata(self, index):
        """Targets and requested supervision metadata for counting; no image decode."""
        row = self.sample_indices[index]
        indices, padding = self._get_query_indices(row)
        keys = ["action", *(key for key in self.loss_metadata_fields if key != "task")]
        result = self.numeric_sample(index, list(dict.fromkeys(keys)))
        # Temporal supervision can count valid video/state targets without decoding them.
        result.update(padding)
        if self.annotation_context:
            result["_annotations"] = self._annotations(row)
        if "task" in self.loss_metadata_fields:
            result["task"] = self.rows[row]["task"]
        return result

    def _annotations(self, index):
        episode, frame = self.locations[index]
        return {
            "fields": {key: deepcopy(self.rows[index][key]) for key in self.annotation_fields},
            "timestamp": float(np.asarray(self.rows[index]["timestamp"]).reshape(())),
            "episode_index": episode,
            "frame_index": frame,
        }

    def statistics(self, *, keys=None):
        """Empirical statistics of selected fields; each used physical value counted once."""
        keys = list(self._used_rows) if keys is None else list(keys)
        unknown = set(keys) - self._used_rows.keys()
        if unknown:
            raise ValueError(f"Unknown statistics fields: {sorted(unknown)}")
        means, m2s, counts = {}, {}, {}
        for key in dict.fromkeys(keys):
            indices = self._used_rows[key]
            for i in ordered_indices(indices):
                value = self._value(i, key)
                if key.startswith("observation.images.") and value.dtype == torch.uint8:
                    value = value.float() / 255
                value = value.double()
                if key.startswith("observation.images."):
                    value = value.flatten(1).T
                else:
                    value = value[None]
                batch_mean = value.mean(0)
                batch_m2 = (value - batch_mean).square().sum(0)
                count = counts.get(key, 0)
                total = count + len(value)
                delta = batch_mean - means.get(key, batch_mean)
                m2s[key] = (
                    m2s.get(key, 0) + batch_m2 + delta.square() * (count * len(value) / total)
                )
                means[key] = means.get(key, batch_mean) + delta * (len(value) / total)
                counts[key] = total
        stats = {}
        for key, mean in means.items():
            std = (m2s[key] / counts[key]).clamp_min(0).sqrt()
            if key.startswith("observation.images."):
                mean, std = mean[:, None, None], std[:, None, None]
            stats[key] = {"mean": mean.float().tolist(), "std": std.float().tolist()}
        return stats

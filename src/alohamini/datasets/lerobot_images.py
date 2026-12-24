"""Single-task LeRobot v3 datasets with embedded images or streamed MP4 views."""

import io
from contextlib import ExitStack

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from .image_statistics import ImageStatistics, sample_indices, sample_video_images
from .lerobot_tools import aggregate_stats, get_feature_stats
from .lerobotv3 import (
    DATA_FILE_BYTES,
    DATA_PATH,
    DEFAULT_FEATURES,
    EPISODE_PATH,
    VIDEO_PATH,
    _arrow_schema,
    _write_index,
    episode_metadata,
)
from .record import _write_json
from .recording_video import encoder_settings
from .statistics import RunningQuantileStats
from .video import inspect_video, video_frame_writer


def _episode_stats(rows, features):
    stats = {}
    for key, feature in features.items():
        if feature["dtype"] == "video":
            continue
        image = feature["dtype"] == "image"
        if image:
            stride = max(1, max(feature["shape"][:2]) // 150)
            samples = []
            for index in sample_indices(len(rows)):
                with Image.open(io.BytesIO(rows[index][key]["bytes"])) as rgb:
                    samples.append(np.asarray(rgb)[::stride, ::stride].copy())
            values = np.stack(samples).reshape(-1, 3)
        else:
            values = np.asarray([row[key] for row in rows]).reshape(len(rows), -1)
        if len(values) == 1:
            result = get_feature_stats(values)
        else:
            tracker = RunningQuantileStats()
            tracker.update(values)
            result = tracker.get_statistics()
        if image:
            result = {
                name: value.reshape(3, 1, 1) / 255 if name != "count" else np.array([len(rows)])
                for name, value in result.items()
            }
        stats[key] = result
    return stats


def _aggregate(episodes):
    stats = aggregate_stats(episodes)
    # LeRobot's per-episode quantile bounds, not quantiles of pooled samples.
    for key, values in stats.items():
        for name in episodes[0][key]:
            if name.startswith("q"):
                reduce = np.min if int(name[1:]) <= 50 else np.max
                values[name] = reduce([e[key][name] for e in episodes], axis=0)
    return stats


class ImageDatasetWriter:
    """Write complete episodes to a staging directory owned by the caller."""

    def __init__(self, root, *, robot_type, task, fps, features):
        if fps <= 0 or features.keys() & DEFAULT_FEATURES.keys():
            raise ValueError("Require positive fps and no reserved index fields")
        self.root = root
        self.robot_type = robot_type
        self.task = task
        self.fps = fps
        self.features = features
        self.schema = _arrow_schema(features | DEFAULT_FEATURES)
        self.rows = []
        self.episodes = []
        self.stats = []
        self.offset = 0
        self.writer = None
        self.file_number = self.file_bytes = 0
        self._videos = {}
        self._streams = ExitStack()

    def __enter__(self):
        self.root.mkdir()
        return self

    def _video(self, key):
        if key not in self._videos:
            chunk, file = divmod(len(self.episodes), 1000)
            path = self.root / VIDEO_PATH.format(video_key=key, chunk_index=chunk, file_index=file)
            path.parent.mkdir(parents=True, exist_ok=True)
            codec, options = encoder_settings("cpu")
            write = self._streams.enter_context(
                video_frame_writer(
                    path,
                    self.fps,
                    self.features[key]["shape"],
                    codec=codec,
                    options=options,
                    strict_shape=True,
                )
            )
            self._videos[key] = (path, write)
        return self._videos[key][1]

    def discard_episode(self):
        """Remove only the current unpublished attempt, retaining its episode number."""
        self._streams.close()
        for path, _ in self._videos.values():
            path.unlink(missing_ok=True)
        self._videos.clear()
        self.rows.clear()

    def add_frame(self, frame):
        if frame.keys() != self.features.keys():
            raise ValueError("Frame keys must match dataset features")
        i = len(self.rows)
        row = dict(
            timestamp=i / self.fps,
            frame_index=i,
            episode_index=len(self.episodes),
            index=self.offset + i,
            task_index=0,
        )
        for key, feature in self.features.items():
            value = np.asarray(frame[key])
            image = feature["dtype"] in ("image", "video")
            dtype = np.dtype("uint8" if image else feature["dtype"])
            if value.shape != tuple(feature["shape"]) or value.dtype != dtype:
                raise ValueError(
                    f"Expected {key} to have shape {feature['shape']} and dtype {dtype}"
                )
            if feature["dtype"] == "video":
                self._video(key)(av.VideoFrame.from_ndarray(value, format="rgb24"))
            elif image:
                buffer = io.BytesIO()
                Image.fromarray(value).save(buffer, format="PNG")
                row[key] = {"bytes": buffer.getvalue(), "path": f"frame-{i:06d}.png"}
            else:
                if not np.isfinite(value).all():
                    raise ValueError(f"Nonfinite values in {key}")
                row[key] = value.item() if value.size == 1 else value.tolist()
        self.rows.append(row)

    def save_episode(self, *, expected_frames):
        length = len(self.rows)
        if not length or length != expected_frames:
            raise ValueError(f"Expected {expected_frames} frames, captured {length}")
        self._streams.close()
        features = self.features | DEFAULT_FEATURES
        stats = _episode_stats(self.rows, features)
        media = {}
        samples = ImageStatistics()
        video_chunk, video_file = divmod(len(self.episodes), 1000)
        for key, (path, _) in self._videos.items():
            if inspect_video(path) != dict(
                frames=length, fps=self.fps, shape=features[key]["shape"]
            ):
                raise ValueError(f"Video does not match the recorded episode: {key}")
            with av.open(str(path)) as stream:
                for rgb in sample_video_images(stream, sample_indices(length)):
                    samples.update(key, rgb, source="decoded_video")
            media.update(
                {
                    f"videos/{key}/chunk_index": video_chunk,
                    f"videos/{key}/file_index": video_file,
                    f"videos/{key}/from_timestamp": 0.0,
                    f"videos/{key}/to_timestamp": length / self.fps,
                }
            )
        self._videos.clear()
        for key, values in samples.result().items():
            stats[key] = {**values, "count": np.array([length])}
        table = pa.Table.from_pylist(self.rows, schema=self.schema)
        if self.file_bytes >= DATA_FILE_BYTES:
            self.writer.close()
            self.writer = None
            self.file_number += 1
            self.file_bytes = 0
        chunk, file = divmod(self.file_number, 1000)
        if self.writer is None:
            path = self.root / DATA_PATH.format(chunk_index=chunk, file_index=file)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = pq.ParquetWriter(path, self.schema, compression="zstd")
        self.writer.write_table(table)
        self.file_bytes += table.nbytes
        episode = episode_metadata(
            len(self.episodes),
            self.task,
            length,
            self.offset,
            data_location=(chunk, file),
            meta_location=(0, 0),
        )
        episode.update(media)
        episode.update(
            {
                f"stats/{key}/{name}": value.tolist()
                for key, values in stats.items()
                for name, value in values.items()
            }
        )
        self.episodes.append(episode)
        self.stats.append(stats)
        self.offset += length
        self.rows.clear()

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self._streams.__exit__(exc_type, exc_value, traceback)
        finally:
            if self.writer is not None:
                self.writer.close()
        if exc_type is not None:
            return
        if self.rows or not self.episodes:
            raise ValueError("Dataset requires complete episodes")
        path = self.root / EPISODE_PATH.format(chunk_index=0, file_index=0)
        path.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(self.episodes), path, compression="zstd")
        _write_index(
            self.root / "meta",
            tasks=pd.Index([self.task], name="task"),
            robot_type=self.robot_type,
            episodes=len(self.episodes),
            frames=self.offset,
            fps=self.fps,
            videos=any(f["dtype"] == "video" for f in self.features.values()),
            features=self.features | DEFAULT_FEATURES,
        )
        _write_json(self.root / "meta/stats.json", _aggregate(self.stats))

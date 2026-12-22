"""Automated OpenCV whiteboard ink clearance verification for Task T2."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .scoring import WHITEBOARD_SUCCESS_THRESHOLD

_PREFERRED_CAMERAS = ("forward", "head", "front", "top", "cam_high", "overhead")


@dataclass(frozen=True)
class WhiteboardClearance:
    clearance_ratio: float
    ink_before_px: int
    ink_after_px: int
    reached_s4: bool
    threshold_used: float
    camera: str | None = None
    roi: tuple[int, int, int, int] | None = None
    debug_path: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _load_bgr(image: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"Expected HxWx3 image array, got shape {arr.shape}")
        return np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
    path = Path(image).expanduser()
    loaded = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if loaded is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return loaded


def _crop_or_warp(
    bgr: np.ndarray,
    *,
    roi: tuple[int, int, int, int] | None = None,
    quad_corners: Sequence[tuple[float, float]] | None = None,
    warp_size: tuple[int, int] = (640, 480),
) -> np.ndarray:
    if quad_corners is not None:
        pts = np.asarray(quad_corners, dtype=np.float32)
        if pts.shape != (4, 2):
            raise ValueError(f"quad_corners must have shape (4, 2), got {pts.shape}")
        w, h = int(warp_size[0]), int(warp_size[1])
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(pts, dst)
        return cv2.warpPerspective(bgr, matrix, (w, h))
    if roi is not None:
        x, y, w, h = (int(v) for v in roi)
        if w <= 0 or h <= 0:
            raise ValueError(f"ROI width/height must be positive, got {roi}")
        h_img, w_img = bgr.shape[:2]
        x0 = max(0, min(w_img - 1, x))
        y0 = max(0, min(h_img - 1, y))
        x1 = max(x0 + 1, min(w_img, x + w))
        y1 = max(y0 + 1, min(h_img, y + h))
        return bgr[y0:y1, x0:x1]
    return bgr


def _segment_ink_mask(
    bgr: np.ndarray,
    *,
    min_delta: float = 18.0,
    bg_kernel_size: int | None = None,
) -> tuple[np.ndarray, float]:
    """Segment dark or colored dry-erase ink using local background subtraction.

    Using a large local morphological closing / blur background makes ink detection
    invariant to global brightness and color-temperature shifts (T2-L2 lighting OOD).
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_chan = lab[:, :, 0]
    a_chan = lab[:, :, 1]
    b_chan = lab[:, :, 2]

    h, w = l_chan.shape
    if bg_kernel_size is None:
        k = max(21, int(round(min(h, w) * 0.08)) | 1)
    else:
        k = max(7, int(bg_kernel_size) | 1)
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    # Morphological closing preserves bright whiteboard surface while removing dark strokes.
    bg_l = cv2.morphologyEx(l_chan, cv2.MORPH_CLOSE, ellipse)
    bg_l = cv2.GaussianBlur(bg_l, (0, 0), sigmaX=max(3.0, k / 6.0))
    bg_a = cv2.GaussianBlur(a_chan, (0, 0), sigmaX=max(5.0, k / 3.0))
    bg_b = cv2.GaussianBlur(b_chan, (0, 0), sigmaX=max(5.0, k / 3.0))

    # Dark strokes drop luminance L below local bg; colored strokes also shift (a, b).
    dark_drop = np.clip(bg_l - l_chan, 0.0, 255.0)
    chroma_shift = np.hypot(a_chan - bg_a, b_chan - bg_b)
    ink_score = np.maximum(dark_drop, 0.9 * chroma_shift)

    # Robust noise floor via MAD so clean boards don't trigger on sensor grain.
    median = float(np.median(ink_score))
    mad = float(np.median(np.abs(ink_score - median)))
    threshold = max(float(min_delta), median + 6.0 * (1.4826 * mad))
    mask = (ink_score >= threshold).astype(np.uint8)

    # Remove isolated 1-pixel specks while keeping thin marker strokes intact.
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    return mask.astype(bool), float(threshold)


def compute_whiteboard_clearance(
    before_image: np.ndarray | str | Path,
    after_image: np.ndarray | str | Path,
    *,
    roi: tuple[int, int, int, int] | None = None,
    quad_corners: Sequence[tuple[float, float]] | None = None,
    min_delta: float = 18.0,
    dilation_px: int = 5,
    camera: str | None = None,
    debug_output: str | Path | None = None,
) -> WhiteboardClearance:
    """Compute objective whiteboard ink clearance ratio r in [0, 1] from before/after frames."""
    before_bgr = _crop_or_warp(_load_bgr(before_image), roi=roi, quad_corners=quad_corners)
    after_bgr = _crop_or_warp(_load_bgr(after_image), roi=roi, quad_corners=quad_corners)
    if before_bgr.shape[:2] != after_bgr.shape[:2]:
        after_bgr = cv2.resize(after_bgr, (before_bgr.shape[1], before_bgr.shape[0]))

    before_mask, thr_before = _segment_ink_mask(before_bgr, min_delta=min_delta)
    after_mask, thr_after = _segment_ink_mask(after_bgr, min_delta=min_delta)

    ink_before_px = int(before_mask.sum())
    if ink_before_px == 0:
        raise ValueError("No whiteboard marker ink detected in the initial frame")

    # Restrict remaining-ink counting to a dilated neighborhood of original strokes so
    # incidental robot shadows elsewhere on the board are not mistaken for remaining ink.
    if dilation_px > 0:
        dil_k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilation_px + 1, 2 * dilation_px + 1)
        )
        search_region = cv2.dilate(before_mask.astype(np.uint8), dil_k).astype(bool)
    else:
        search_region = before_mask

    remaining_mask = after_mask & search_region
    ink_after_px = int(remaining_mask.sum())
    ratio = float(np.clip(1.0 - (ink_after_px / ink_before_px), 0.0, 1.0))

    saved_debug: str | None = None
    if debug_output is not None:
        out_path = Path(debug_output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        overlay_before = before_bgr.copy()
        overlay_before[before_mask] = (0, 180, 0)
        overlay_after = after_bgr.copy()
        overlay_after[remaining_mask] = (0, 0, 220)
        panel = np.hstack([before_bgr, overlay_before, after_bgr, overlay_after])
        cv2.imwrite(str(out_path), panel)
        saved_debug = str(out_path)

    return WhiteboardClearance(
        clearance_ratio=round(ratio, 4),
        ink_before_px=ink_before_px,
        ink_after_px=ink_after_px,
        reached_s4=(ratio >= WHITEBOARD_SUCCESS_THRESHOLD),
        threshold_used=round(max(thr_before, thr_after), 2),
        camera=camera,
        roi=roi,
        debug_path=saved_debug,
    )


def _read_video_boundary_frames(
    video_path: Path, *, start_frame: int = 0, end_frame: int = -1
) -> tuple[np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Unable to open episode video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            if len(frames) < 2:
                raise ValueError(f"Video {video_path} has fewer than 2 readable frames")
            return frames[start_frame], frames[end_frame]
        idx_start = max(0, min(total - 1, start_frame))
        idx_end = (total + end_frame) if end_frame < 0 else end_frame
        idx_end = max(0, min(total - 1, idx_end))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx_start)
        ok_s, frame_s = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx_end)
        ok_e, frame_e = cap.read()
        if not ok_s or not ok_e or frame_s is None or frame_e is None:
            # Fallback sequential scan when container lacks exact keyframe seek index.
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            if len(frames) < 2:
                raise ValueError(f"Failed to decode boundary frames from {video_path}")
            return frames[min(idx_start, len(frames) - 1)], frames[min(idx_end, len(frames) - 1)]
        return frame_s, frame_e
    finally:
        cap.release()


def _decode_parquet_image_cell(cell) -> np.ndarray:
    if isinstance(cell, dict):
        raw = cell.get("bytes")
        path = cell.get("path")
        if raw is not None:
            buf = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Failed to decode JPEG bytes from Parquet image cell")
            return img
        if path:
            return _load_bgr(path)
    if isinstance(cell, (bytes, bytearray)):
        buf = np.frombuffer(cell, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode raw image bytes from Parquet")
        return img
    raise ValueError(f"Unsupported Parquet image cell format: {type(cell).__name__}")


def _pick_camera_name(candidates: Sequence[str], preferred: str | None) -> str:
    if preferred is not None:
        if preferred in candidates:
            return preferred
        raise ValueError(f"Camera {preferred!r} not found; available cameras: {list(candidates)}")
    for name in _PREFERRED_CAMERAS:
        if name in candidates:
            return name
    return candidates[0]


def load_episode_boundary_frames(
    episode_dir: str | Path,
    *,
    camera: str | None = None,
    start_frame: int = 0,
    end_frame: int = -1,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Load the start and end BGR frames from a saved AlohaMini episode directory."""
    ep_path = Path(episode_dir).expanduser()
    if not ep_path.is_dir():
        raise FileNotFoundError(f"Episode directory not found: {ep_path}")

    # 1. Prefer encoded MP4 video files in videos/ or episode root.
    video_map: dict[str, Path] = {}
    for folder in (ep_path / "videos", ep_path):
        if folder.is_dir():
            for mp4 in sorted(folder.glob("*.mp4")):
                cam_name = mp4.stem.removeprefix("observation.images.")
                video_map.setdefault(cam_name, mp4)
    if video_map:
        chosen = _pick_camera_name(sorted(video_map), camera)
        first, last = _read_video_boundary_frames(
            video_map[chosen], start_frame=start_frame, end_frame=end_frame
        )
        return first, last, chosen

    # 2. Fallback: JPEG bytes embedded in frames.parquet.
    parquet_path = ep_path / "frames.parquet"
    if parquet_path.is_file():
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(parquet_path)
        image_cols = [col for col in pf.schema_arrow.names if col.startswith("observation.images.")]
        if image_cols:
            cam_names = [col.removeprefix("observation.images.") for col in image_cols]
            chosen = _pick_camera_name(cam_names, camera)
            col_name = f"observation.images.{chosen}"
            values = pq.read_table(parquet_path, columns=[col_name])[col_name].to_pylist()
            if len(values) < 2:
                raise ValueError(f"Episode {ep_path} has fewer than 2 image frames")
            return (
                _decode_parquet_image_cell(values[start_frame]),
                _decode_parquet_image_cell(values[end_frame]),
                chosen,
            )

    raise FileNotFoundError(f"No camera video or image frames found in {ep_path}")


def compute_episode_whiteboard_clearance(
    episode_dir: str | Path,
    *,
    camera: str | None = None,
    roi: tuple[int, int, int, int] | None = None,
    quad_corners: Sequence[tuple[float, float]] | None = None,
    start_frame: int = 0,
    end_frame: int = -1,
    min_delta: float = 18.0,
    dilation_px: int = 5,
    debug_output: str | Path | None = None,
) -> WhiteboardClearance:
    """Compute objective whiteboard ink clearance directly from a saved evaluation episode."""
    first, last, chosen_cam = load_episode_boundary_frames(
        episode_dir, camera=camera, start_frame=start_frame, end_frame=end_frame
    )
    return compute_whiteboard_clearance(
        first,
        last,
        roi=roi,
        quad_corners=quad_corners,
        min_delta=min_delta,
        dilation_px=dilation_px,
        camera=chosen_cam,
        debug_output=debug_output,
    )


def compute_dataset_whiteboard_clearance(
    dataset_root: str | Path,
    episode_index: int,
    *,
    camera: str | None = None,
    roi: tuple[int, int, int, int] | None = None,
    quad_corners: Sequence[tuple[float, float]] | None = None,
    min_delta: float = 18.0,
    dilation_px: int = 5,
    debug_output: str | Path | None = None,
) -> WhiteboardClearance:
    """Compute T2 whiteboard clearance from an alohamini-episodes or LeRobot v3 dataset."""
    import json

    root = Path(dataset_root).expanduser()
    ep_dir = root / "episodes" / f"episode_{episode_index:06d}"
    if ep_dir.is_dir():
        return compute_episode_whiteboard_clearance(
            ep_dir,
            camera=camera,
            roi=roi,
            quad_corners=quad_corners,
            min_delta=min_delta,
            dilation_px=dilation_px,
            debug_output=debug_output,
        )

    # LeRobot v3 video lookup via meta/info.json + meta/episodes
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Episode directory and meta/info.json not found under {root}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    video_keys = [
        k
        for k, v in info.get("features", {}).items()
        if k.startswith("observation.images.") and isinstance(v, dict)
    ]
    if not video_keys:
        raise FileNotFoundError(f"No camera features recorded in {info_path}")
    cam_names = [k.removeprefix("observation.images.") for k in video_keys]
    chosen = _pick_camera_name(cam_names, camera)
    video_key = f"observation.images.{chosen}"

    video_template = info.get("video_path")
    meta_eps = sorted((root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if video_template and meta_eps:
        import pyarrow.dataset as ds

        ep_ds = ds.dataset([str(p) for p in meta_eps], format="parquet")
        avail = set(ep_ds.schema.names)
        c_col = f"videos/{video_key}/chunk_index"
        f_col = f"videos/{video_key}/file_index"
        t0_col = f"videos/{video_key}/from_timestamp"
        t1_col = f"videos/{video_key}/to_timestamp"
        cols = [c for c in (c_col, f_col, t0_col, t1_col) if c in avail]
        rows = ep_ds.to_table(
            columns=cols, filter=ds.field("episode_index") == episode_index
        ).to_pylist()
        if len(rows) == 1 and c_col in rows[0] and f_col in rows[0]:
            rel = video_template.format(
                video_key=video_key,
                chunk_index=rows[0][c_col],
                file_index=rows[0][f_col],
            )
            video_path = root / rel
            if video_path.is_file():
                fps = float(info.get("fps") or 30.0)
                start_f = int(round(float(rows[0].get(t0_col, 0.0)) * fps))
                end_ts = rows[0].get(t1_col)
                end_f = (
                    max(start_f + 1, int(round(float(end_ts) * fps)) - 1)
                    if end_ts is not None
                    else -1
                )
                first, last = _read_video_boundary_frames(
                    video_path, start_frame=start_f, end_frame=end_f
                )
                return compute_whiteboard_clearance(
                    first,
                    last,
                    roi=roi,
                    quad_corners=quad_corners,
                    min_delta=min_delta,
                    dilation_px=dilation_px,
                    camera=chosen,
                    debug_output=debug_output,
                )
    raise FileNotFoundError(f"Unable to locate video frames for episode {episode_index} in {root}")

"""Extract numbered JPEG frames at a fixed rate, respecting video display rotation."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

TAG = "[extract]"

FRAME_PATTERN = "f_%04d.jpg"
FRAME_GLOB = "f_*.jpg"


def _log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


def _require_binary(name: str) -> str:
    """Resolve an executable on PATH or fail with a clear message."""
    path = shutil.which(name)
    if path is None:
        raise SystemExit(
            f"{TAG} ERROR: '{name}' not found on PATH. "
            f"Install ffmpeg (e.g. 'sudo apt install ffmpeg') and retry."
        )
    return path


def probe_display_size(video: Path) -> tuple[int, int]:
    """Return (width, height) of the video as DISPLAYED.

    ffmpeg autorotates using the rotation metadata before any -vf filter runs,
    so the scale decision must use rotation-corrected dimensions: a portrait
    phone clip is often stored landscape + rot=90/270.
    """
    ffprobe = _require_binary("ffprobe")
    # Full -show_streams JSON: the 'stream_side_data' show_entries section only
    # exists in ffprobe >= 5; parsing the full stream dict works on 4.4 too.
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_streams",
        "-of",
        "json",
        str(video),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"{TAG} ERROR: ffprobe failed on {video}:\n{proc.stderr.strip()}")
    try:
        stream = json.loads(proc.stdout)["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
    except (KeyError, IndexError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"{TAG} ERROR: could not parse ffprobe output for {video}: {exc}") from exc

    rotation = 0
    # Modern ffprobe: displaymatrix side data; older files: 'rotate' stream tag.
    for side_data in stream.get("side_data_list", []):
        if "rotation" in side_data:
            rotation = int(round(float(side_data["rotation"])))
            break
    else:
        tag_rotate = stream.get("tags", {}).get("rotate")
        if tag_rotate is not None:
            rotation = int(round(float(tag_rotate)))

    if abs(rotation) % 180 == 90:
        width, height = height, width
    return width, height


def build_vf(fps: float, display_size: tuple[int, int], long_side: int) -> str:
    """Build the -vf chain: fps, plus a scale term when downscaling is needed.

    - long_side <= 0 disables scaling entirely.
    - No upscaling: if the display long side is already <= long_side, skip the
      scale term (this reproduces the validated landscape run, which used no
      scale).
    - Portrait (h >= w): scale=-2:{long_side} (height is the long side, as in
      the validated scale=-2:1036 run). Landscape: scale={long_side}:-2.
      -2 keeps the derived dimension even, which JPEG/SfM tooling expects.
    """
    filters = [f"fps={fps:g}"]
    width, height = display_size
    if long_side > 0 and max(width, height) > long_side:
        if height >= width:
            filters.append(f"scale=-2:{long_side}")
        else:
            filters.append(f"scale={long_side}:-2")
    return ",".join(filters)


def extract_frames(
    video: Path,
    out_dir: Path,
    fps: float = 8.0,
    long_side: int = 1920,
    force: bool = False,
) -> tuple[int, tuple[int, int]]:
    """Extract frames from `video` into `out_dir`.

    Returns (frame_count, (frame_width, frame_height)).
    """
    ffmpeg = _require_binary("ffmpeg")
    video = video.expanduser().resolve()
    if not video.is_file():
        raise SystemExit(f"{TAG} ERROR: video not found: {video}")

    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stale = sorted(out_dir.glob(FRAME_GLOB))
    if stale:
        if not force:
            # Stale frames silently poison the SfM track (mixed resolutions /
            # non-contiguous numbering with --single-camera). Refuse by default.
            raise SystemExit(
                f"{TAG} ERROR: {out_dir} already holds {len(stale)} '{FRAME_GLOB}' frames. "
                f"Pass --force to delete and re-extract."
            )
    display_size = probe_display_size(video)
    vf = build_vf(fps, display_size, long_side)
    _log(f"source display size: {display_size[0]}x{display_size[1]}  vf: '{vf}'")

    # FFmpeg may leave a valid JPEG prefix on failure. Publish only after
    # decoding and probing the replacement, keeping an earlier good run usable.
    with TemporaryDirectory(prefix=".extract-", dir=out_dir.parent) as tmp:
        staging = Path(tmp)
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-stats",
            "-y",
            "-i",
            str(video),
            "-vf",
            vf,
            "-q:v",
            "2",
            str(staging / FRAME_PATTERN),
        ]
        subprocess.run(cmd, check=True)
        frames = sorted(staging.glob(FRAME_GLOB))
        if not frames:
            raise ValueError(f"FFmpeg produced no frames from {video}")
        frame_size = probe_display_size(frames[0])
        names = {frame.name for frame in frames}
        for frame in frames:
            frame.replace(out_dir / frame.name)
        for frame in stale:
            if frame.name not in names:
                frame.unlink()
    _log(f"extracted {len(frames)} frames at {frame_size[0]}x{frame_size[1]} -> {out_dir}")
    return len(frames), frame_size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m video2sim.extract",
        description="video2sim stage 1: video -> frames directory via ffmpeg.",
    )
    parser.add_argument("video", type=Path, help="input video file (phone capture)")
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("."),
        help="pipeline working directory; defaults for other paths are relative to it (default: .)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="frames output directory (default: <workdir>/frames)",
    )
    parser.add_argument("--fps", type=float, default=8.0, help="extraction rate (default: 8)")
    parser.add_argument(
        "--long-side",
        type=int,
        default=1920,
        help="downscale so the display long side is at most this; <=0 disables scaling; "
        "never upscales (default: 1920)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="delete pre-existing f_*.jpg frames in --out instead of aborting",
    )
    args = parser.parse_args(argv)

    out_dir: Path = args.out if args.out is not None else args.workdir / "frames"
    extract_frames(args.video, out_dir, fps=args.fps, long_side=args.long_side, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())

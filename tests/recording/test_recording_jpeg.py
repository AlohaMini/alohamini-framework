"""Raw Host JPEG staging preserves bytes, RGB, final videos and recovery."""

import contextlib
import io
import json
from unittest.mock import patch

import av
import numpy as np
import pytest
from PIL import Image
from tests.datasets.test_dataset import frame, jpeg
from tests.datasets.test_dataset_tools import hashes
from tests.recording.test_recording_storage import metadata, rows

from alohamini.datasets import images as wire
from alohamini.datasets.images import decode_host_image, image_png, image_rgb
from alohamini.datasets.lerobotv3 import recover_recording
from alohamini.datasets.record import LocalDataset
from alohamini.datasets.tools import check_dataset


def populate(dataset, encoded):
    dataset.begin_episode()
    for i in range(3):
        values = frame(dataset)
        values["action"][:] = i
        assert dataset.add_frame(values, {c: encoded for c in dataset.cameras}, {})
    dataset._finish_writer()
    dataset.check_writer()


def convert_pending_to_legacy_png(dataset):
    """Reproduce the previous writer's bytes and journal without changing final metadata."""
    pending = dataset._pending
    journal = pending / "journal.jsonl"
    entries = [json.loads(line) for line in journal.read_text().splitlines()]
    for entry in entries:
        if "frame" not in entry:
            continue
        for camera in dataset.cameras:
            key = f"observation.images.{camera}"
            old = pending / entry["frame"][key]
            new = old.with_suffix(".png")
            Image.fromarray(decode_host_image(old.read_bytes())).save(new, compress_level=1)
            old.unlink()
            entry["frame"][key] = str(new.relative_to(pending))
    journal.write_text("".join(json.dumps(entry) + "\n" for entry in entries))


def test_capture_retains_wire_bytes_without_pixel_decode_or_encode(tmp_path):
    color = (240, 125, 10)
    encoded = jpeg(color, (32, 32, 3))
    root = tmp_path / "record"
    with contextlib.closing(
        LocalDataset(root, fps=30, task="pick", robot_metadata=metadata())
    ) as dataset:
        with (
            patch("cv2.imdecode", side_effect=AssertionError("Capture decoded JPEG")),
            patch("PIL.ImageFile.ImageFile.load", side_effect=AssertionError("Capture loaded pixels")),
            patch("PIL.Image.Image.save", side_effect=AssertionError("Capture re-encoded image")),
        ):
            populate(dataset, encoded)
        assert not list(dataset._pending.rglob("*.png"))
        paths = sorted(dataset._pending.rglob("*.jpg"))
        assert len(paths) == 3 and all(path.read_bytes() == encoded for path in paths)
        reference = str(paths[0].relative_to(dataset._pending))
        expected = decode_host_image(encoded)
        np.testing.assert_array_equal(image_rgb(dataset._pending, "forward", reference), expected)
        with Image.open(io.BytesIO(image_png(dataset._pending, "forward", reference))) as png:
            assert png.format == "PNG"
            np.testing.assert_array_equal(np.asarray(png), expected)
        dataset.save_episode()
    with av.open(str(next((root / "videos").rglob("*.mp4")))) as container:
        saved = next(container.decode(video=0)).to_ndarray(format="rgb24")
    np.testing.assert_allclose(saved.mean(axis=(0, 1)), color, atol=6)
    assert check_dataset(root, decode_videos=True)["valid"]


def test_jpeg_and_legacy_png_produce_identical_videos_rows_and_statistics(tmp_path):
    encoded = jpeg((240, 35, 10), (32, 32, 3))
    saved = []
    for legacy in (False, True):
        root = tmp_path / str(legacy)
        with contextlib.closing(
            LocalDataset(root, fps=30, task="pick", robot_metadata=metadata(("left", "right")))
        ) as dataset:
            populate(dataset, encoded)
            if legacy:
                convert_pending_to_legacy_png(dataset)
            dataset.save_episode()
        saved.append(root)
    left, right = saved
    assert rows(left) == rows(right)
    a, b = hashes(left), hashes(right)
    assert {k: v for k, v in a.items() if k.startswith("videos/")} == {
        k: v for k, v in b.items() if k.startswith("videos/")
    }
    assert json.loads((left / "meta/stats.json").read_text()) == json.loads(
        (right / "meta/stats.json").read_text()
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_interrupted_jpeg_and_legacy_png_recordings_recover(tmp_path, legacy):
    root = tmp_path / "record"
    dataset = LocalDataset(root, fps=30, task="pick", robot_metadata=metadata())
    populate(dataset, jpeg())
    if legacy:
        convert_pending_to_legacy_png(dataset)
    with patch("alohamini.datasets.video._encode_frames", side_effect=OSError("interrupted")):
        with pytest.raises(OSError):
            dataset.save_episode()
    dataset.close()
    before = hashes(root)
    report = recover_recording(root, tmp_path / "recovered")
    assert report["valid"], report
    assert len(rows(tmp_path / "recovered")) == 3
    assert hashes(root) == before


def test_exif_orientation_is_applied_without_changing_frame_dimensions():
    image = Image.new("RGB", (24, 16), "red")
    image.paste("blue", (12, 0, 24, 16))
    exif = Image.Exif()
    exif[274] = 2  # Mirror horizontally.
    stream = io.BytesIO()
    image.save(stream, format="JPEG", exif=exif)
    with Image.open(stream) as original:
        # The Host wire convention reverses the standard JPEG color channels.
        expected = np.asarray(original)[:, ::-1, ::-1]
    np.testing.assert_array_equal(decode_host_image(stream.getvalue()), expected)


def test_exif_rotation_that_swaps_frame_dimensions_is_rejected():
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 degrees.
    stream = io.BytesIO()
    Image.new("RGB", (24, 16)).save(stream, format="JPEG", exif=exif)
    with pytest.raises(ValueError, match="Invalid Host JPEG"):
        decode_host_image(stream.getvalue())


def test_corrupt_scan_with_intact_jpeg_headers_is_rejected():
    encoded = jpeg()
    marker = encoded.index(b"\xff\xda")
    scan = marker + 2 + int.from_bytes(encoded[marker + 2 : marker + 4], "big")
    damaged = encoded[:scan] + b"\xff\x02\xff\xd9"
    with pytest.raises(ValueError, match="Invalid Host JPEG"):
        decode_host_image(damaged)


def test_grayscale_host_frame_is_rejected():
    stream = io.BytesIO()
    Image.new("L", (24, 16)).save(stream, format="JPEG")
    with pytest.raises(ValueError, match="Invalid image format, mode or dimensions"):
        decode_host_image(stream.getvalue())


@pytest.mark.parametrize("limit", ["MAX_IMAGE_BYTES", "MAX_IMAGE_PIXELS"])
def test_oversized_frame_is_rejected_before_decoding(limit, monkeypatch):
    encoded = jpeg()
    monkeypatch.setattr(wire, limit, 1)
    with patch("PIL.ImageFile.ImageFile.load", side_effect=AssertionError("Decoded oversized image")):
        with pytest.raises(ValueError):
            decode_host_image(encoded)

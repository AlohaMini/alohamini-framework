"""Colour-based object masks and image prompts for rectified RGB views."""

import re

import cv2
import numpy as np

from .projection import CameraView

# OpenCV hue ranges. The local detector only resolves saturated colours.
_HUES = {
    "red": (0, 9),
    "orange": (15, 6),
    "yellow": (30, 9),
    "green": (60, 20),
    "cyan": (90, 9),
    "blue": (115, 15),
    "purple": (140, 9),
    "pink": (160, 10),
}
_COLOURS = dict(zip("红橙黄绿青蓝紫粉", _HUES, strict=True))


class UnsupportedColourPrompt(ValueError):
    """The description does not identify a single supported colour."""


def mask_bounds(pixels: np.ndarray):
    """Return the centroid, area and inclusive bounding box of a nonempty image mask."""
    y, x = np.nonzero(pixels)
    if not len(x):
        raise ValueError("Expected a nonempty image mask")
    center = [float(x.mean()), float(y.mean())]
    box = [int(x.min()), int(y.min()), int(x.max()), int(y.max())]
    return center, len(x), box


def segmentation_prompt(view: CameraView, *, text=None, points=None, labels=None, box=None):
    """Validate and normalize either a text prompt or a set of points and an optional box."""
    if text is not None and (not isinstance(text, str) or not text.strip()):
        raise ValueError("Text must be a non-empty object description")
    if bool(text) == (points is not None or box is not None):
        raise ValueError("Give either text or a point/box prompt")
    if points is not None:
        points = [view.pixel(point).tolist() for point in np.atleast_2d(points)]
        if labels is None:
            labels = [1] * len(points)
        if not points or len(labels) != len(points) or any(v not in (0, 1) for v in labels):
            raise ValueError("Each point needs a 0 or 1 label")
    elif labels is not None:
        raise ValueError("Labels require points")
    if box is not None:
        start, end = view.pixel(box[:2]), view.pixel(box[2:])
        if np.any(start > end):
            raise ValueError("Expected ordered box corners [x0, y0, x1, y1]")
    return dict(text=text, points=points, labels=labels, box=box)


def colour_segments(view: CameraView, *, text=None, points=None, labels=None, box=None):
    """Return up to eight (mask, confidence) pairs, largest connected component first."""
    prompt = segmentation_prompt(view, text=text, points=points, labels=labels, box=box)
    points, labels = prompt["points"], prompt["labels"]
    hue, sat, value = cv2.split(cv2.cvtColor(view.rgb, cv2.COLOR_RGB2HSV))
    visible = (sat > 75) & (value > 40)
    if text:
        words = re.findall(r"[a-z]+", text.lower()) + [
            name for symbol, name in _COLOURS.items() if symbol in text
        ]
        colours = set(words).intersection(_HUES)
        if len(colours) != 1:
            raise UnsupportedColourPrompt("Specify one colour or use a point or box")
        center, tolerance = _HUES[colours.pop()]
        difference = np.abs(hue.astype(int) - center)
        visible &= np.minimum(difference, 180 - difference) <= tolerance
    if box is not None:
        x0, y0, x1, y1 = np.rint(box).astype(int)
        visible[:y0] = visible[y1 + 1 :] = False
        visible[:, :x0] = visible[:, x1 + 1 :] = False
    count, components, stats, _ = cv2.connectedComponentsWithStats(visible.astype(np.uint8))
    candidates = sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    if points is not None:
        x, y = np.rint(points).astype(int).T
        candidates = [i for i in candidates if np.array_equal(components[y, x] == i, labels)]
    elif text and candidates:
        # Suppress colour specks only when tiny relative to the main region
        # and smaller than nine pixels. Respect explicit point and box queries.
        area = stats[:, cv2.CC_STAT_AREA]
        minimum = min(9, 0.01 * area[candidates[0]])
        candidates = [i for i in candidates if area[i] >= minimum]
    return [(components == i, 1.0) for i in candidates[:8]]

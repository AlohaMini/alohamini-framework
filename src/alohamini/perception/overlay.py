"""Annotate RGB camera images in the original pixel coordinates.

Drawing conventions adapted from Fast-RUA ff50c03 vision/overlay.py,
Copyright 2026 RobotEra Team, Apache-2.0. These labels are model inputs.
"""

import math

import cv2
import numpy as np

_COLOURS = (
    (255, 40, 40),
    (40, 220, 40),
    (60, 140, 255),
    (255, 170, 0),
    (230, 60, 230),
    (0, 230, 230),
)
_YELLOW = (255, 255, 0)


def _label(image, text, x, y, colour=(255, 255, 255), scale=0.4):
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = str(text)[:100]
    (w, h), baseline = cv2.getTextSize(text, font, scale, 1)
    x = min(max(0, x), image.shape[1] - w - 1)
    y = min(max(h + 1, y), image.shape[0] - baseline - 1)
    cv2.rectangle(image, (x - 1, y - h - 1), (x + w + 1, y + baseline), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), font, scale, colour, 1, cv2.LINE_AA)


def _bounds(shape, crop):
    h, w = shape[:2]
    if crop is None:
        return 0, 0, w, h
    box = np.asarray(crop, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("Expected a finite [x0, y0, x1, y1] crop")
    points = np.clip(box.reshape(2, 2), 0, (w, h))
    left, top = np.floor(points.min(axis=0)).astype(int).tolist()
    right, bottom = np.ceil(points.max(axis=0)).astype(int).tolist()
    if min(right - left, bottom - top) < 8:
        raise ValueError("Crop must include at least 8 x 8 pixels")
    return left, top, right, bottom


def _mark(mark, project):
    if isinstance(mark, dict):
        xy = ("world", mark["world"]) if "world" in mark else (mark.get("x"), mark.get("y"))
        mark = (*xy, mark.get("label"))
    if not isinstance(mark, (tuple, list)) or len(mark) < 2:
        raise ValueError("Expected a pixel or a world point")
    xy = project(mark[1]) if mark[0] == "world" else mark[:2]
    if xy is None:
        raise ValueError("World point is outside this view")
    x, y = map(float, xy)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Expected finite coordinates")
    return x, y, mark[2] if len(mark) > 2 else None


def render(rgb, *, cam, grid=False, marks=None, outlines=(), crop=None, zoom=None, project=None):
    """Return the annotated RGB crop and notes for missing marks and outlines."""
    x0, y0, x1, y1 = _bounds(rgb.shape, crop)
    w, h = x1 - x0, y1 - y0
    if zoom is None:
        zoom = 1 if crop is None else min(6, max(1, 640 / w, 480 / h))
    zoom = float(zoom)
    if not math.isfinite(zoom) or zoom <= 0:
        raise ValueError("Zoom must be positive and finite")
    scale = min(8, max(0.25, zoom), 1600 / max(w, h))
    size = (max(1, round(scale * w)), max(1, round(scale * h)))
    mode = cv2.INTER_NEAREST if scale >= 3 else cv2.INTER_LINEAR
    image = cv2.resize(rgb[y0:y1, x0:x1], size, interpolation=mode)
    notes = []

    def pixel(x, y):
        return round((x - x0 + 0.5) * scale - 0.5), round((y - y0 + 0.5) * scale - 0.5)

    for i, (mask, label) in enumerate(outlines):
        region = mask[y0:y1, x0:x1].astype(np.uint8)
        region = cv2.resize(region, size, interpolation=cv2.INTER_NEAREST)
        if not region.any():
            suffix = " region" if crop is not None else ""
            notes.append(f"{label or 'outline'}: not in this {cam} picture{suffix}")
            continue
        colour = _COLOURS[i % len(_COLOURS)]
        fill = image.copy()
        fill[region > 0] = colour
        cv2.addWeighted(fill, 0.25, image, 0.75, 0, dst=image)
        borders, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(image, borders, -1, colour, 2 if scale < 3 else 3, cv2.LINE_AA)
        if label:
            x, y, _, _ = cv2.boundingRect(region)
            _label(image, label, x, max(12, y - 3), colour, 0.45)

    if grid:
        step = next((s for s in (2, 5, 10, 20, 25, 40, 50, 80, 100) if s * 12 >= max(w, h)), 200)
        lines = image.copy()
        xs = range(-(-x0 // step) * step, x1, step)
        ys = range(-(-y0 // step) * step, y1, step)
        for x in xs:
            u, _ = pixel(x, y0)
            cv2.line(lines, (u, 0), (u, size[1] - 1), _YELLOW)
        for y in ys:
            _, v = pixel(x0, y)
            cv2.line(lines, (0, v), (size[0] - 1, v), _YELLOW)
        cv2.addWeighted(lines, 0.35, image, 0.65, 0, dst=image)
        spacing = 2 if len(xs) > 10 or len(ys) > 8 else 1
        for x in xs[::spacing]:
            u, _ = pixel(x, y0)
            _label(image, x, u + 2, 11)
            _label(image, x, u + 2, size[1] - 3)
        for y in ys[::spacing]:
            _, v = pixel(x0, y)
            _label(image, y, 2, v - 2)
            _label(image, y, size[0] - 30, v - 2)

    for i, mark in enumerate(marks or []):
        try:
            x, y, label = _mark(mark, project)
        except (ValueError, TypeError) as exc:
            notes.append(f"Invalid mark {i} for {cam}: {exc}")
            continue
        if not (x0 - 0.5 <= x <= x1 - 0.5 and y0 - 0.5 <= y <= y1 - 0.5):
            suffix = " region" if crop is not None else ""
            notes.append(
                f"mark {label or i} at ({x:.0f}, {y:.0f}) is outside the {cam} picture{suffix}"
            )
            continue
        u, v = pixel(x, y)
        colour = _COLOURS[i % len(_COLOURS)]
        cv2.circle(image, (u, v), 7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.circle(image, (u, v), 7, colour, 1, cv2.LINE_AA)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            cv2.line(image, (u + dx * 11, v + dy * 11), (u + dx * 2, v + dy * 2), colour)
        text = (f"{label} " if label else "") + f"({x:.0f},{y:.0f})"
        _label(image, text, u + 10, v - 7, colour, 0.42)
    title = cam if crop is None else f"{cam} x{scale:.1f} [{x0}..{x1}]x[{y0}..{y1}]"
    _label(image, title, 4, size[1] - (18 if grid else 4), _YELLOW, 0.5)
    return image, notes


def side_by_side(images, gap=6):
    height = max(image.shape[0] for image in images)
    width = sum(image.shape[1] for image in images) + gap * (len(images) - 1)
    tile = np.zeros((height, width, 3), np.uint8)
    x = 0
    for image in images:
        h, w = image.shape[:2]
        tile[:h, x : x + w] = image
        x += w
        tile[:, x : x + gap] = 255
        x += gap
    return tile

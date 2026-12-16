"""Metric object measurements from masks in a common, Z-up coordinate frame."""

from collections.abc import Iterable

import cv2
import numpy as np

from .projection import CameraView, mask_points, project_points, triangulate
from .segmentation import mask_bounds


def _foreground(view, pixels):
    """Exclude support-plane pixels bleeding through an object mask."""
    points = mask_points(view, pixels)
    if len(points) < 3:
        return points
    border = cv2.dilate(pixels.astype(np.uint8), np.ones((5, 5), np.uint8))
    neighbours = mask_points(view, (border > 0) & ~pixels)
    if len(neighbours) < 8:
        return points
    # Require a dominant, nearly level surface outside the mask and evidence
    # of a raised object inside. A flat pad must retain its own footprint.
    heights = neighbours[:, 2]
    plane = np.median(heights)
    if np.mean(np.abs(heights - plane) <= 0.003) < 0.6:
        return points
    if np.median(points[:, 2]) <= plane + 0.006:
        return points
    return points[points[:, 2] > plane + 0.002]


def _visual_hull(observations):
    """Intersect RGB silhouettes around their triangulated centre."""
    bounds = [mask_bounds(mask) for _, mask in observations]
    views = [view for view, _ in observations]
    center = triangulate((view, bound[0]) for view, bound in zip(views, bounds, strict=True))
    extent = 0.0
    for view, (_, _, box) in zip(views, bounds, strict=True):
        x0, y0, x1, y1 = box
        _, depth = project_points(view, center)
        span = max((x1 - x0 + 1) / view.K[0, 0], (y1 - y0 + 1) / view.K[1, 1])
        extent = max(extent, depth * span)
    grid = np.linspace(-extent, extent, 49)
    offsets = np.stack(np.meshgrid(grid, grid, grid), axis=-1).reshape(-1, 3)
    for view, mask in observations:
        xy, depth = project_points(view, center + offsets)
        height, width = mask.shape
        pixels = np.rint(xy)
        valid = (depth > 0) & ((pixels >= 0) & (pixels < [width, height])).all(axis=1)
        x, y = pixels[valid].astype(int).T
        offsets = offsets[valid][mask[y, x]]
    if not len(offsets) or np.any(np.abs(offsets) == extent):
        raise ValueError("Silhouettes do not bound the object. Use a wider camera baseline")
    return center + offsets


def measure_object(observations: Iterable[tuple[CameraView, np.ndarray]]) -> dict:
    """Estimate centre, size and support height in metres and grasp yaw in degrees.

    Use aligned depth where available, otherwise intersect calibrated silhouettes.
    Each view must show the same object in the same pose.
    """
    selected = []
    for view, pixels in observations:
        view.require_calibration()
        pixels = np.asarray(pixels, dtype=bool)
        if pixels.shape != view.rgb.shape[:2] or not pixels.any():
            raise ValueError("Expected a nonempty mask matching the RGB image")
        selected.append((view, pixels))
    if not selected:
        raise ValueError("No matching object")
    clouds = []
    for view, pixels in selected:
        if view.depth is None:
            continue
        cloud = _foreground(view, pixels)
        if len(cloud):
            clouds.append(cloud)
    if clouds:
        xyz = np.concatenate(clouds)
        source = "depth"
    elif len(selected) >= 2:
        xyz = _visual_hull(selected)
        source = "silhouettes"
    else:
        raise ValueError("Measuring an object requires valid depth or two calibrated masks")
    if len(xyz) < 3:
        raise ValueError("Too few valid points to measure the object")
    low, high = np.percentile(xyz[:, 2], [1, 99])
    center, (width, length), angle = cv2.minAreaRect(xyz[:, :2].astype(np.float32))
    if width > length:
        width, length = length, width
        angle += 90
    yaw = None if length < 1.1 * width else 90 - ((90 - angle) % 180)
    return dict(
        source=source,
        center=[*center, float((high + low) / 2)],
        top=float(high),
        on_z=float(low),
        size=[length, width, float(high - low)],
        grip_yaw=yaw,
    )

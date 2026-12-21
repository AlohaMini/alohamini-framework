"""Metric object measurements from masks in a common, Z-up coordinate frame."""

from collections.abc import Iterable

import cv2
import numpy as np

from .projection import CameraView, mask_points, project_points, triangulate
from .segmentation import mask_bounds


def _depth_inliers(view, pixels):
    """Reject isolated depth spikes and samples from an adjacent surface."""
    depth = view.depth
    valid = np.isfinite(depth) & (depth > 0)
    inner = cv2.erode(pixels.astype(np.uint8), np.ones((3, 3), np.uint8))
    core = depth[valid & (inner > 0)]
    if len(core) < 9:
        return pixels
    # Use the mask interior as a reference. A rare depth alone can be a
    # genuine thin feature, so only reject it with local evidence.
    low, high = np.percentile(core, (1, 99))
    gap = np.maximum(low - depth, depth - high)
    y, x = np.nonzero(pixels & valid & (gap > 0.006))
    if not len(y):
        return pixels

    def patches(array):
        return np.lib.stride_tricks.sliding_window_view(np.pad(array, 1), (3, 3))[y, x]

    neighbours = patches(depth)
    usable = np.isfinite(neighbours) & (neighbours > 0)
    # Require a much closer match to the neighbouring surface than to the core.
    delta = np.abs(neighbours - depth[y, x, None, None].astype(float))
    same = usable & (delta < gap[y, x, None, None] / 4)
    spill = np.any(same & ~patches(pixels), axis=(1, 2))
    # The central pixel itself counts as one match. Avoid deciding at holes.
    isolated = (same.sum(axis=(1, 2)) == 1) & (usable.sum(axis=(1, 2)) >= 6)
    remove = spill | isolated
    keep = pixels.copy()
    keep[y[remove], x[remove]] = False
    return keep


def _foreground(view, pixels):
    """Exclude support-plane pixels bleeding through an object mask."""
    points = mask_points(view, _depth_inliers(view, pixels))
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


def matching_masks(first, second) -> bool:
    """Test whether two calibrated outlines are consistent with a single object."""
    clouds = []
    for view, mask in (first, second):
        view.require_calibration()
        points = _foreground(view, mask) if view.depth is not None else ()
        clouds.append(points if len(points) >= 3 else None)
    if all(points is None for points in clouds):
        try:
            triangulate((view, mask_bounds(mask)[0]) for view, mask in (first, second))
        except ValueError:
            return False
        return True
    if all(points is not None for points in clouds):
        # Two objects along one viewing ray can overlap in the pictures. Check
        # the actual visible surfaces too. Allow two pixels of sampling error.
        a, b = (np.percentile(points, (1, 99), axis=0) for points in clouds)
        gap = np.maximum(a[0], b[0]) - np.minimum(a[1], b[1])
        tolerance = 0.0
        for (view, _), points in zip((first, second), clouds, strict=True):
            _, depth = project_points(view, np.median(points, axis=0))
            tolerance += depth / min(view.K[0, 0], view.K[1, 1])
        if np.any(gap > tolerance):
            return False
    for points, (view, mask) in zip(clouds, (second, first), strict=True):
        if points is None:
            continue
        pixels, z = project_points(view, points)
        height, width = mask.shape
        xy = np.rint(pixels)
        valid = (z > 0) & ((xy >= 0) & (xy < [width, height])).all(axis=1)
        x, y = xy[valid].astype(int).T
        if not len(x) or np.mean(mask[y, x]) < 0.5:
            return False
    return True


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


def _grip_orientation(xy, length, width, angle):
    """Return the jaw closing angle and whether the horizontal outline is round."""
    if width <= 0:
        return None, False
    if length >= 1.1 * width:
        return 90 - ((90 - angle) % 180), False

    # On a near-square box either pair of edges can guide the jaws. Reduce
    # modulo 90 so a change of longest edge does not flip the suggested grasp.
    hull = cv2.convexHull(xy)
    area = cv2.contourArea(hull)
    if area >= 0.90 * length * width:
        return 45 - ((45 - angle) % 90), False

    # A compact polygon can fill as much of its bounding box as a circle.
    # Check circularity independently of whether a preferred yaw was found.
    perimeter = cv2.arcLength(hull, True)
    return None, 4 * np.pi * area >= 0.95 * perimeter**2


def _covered_angle(xy):
    angles = np.sort(np.arctan2(xy[:, 1], xy[:, 0]))
    return 360 - np.degrees(np.diff(angles, append=angles[0] + 2 * np.pi).max())


def _interior_depth(view, pixels):
    # A shadow can break the mask. Use real depth only where mask pixels
    # bracket the sample in both directions. Never widen the measured object.
    x, y, w, h = cv2.boundingRect(pixels.astype(np.uint8))
    roi = pixels[y : y + h, x : x + w]
    inner = np.ones_like(roi)
    for axis in (0, 1):
        inner &= np.maximum.accumulate(roi, axis)
        inner &= np.flip(np.maximum.accumulate(np.flip(roi, axis), axis), axis)
    mask = np.zeros_like(pixels)
    mask[y : y + h, x : x + w] = inner
    return mask_points(view, mask)


def _protrusion(points, observations):
    """Mid-height section of a single vertical round boss on a broad level face."""
    base, top = np.percentile(points[:, 2], (50, 99))
    height = top - base
    if height < 0.006:
        return None
    level = (points[:, 2] - base) / height
    support = points[abs(level) < 0.06, :2]
    cap = points[level > 0.85, :2]
    if len(support) < 0.4 * len(points) or len(cap) < 20:
        return None

    # Require a solid cap well inside the surrounding face, not a rim or edge.
    center, radius = cv2.minEnclosingCircle(cap.astype(np.float32))
    hull = cv2.convexHull(support.astype(np.float32))
    outline = cv2.convexHull(cap.astype(np.float32))
    if (
        cv2.pointPolygonTest(hull, center, True) < 1.5 * radius
        or _covered_angle(support - center) < 270
        or cv2.contourArea(outline) < 0.7 * np.pi * radius**2
        or np.mean(np.linalg.norm(cap - center, axis=1) < 0.5 * radius) < 0.10
    ):
        return None

    cloud = np.concatenate([_interior_depth(v, p) for v, p in observations if v.depth is not None])
    level = (cloud[:, 2] - base) / height
    if level.max() > 1.1:
        return None  # A foreground occluder crosses the mask.
    shaft = (level > 0.1) & (level < 0.8)
    z = level[shaft] - 0.5
    xy = (cloud[shaft, :2] - center) / radius
    middle = abs(z) < 0.2
    # Demand side samples throughout the rise, including above and below the fit.
    if middle.sum() < 20 or np.min(np.histogram(z, 7, (-0.4, 0.3))[0]) < 3:
        return None

    # Fit a common axis with a mild taper: |xy - axis|² = r² + slope * z.
    design = np.column_stack((2 * xy, np.ones(len(xy)), z))
    squared = (xy[middle] ** 2).sum(axis=1)
    coeff, _, _, singular = np.linalg.lstsq(design[middle], squared, rcond=None)
    axis = coeff[:2]
    r2 = coeff[2] + axis @ axis
    predicted = r2 + coeff[3] * z
    if (
        singular[0] > 20 * singular[-1]
        or np.linalg.norm(axis) > 0.3
        or not 0.65**2 < r2 < 1.25**2
        or abs(coeff[3]) > r2
        or _covered_angle(xy[middle] - axis) < 100
    ):
        return None
    residual = abs(np.linalg.norm(xy - axis, axis=1) - np.sqrt(predicted)) * radius
    if np.percentile(residual, 95) > min(0.001, 0.08 * radius):
        return None
    return dict(
        center=[*(center + radius * axis).tolist(), float((base + top) / 2)],
        width_m=float(2 * radius * np.sqrt(r2)),
    )


def measure_object(
    observations: Iterable[tuple[CameraView, np.ndarray]], *, detect_protrusion=True
) -> dict:
    """Estimate centre, size and support height in metres and grasp yaw in degrees.

    Use aligned depth where available, otherwise intersect calibrated silhouettes.
    Each view must show the same object in the same pose.
    A round protrusion is measured independently at mid-height from RGB-D only.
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
    xy = xyz[:, :2].astype(np.float32)
    center, (width, length), angle = cv2.minAreaRect(xy)
    if width > length:
        width, length = length, width
        angle += 90
    yaw, is_round = _grip_orientation(xy, length, width, angle)
    return dict(
        source=source,
        center=[*center, float((high + low) / 2)],
        top=float(high),
        on_z=float(low),
        size=[length, width, float(high - low)],
        grip_yaw=yaw,
        round=is_round,
        protrusion=_protrusion(xyz, selected) if clouds and detect_protrusion else None,
    )

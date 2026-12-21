"""Projection between rectified RGB pixels, optical depth and a common 3D frame."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraView:
    """Rectified RGB, OpenCV optical pose and optional aligned optical Z in metres."""

    rgb: np.ndarray
    K: np.ndarray | None = None
    world_from_camera: np.ndarray | None = None
    depth: np.ndarray | None = None
    robot_mask: np.ndarray | None = None

    def __post_init__(self):
        if self.rgb.dtype != np.uint8 or self.rgb.ndim != 3 or self.rgb.shape[-1] != 3:
            raise ValueError("Expected an HWC uint8 RGB image")
        if self.depth is not None and self.depth.shape != self.rgb.shape[:2]:
            raise ValueError("Depth must be aligned with the RGB image")
        if self.robot_mask is not None and (
            self.robot_mask.shape != self.rgb.shape[:2] or self.robot_mask.dtype != bool
        ):
            raise ValueError("Expected a boolean robot mask aligned with RGB")
        if self.K is not None and (
            self.K.shape != (3, 3)
            or not np.isfinite(self.K).all()
            or min(self.K[0, 0], self.K[1, 1]) <= 0
            or not np.allclose(self.K[2], (0, 0, 1))
        ):
            raise ValueError("Invalid camera intrinsics")
        pose = self.world_from_camera
        if pose is not None and (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], (0, 0, 0, 1))
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) <= 0
        ):
            raise ValueError("Invalid camera pose")

    def require_calibration(self):
        if self.K is None or self.world_from_camera is None or np.linalg.cond(self.K) > 1e10:
            raise ValueError("Camera requires valid intrinsics and an optical pose")

    def pixel(self, xy) -> np.ndarray:
        """Validate a pixel in this view, retaining subpixel precision."""
        pixel = np.asarray(xy, dtype=float)
        height, width = self.rgb.shape[:2]
        if pixel.shape != (2,) or not np.all((pixel >= 0) & (pixel <= [width - 1, height - 1])):
            raise ValueError("Expected an in-frame pixel [x, y]")
        return pixel


def project_points(view: CameraView, xyz):
    """Return pixel coordinates and optical Z, including points outside the image."""
    view.require_calibration()
    pose = view.world_from_camera
    optical = (xyz - pose[:3, 3]) @ pose[:3, :3]
    pixels = optical @ view.K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = pixels[..., :2] / pixels[..., 2:]
    return xy, optical[..., 2]


def _world_rays(view, xy):
    view.require_calibration()
    # Keep optical Z equal to one so that an aligned depth scales the ray directly.
    pixels = np.column_stack((xy, np.ones(len(xy))))
    return pixels @ np.linalg.inv(view.K).T @ view.world_from_camera[:3, :3].T


def world_to_pixel(view: CameraView, xyz) -> np.ndarray | None:
    """Return the pixel of a visible point, or None outside the camera frustum."""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("Expected a finite world point [x, y, z]")
    xy, depth = project_points(view, xyz)
    height, width = view.rgb.shape[:2]
    if depth <= 0 or not np.all((xy >= 0) & (xy <= [width - 1, height - 1])):
        return None
    return xy


def pixel_to_world(view: CameraView, xy, *, z=None, pair=None) -> np.ndarray:
    """Back-project a pixel with aligned Z, a known horizontal plane or (view, pixel)."""
    if pair is not None:
        if z is not None or len(pair) != 2:
            raise ValueError("Provide a second view and pixel without z")
        return triangulate([(view, xy), pair])
    pixel = view.pixel(xy)
    ray = _world_rays(view, [pixel])[0]
    origin = view.world_from_camera[:3, 3]
    if z is not None:
        if abs(ray[2]) < 1e-8:
            raise ValueError("Viewing ray is parallel to the height plane")
        depth = (float(z) - origin[2]) / ray[2]
    else:
        if view.depth is None:
            raise ValueError("RGB localization requires z or pair")
        x, y = np.rint(pixel).astype(int)
        depth = view.depth[y, x]
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError("Expected a positive finite optical depth")
    return origin + ray * depth


def mask_points(view: CameraView, pixels: np.ndarray) -> np.ndarray:
    """Back-project the mask's valid aligned depths to an N x 3 point cloud in metres."""
    if view.depth is None or pixels.shape != view.rgb.shape[:2]:
        raise ValueError("Expected aligned depth and a matching image mask")
    y, x = np.nonzero(np.asarray(pixels, bool) & np.isfinite(view.depth) & (view.depth > 0))
    rays = _world_rays(view, np.column_stack((x, y)))
    return view.world_from_camera[:3, 3] + rays * view.depth[y, x, None]


def triangulate(observations) -> np.ndarray:
    """Locate a common point from two or more (view, pixel) correspondences."""
    observations = [(view, view.pixel(xy)) for view, xy in observations]
    if len(observations) < 2:
        raise ValueError("Triangulation requires at least two observations")
    rays = np.array([_world_rays(view, [xy])[0] for view, xy in observations])
    origins = np.array([view.world_from_camera[:3, 3] for view, _ in observations])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    # Least-squares intersection of lines, measured perpendicular to each ray.
    projectors = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    system = projectors.sum(axis=0)
    if np.linalg.cond(system) > 1e4:
        raise ValueError("Triangulation requires distinct viewing directions")
    xyz = np.linalg.solve(system, np.einsum("nij,nj->i", projectors, origins))
    for view, xy in observations:
        projected, depth = project_points(view, xyz)
        if depth <= 0 or np.linalg.norm(projected - xy) > 3:
            raise ValueError("Inconsistent pixel correspondences for triangulation")
    return xyz

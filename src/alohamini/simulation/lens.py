"""OpenCV optical intrinsics and inverse distortion maps for native renderers."""

from functools import cached_property

import numpy as np


class Lens:
    """A frozen numeric calibration snapshot; no external file lookup at runtime."""

    def __init__(self, specification):
        self.size = tuple(specification["resolution"])
        if len(self.size) != 2 or any(type(x) is not int or x < 4 for x in self.size):
            raise ValueError("Camera resolution must be [width, height], each >= 4")
        self.K = np.array(specification["K"], dtype=float, copy=True)
        self.D = np.array(specification["D"], dtype=float, copy=True)
        self.kind = specification["distortion_model"]
        if (
            self.K.shape != (3, 3)
            or not np.isfinite(self.K).all()
            or not np.isfinite(self.D).all()
            or self.K[0, 0] <= 0
            or self.K[1, 1] <= 0
            or not np.array_equal(self.K[2], [0, 0, 1])
            or self.K[0, 1] != 0
            or self.K[1, 0] != 0
        ):
            raise ValueError("Camera K must have finite positive focal lengths and zero skew")
        valid_counts = {"plumb_bob": (4, 5, 8, 12, 14), "equidistant": (4,)}.get(self.kind)
        if valid_counts is None or self.D.ndim != 1 or self.D.shape[0] not in valid_counts:
            raise ValueError(
                "Use plumb_bob with 4/5/8/12/14 or equidistant with 4 distortion coefficients"
            )
        self.K.flags.writeable = self.D.flags.writeable = False

    def rays(self, pixels):
        import cv2

        uv = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
        if self.kind == "equidistant":
            xy = cv2.fisheye.undistortPoints(uv, self.K, self.D).reshape(-1, 2)
        else:
            xy = cv2.undistortPointsIter(
                uv,
                self.K,
                self.D,
                None,
                None,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10),
            ).reshape(-1, 2)
        xyz = np.c_[xy, np.ones(len(xy))].reshape(-1, 1, 3)
        project = cv2.fisheye.projectPoints if self.kind == "equidistant" else cv2.projectPoints
        restored = project(xyz, np.zeros(3), np.zeros(3), self.K, self.D)[0]
        if (
            not np.isfinite(xy).all()
            or np.max(np.abs(xy)) > 100
            or np.max(np.linalg.norm(restored - uv, axis=2)) > 0.1
        ):
            raise ValueError(
                "Camera distortion cannot invert the complete image; review calibration"
            )
        return xy

    @cached_property
    def rendering(self):
        """Ideal frustum and inverse warp covering every raw pixel, including corners."""
        width, height = self.size
        y, x = np.indices((height, width))
        xy = self.rays(np.stack([x, y], axis=-1))
        low, high = xy.min(axis=0), xy.max(axis=0)
        focal = (np.array(self.size) - 3) / (high - low)
        center = 1 - low * focal
        K = np.array([[focal[0], 0, center[0]], [0, focal[1], center[1]], [0, 0, 1]])
        mapping = (xy * focal + center).reshape(height, width, 2).astype(np.float32)
        return K, mapping

    def raw_image(self, ideal_rgb):
        import cv2

        mapping = self.rendering[1]
        return cv2.remap(ideal_rgb, mapping[..., 0], mapping[..., 1], cv2.INTER_LINEAR)

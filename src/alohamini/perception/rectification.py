"""Reusable OpenCV sampling maps for calibrated pinhole and equidistant fisheye cameras."""

from functools import lru_cache

import cv2
import numpy as np


def rectification_maps(
    camera_matrix,
    distortion,
    size,
    *,
    output_matrix=None,
    distortion_model: str = "plumb_bob",
):
    """Return read-only source coordinates for a rectified (width, height) image."""
    if distortion_model not in ("plumb_bob", "equidistant"):
        raise ValueError(f"Unsupported distortion_model: {distortion_model!r}")
    if output_matrix is None:
        output_matrix = camera_matrix
    dist_values = tuple(np.asarray(distortion, dtype=float).ravel())
    if distortion_model == "equidistant" and len(dist_values) != 4:
        raise ValueError(
            f"equidistant distortion model requires 4 coefficients, got {len(dist_values)}"
        )
    return _maps(
        tuple(np.asarray(camera_matrix, dtype=float).ravel()),
        dist_values,
        tuple(size),
        tuple(np.asarray(output_matrix, dtype=float).ravel()),
        distortion_model,
    )


@lru_cache(maxsize=8)
def _maps(camera_matrix, distortion, size, output_matrix, distortion_model):
    matrix = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
    coeffs = np.asarray(distortion, dtype=float)
    new_matrix = np.asarray(output_matrix, dtype=float).reshape(3, 3)
    if distortion_model == "equidistant":
        maps = cv2.fisheye.initUndistortRectifyMap(
            matrix,
            coeffs.reshape(4, 1),
            np.eye(3, dtype=float),
            new_matrix,
            size,
            cv2.CV_32FC1,
        )
    else:
        maps = cv2.initUndistortRectifyMap(
            matrix,
            coeffs,
            None,
            new_matrix,
            size,
            cv2.CV_32FC1,
        )
    for values in maps:
        values.flags.writeable = False
    return maps

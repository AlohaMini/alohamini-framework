"""Reusable OpenCV sampling maps for calibrated pinhole cameras."""

from functools import lru_cache

import cv2
import numpy as np


def rectification_maps(camera_matrix, distortion, size, *, output_matrix=None):
    """Return read-only source coordinates for a rectified (width, height) image."""
    if output_matrix is None:
        output_matrix = camera_matrix
    return _maps(
        tuple(np.asarray(camera_matrix, dtype=float).ravel()),
        tuple(np.asarray(distortion, dtype=float).ravel()),
        tuple(size),
        tuple(np.asarray(output_matrix, dtype=float).ravel()),
    )


@lru_cache(maxsize=8)
def _maps(camera_matrix, distortion, size, output_matrix):
    maps = cv2.initUndistortRectifyMap(
        np.asarray(camera_matrix).reshape(3, 3),
        np.asarray(distortion),
        None,
        np.asarray(output_matrix).reshape(3, 3),
        size,
        cv2.CV_32FC1,
    )
    for values in maps:
        values.flags.writeable = False
    return maps

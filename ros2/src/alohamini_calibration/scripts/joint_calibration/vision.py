"""Board geometry in the color optical frame."""

import cv2
import numpy as np
from camera_board import detect_board

from alohamini.perception.geometry import _camera_matrix, _distortion


def board_center(board):
    return np.array([board["squares_x"], board["squares_y"], 0]) * board["square_length_m"] / 2


def estimate(points, pixels, lens):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    matrix, distortion = _camera_matrix(lens), _distortion(lens)
    ok, r, t = cv2.solvePnP(points, pixels, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("Board pose unavailable")
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(r)[0]
    pose[:3, 3] = t.ravel()
    projected = cv2.projectPoints(points, r, t, matrix, distortion)[0][:, 0]
    rms = np.sqrt(np.mean(np.sum((projected - pixels) ** 2, axis=1)))
    if not np.isfinite(rms) or rms > 1.0 or np.any(points @ pose[2, :3] + t[2] <= 0):
        raise ValueError("Check board focus and flatness")
    return pose, float(rms)


def measure(image, board, lens):
    if image is None or image.shape[:2] != (lens.height, lens.width):
        raise ValueError("Unexpected color image size")
    detection = detect_board(image, board)
    if detection is None or detection.point_count < 0.8 * (
        (board["squares_x"] - 1) * (board["squares_y"] - 1)
    ):
        raise ValueError("Show the full board")
    return estimate(detection.object_points, detection.image_points, lens)

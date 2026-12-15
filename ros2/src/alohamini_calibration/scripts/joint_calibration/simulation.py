"""Deterministic URDF and pinhole-camera experiment, without hardware transport."""

import cv2
import numpy as np
from camera_board import create_charuco_board

from alohamini.perception.geometry import _camera_matrix
from alohamini.perception.rgbd import Intrinsics
from alohamini.simulation.frames import transform

from .poses import schedule
from .solver import ARM, FREE, TIP, Sample, solve
from .vision import board_center, estimate


def synthetic(model, board, noise_px):
    rng = np.random.default_rng(801)
    offsets = np.radians([2.0, -1.0, 3.0, -1.5])
    anchor = dict(zip(ARM, np.radians([0, -94, 85, 8, 0, 0]), strict=True))
    anchor["vertical_move"] = 0.4
    center = board_center(board)
    wrist_board = transform([0.03, -0.09, 0.08], [0.1, 0.2, 0.3])
    nominal = model.forward(anchor)[TIP] @ wrist_board
    camera = nominal @ transform(center - [0, 0, 0.72], [0.08, -0.08, 0.15])
    lens = Intrinsics(1280, 960, 950.0, 950.0, 640.0, 480.0, "none", (0.0,) * 5)
    points = create_charuco_board(board).getChessboardCorners().astype(float)
    samples = []
    for pose in schedule():
        measured = {**anchor, **dict(zip(ARM, pose.target(anchor), strict=True))}
        actual = measured.copy()
        for name, offset in zip(FREE, offsets, strict=True):
            actual[name] += offset
        view = np.linalg.inv(camera) @ model.forward(actual)[TIP] @ wrist_board
        pixels = cv2.projectPoints(
            points, cv2.Rodrigues(view[:3, :3])[0], view[:3, 3], _camera_matrix(lens), None
        )[0][:, 0]
        if np.any(pixels < 0) or np.any(pixels >= [lens.width, lens.height]):
            raise ValueError("Synthetic board out of view")
        pixels += rng.normal(0, noise_px, pixels.shape)
        estimate_pose, _ = estimate(points, pixels, lens)
        samples.append(Sample(measured, estimate_pose, pose.validation))
    return samples, offsets, camera


def simulate(model, board, noise_px):
    samples, offsets, camera = synthetic(model, board, noise_px)
    result = solve(model, samples, board_center(board))
    if "coupled_candidate" not in result:
        raise ValueError("Synthetic check failed. " + " ".join(result["reasons"]))
    candidate = result.pop("coupled_candidate")
    delta = np.array([candidate["add_to_urdf_rad"][name] for name in FREE]) - offsets
    recovered = np.asarray(candidate["base_link_from_optical"])
    r = recovered[:3, :3] @ camera[:3, :3].T
    result.update(
        status="simulation_only",
        noise_px=noise_px,
        max_bias_error_deg=float(np.max(np.abs(np.degrees(delta)))),
        camera_angle_error_deg=float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))),
        camera_position_error_mm=float(np.linalg.norm(recovered[:3, 3] - camera[:3, 3]) * 1000),
    )
    return result

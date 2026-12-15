import numpy as np
from alohamini_embodichain.tangram import FLOOR, TABLE_Z, Piece, _loose_positions
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def test_scatter_repeats_by_seed_with_clearance_and_independent_pickup_order():
    layouts = [_loose_positions(np.random.default_rng(n)) for n in range(12)]
    np.testing.assert_array_equal(layouts[0], _loose_positions(np.random.default_rng(0)))
    ordered = layouts[0][np.argsort(layouts[0][:, 1])]
    x, y = ordered.T
    assert abs(x[1] - np.interp(y[1], y[::2], x[::2])) >= 0.020
    assert len({tuple(np.argsort(xy[:, 1])) for xy in layouts}) > 3
    assert max(np.ptp(xy[:, 0]) for xy in layouts) > 0.040
    for xy in layouts:
        assert np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1).min() >= 0.086


def test_centered_piece_must_fit_the_slot_in_angle_and_depth():
    xy = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]], dtype=float)
    bottom = np.column_stack([0.028 * xy, np.zeros(4)])
    piece = Piece(
        uid="square",
        initial_xy=(0.0, 0.0),
        handle=np.array([0.0, 0.0, 0.035]),
        width=0.025,
        flange=np.vstack([bottom, bottom + [0, 0, 0.012]]),
        bottom=bottom,
        slot_xy=np.zeros(2),
        half_spaces=ConvexHull(0.030 * xy).equations,
    )
    pose = np.eye(4)
    pose[2, 3] = TABLE_Z + FLOOR
    overlap, height, _ = piece.measure_seat(pose)
    np.testing.assert_allclose([overlap, height], [-0.002, 0.0], atol=1e-9)

    pose[:3, :3] = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    overlap, _, _ = piece.measure_seat(pose)
    assert overlap > 0.009
    pose[:3, :3] = np.eye(3)
    pose[2, 3] = TABLE_Z + 0.016
    _, height, _ = piece.measure_seat(pose)
    assert height > 0.013

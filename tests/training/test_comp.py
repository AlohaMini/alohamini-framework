"""Reference cases for CoMP moment propagation and budgeted selection."""

from itertools import pairwise

import numpy as np
import pytest
import torch

from alohamini.learning.comp import fit_precision, propagate
from alohamini.learning.comp_selection import select_demos, stratified_windows


@pytest.mark.parametrize("method", ["comp_ekf", "comp_ukf"])
def test_joint_affine_gaussian_matches_dense_weight_sensitivity(method):
    rng = torch.Generator().manual_seed(3)

    def normal(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    horizon, width, action_dim, features = 2, 3, 2, 4
    n = horizon * width
    design = normal(horizon, features)
    drift = normal(n, n) * 0.2
    rows = normal(10, features)
    chol = fit_precision([rows[:3], rows[3:]])
    eye = torch.eye(features, dtype=rows.dtype)
    torch.testing.assert_close(chol @ chol.T, eye + rows.T @ rows)
    weight_cov = torch.kron(
        torch.eye(action_dim), torch.linalg.inv(eye + rows.T @ rows).contiguous()
    )
    times = [1, 0.95, 0.6, 0.3, 0]
    noise = normal(horizon, width)

    def field(x, t):
        velocity = (x.flatten(1) @ drift.T).reshape_as(x) + t
        return velocity, (design + t).expand(len(x), -1, -1)

    sensitivity = noise.new_zeros(n, action_dim * features)
    mean = noise.clone()
    for t, end in pairwise(times):
        dt = end - t
        jac = noise.new_zeros(horizon, width, action_dim, features)
        for a in range(action_dim):
            jac[:, a, a] = design + t
        sensitivity += dt * (drift @ sensitivity + jac.reshape(n, -1))
        mean += dt * field(mean.unsqueeze(0), t)[0][0]
    reference = sensitivity @ weight_cov @ sensitivity.T
    result = propagate(
        field, noise, times, chol, action_dim=action_dim, method=method, batch_size=3
    )
    torch.testing.assert_close(result.mean, mean)
    torch.testing.assert_close(result.covariance, reference, atol=1e-8, rtol=1e-7)
    # Padding participates in the dynamics but contributes no direct score.
    endpoint = torch.eye(width, dtype=rows.dtype)[:action_dim].repeat(1, horizon)
    assert result.scores(action_dim)["endpoint"] == pytest.approx(
        (endpoint @ reference @ endpoint.T).trace().item()
    )


def test_unscented_nonlinear_transport_keeps_shared_weight_and_second_moment():
    # Starting at 0 and using x' = x² + w, two half Euler steps give w + w²/8.
    # For w ~ N(0,1) the exact mean is 1/8 and variance is 1 + 2/64.
    def field(x, _time):
        return x.square(), torch.ones_like(x)

    result = propagate(
        field,
        torch.zeros(1, 1),
        [0, 0.5, 1],
        torch.ones(1, 1),
        action_dim=1,
        method="comp_ukf",
        batch_size=1,
    )
    assert result.mean.item() == pytest.approx(0.125)
    assert result.covariance.item() == pytest.approx(1.03125)


def test_selection_balances_fit_windows_and_exhausts_tasks_without_replacement():
    ranges = [(0, 1), (1, 10), (10, 18)]
    indices = stratified_windows(ranges, 7, np.random.default_rng(3))
    assert len(set(indices)) == 7
    assert [sum(lo <= i < hi for i in indices) for lo, hi in ranges] == [1, 3, 3]
    scores = [
        {"episode": i, "task": "A" if i < 2 else "B", "endpoint": v}
        for i, v in enumerate([1.0, 2.0, 0.0, 0.0])
    ]
    assert select_demos(scores, 4, 17) == [1, 0, 2, 3]


def test_augmented_head_increases_off_support_velocity_variance():
    # Eq. 29: a new observation direction can vary even at identical expert features.
    plain = torch.tensor([[1.0], [2.0], [3.0]])
    augmented = torch.cat([plain, plain], dim=1)
    query = torch.tensor([[2.0, -2.0]], dtype=torch.float64)

    def variance(rows, points):
        return (
            torch.linalg.solve_triangular(fit_precision([rows]), points.T, upper=False)
            .square()
            .sum()
        )

    assert variance(augmented, query) > variance(plain, query[:, :1])

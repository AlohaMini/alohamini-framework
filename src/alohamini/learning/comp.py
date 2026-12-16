"""Coherent Moment Propagation, arXiv:2611.26855v1, §3 and Appendices A.3–A.5.

The field evaluates a frozen policy at [batch, horizon, latent width] and returns
its velocity and the design rows for the uncertain output-head weights.
Only supervised output rows carry weight uncertainty. Padded latent coordinates
still follow the policy ODE and can influence its physical action coordinates.
"""

import math
from dataclasses import dataclass
from itertools import pairwise

import torch

UKF_BETA = 2.0
UKF_RELATIVE_RIDGE = 1e-12


def fit_precision(designs, prior=1.0):
    """Cholesky of λI + Σ ψψᵀ. For squared error each output has this same block."""
    if not math.isfinite(prior) or prior <= 0:
        raise ValueError("CoMP prior precision must be finite and positive")
    gram = None
    for rows in designs:
        if rows.ndim != 2 or not torch.isfinite(rows).all():
            raise ValueError("Expected finite last-layer design rows")
        rows = rows.detach().double()
        if not len(rows):
            continue
        if gram is None:
            gram = prior * torch.eye(rows.shape[1], dtype=rows.dtype, device=rows.device)
        gram.addmm_(rows.T, rows)
    if gram is None:
        raise ValueError("No valid actions to fit the CoMP posterior")
    return torch.linalg.cholesky(gram)


@dataclass
class Moments:
    mean: torch.Tensor
    covariance: torch.Tensor

    def scores(self, action_dim):
        """Eq. 31 in model action coordinates, dropping only output padding."""
        horizon, width = self.mean.shape
        blocks = self.covariance.reshape(horizon, width, horizon, width)
        terms = blocks[:, :action_dim, :, :action_dim].diagonal(dim1=1, dim2=3)
        chunk = terms.diagonal(dim1=0, dim2=1).sum()
        endpoint = terms.sum()
        tolerance = 32 * torch.finfo(terms.dtype).eps * terms.abs().sum()
        if chunk < -tolerance or endpoint < -tolerance:
            raise ValueError("Negative CoMP score exceeds numerical cancellation tolerance")
        return {"chunk": chunk.clamp_min(0).item(), "endpoint": endpoint.clamp_min(0).item()}


def _ekf_step(field, mean, time, dt, batch_size):
    # Differentiate only w.r.t. the noisy action; no parameter gradients accumulate.
    with torch.enable_grad():
        x = mean.detach().requires_grad_()
        velocity, features = field(x.unsqueeze(0), time)
        y = x + dt * velocity[0].double()
        flat = y.flatten()
        n = flat.numel()
        jacobian = x.new_empty(n, n)
        for start in range(0, n, batch_size):
            size = min(batch_size, n - start)
            basis = x.new_zeros(size, n)
            basis[:, start : start + size].fill_diagonal_(1)
            (rows,) = torch.autograd.grad(
                flat, x, basis, is_grads_batched=True, retain_graph=start + size < n
            )
            jacobian[start : start + size] = rows.reshape(size, n)
    return y.detach(), features[0].detach(), jacobian


def _ukf_step(field, mean, time, dt, covariance, batch_size):
    # Scaled unscented transform with α=1, κ=0, β=2. The paper specifies the
    # moment constraints but not these constants. A PSD root also admits rank
    # deficient beliefs without injecting artificial uncertainty into the points.
    n = mean.numel()
    eigenvalues, axes = torch.linalg.eigh(covariance)
    scale = eigenvalues.abs().max().clamp_min(torch.finfo(mean.dtype).tiny)
    if eigenvalues[0] < -1e-10 * scale:
        raise ValueError("CoMP state covariance lost positive semidefiniteness")
    offsets = (axes * (n * eigenvalues.clamp_min(0)).sqrt()).T
    deviations = torch.cat((offsets, -offsets))
    y = torch.empty_like(deviations)
    velocity = getattr(field, "velocity", None)
    for start in range(0, 2 * n, batch_size):
        delta = deviations[start : start + batch_size]
        points = mean + delta.reshape(-1, *mean.shape)
        velocities = velocity(points, time) if velocity is not None else field(points, time)[0]
        y[start : start + batch_size] = (points + dt * velocities.double()).flatten(1)
    center_velocity, features = field(mean.unsqueeze(0), time)
    next_mean = y.mean(0)
    center = (mean + dt * center_velocity[0].double()).flatten() - next_mean
    y -= next_mean
    transported = y.T @ y / (2 * n) + UKF_BETA * torch.outer(center, center)
    # Algorithm 2, line 5 in the same eigenbasis. Opposite points give Σyx Q
    # directly, so null directions stay zero even for a singular belief.
    values = eigenvalues.clamp_min(0)
    ridge = (UKF_RELATIVE_RIDGE * scale).clamp_min(torch.finfo(mean.dtype).tiny)
    slope = (n * values).sqrt() / (2 * n * (values + ridge))
    transition = ((y[:n] - y[n:]).T * slope) @ axes.T
    return next_mean.reshape_as(mean), features[0], transition, transported


@torch.no_grad()
def propagate(field, initial, times, precision_chol, *, action_dim, method, batch_size=16):
    """Algorithms 1/2, conditional on one initial noise and one shared head draw.

    Carry C implicitly: for query Bᵢ, Eq. 13 unrolls CᵢBᵢᵀ as a sum of transported
    BⱼΣθBᵢᵀ. Each such kernel is a token Gram times an identity on output rows.
    This avoids constructing a full weight covariance or D × (features × outputs)
    cross-covariance. The matrix history grows with solver steps.
    """
    if method not in ("comp_ekf", "comp_ukf"):
        raise ValueError(f"Unknown CoMP estimator: {method}")
    if initial.ndim != 2 or not 0 < action_dim <= initial.shape[1] or batch_size < 1:
        raise ValueError("Invalid CoMP state shape, action width or point batch size")
    times = tuple(float(t) for t in times)
    if (
        len(times) < 2
        or not all(map(math.isfinite, times))
        or not (all(a < b for a, b in pairwise(times)) or all(a > b for a, b in pairwise(times)))
    ):
        raise ValueError("CoMP needs a strictly monotone finite ODE time grid")
    mean = initial.detach().double()
    horizon, width = mean.shape
    n = mean.numel()
    posterior = precision_chol.to(mean)
    output_rows = torch.eye(width, action_dim, device=mean.device, dtype=mean.dtype)
    history = []
    covariance = mean.new_zeros(n, n)
    for time, end in pairwise(times):
        dt = end - time
        if not history:
            # P₀=C₀=0: every sigma point is identical and A₀ multiplies only zeros.
            velocity, features = field(mean.unsqueeze(0), time)
            next_mean, design = mean + dt * velocity[0].double(), features[0]
            transition, transported = None, covariance.clone()
        elif method == "comp_ekf":
            next_mean, design, transition = _ekf_step(field, mean, time, dt, batch_size)
            transported = transition @ covariance @ transition.T
        else:
            next_mean, design, transition, transported = _ukf_step(
                field, mean, time, dt, covariance, batch_size
            )
        # z zᵀ = Δt² ψ Λ⁻¹ ψᵀ; the signed Δt matters for cross-step terms.
        z = dt * torch.linalg.solve_triangular(posterior, design.double().T, upper=False).T
        cross = None
        for previous_transition, previous_z in history:
            kernel = torch.kron((previous_z @ z.T).contiguous(), output_rows)
            cross = kernel if cross is None else previous_transition @ cross + kernel
        # Insert columns only for the stochastic head rows; the complete latent
        # covariance, including coupling through padding dynamics, is transported.
        added = mean.new_zeros(n, horizon, width)
        if cross is not None:
            added[:, :, :action_dim] = (transition @ cross).reshape(n, horizon, action_dim)
        added = added.view(n, n)
        covariance = transported + added + added.T
        innovation = torch.kron((z @ z.T).contiguous(), output_rows)
        covariance.view(n, horizon, width)[:, :, :action_dim] += innovation.view(
            n, horizon, action_dim
        )
        covariance = (covariance + covariance.T) * 0.5
        if not torch.isfinite(covariance).all() or not torch.isfinite(next_mean).all():
            raise ValueError("Nonfinite CoMP moments")
        history.append((transition, z))
        mean = next_mean
    return Moments(mean, covariance)

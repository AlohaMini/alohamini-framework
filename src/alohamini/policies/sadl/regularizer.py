"""Reference-excitation SADL, zju3dv/SADL (MIT). The endpoint loss is supplied by the caller."""

import math

import torch
import torch.distributed as dist
from torch import nn


def distributed_rows(value):
    from torch.distributed.nn.functional import all_gather

    sizes = [
        torch.zeros(1, device=value.device, dtype=torch.long) for _ in range(dist.get_world_size())
    ]
    dist.all_gather(sizes, value.new_tensor([len(value)], dtype=torch.long))
    sizes = [int(n.item()) for n in sizes]
    pad = value.new_zeros((max(sizes) - len(value), *value.shape[1:]))
    gathered = all_gather(torch.cat([value, pad]).contiguous())
    return torch.cat([v[:n] for v, n in zip(gathered, sizes, strict=True)]), sum(
        sizes[: dist.get_rank()]
    )


class SharedBatchNorm1d(nn.BatchNorm1d):
    """Use the same projector statistics on all ranks, including on CPU."""

    def forward(self, x):
        if self.training and dist.is_initialized() and dist.get_world_size() > 1:
            full, start = distributed_rows(x)
            return super().forward(full)[start : start + len(x)]
        return super().forward(x)


def supply_loss(h, z, endpoint_loss, sigreg, *, global_batch):
    """Unweighted one-sided bridge. Inputs are aligned [batch, time, dim]."""
    with torch.autocast(device_type=h.device.type, enabled=False):
        h, z = h.float(), z.detach().float()
        if global_batch and dist.is_initialized() and dist.get_world_size() > 1:
            h, _ = distributed_rows(h)
            z, _ = distributed_rows(z)
        batch = len(h)
        if h.shape[:2] != z.shape[:2] or h.ndim != 3 or z.ndim != 3:
            raise ValueError("SADL needs aligned encoder and projected features [B,T,D]")
        h, z = h.flatten(0, 1), z.flatten(0, 1)
        if len(h) < 2:
            raise ValueError("SADL requires at least two representations")
        eps, ridge, snr = 1e-6, 1e-3, 9.0
        hc, zc = h - h.mean(0), z - z.mean(0)
        hh, zz, hz = hc.T @ hc / len(h), zc.T @ zc / len(h), hc.T @ zc / len(h)

        def eye(c):
            return torch.eye(len(c), device=c.device, dtype=c.dtype)

        def capacity(gram):
            return (
                torch.linalg.slogdet(eye(gram) + snr * gram).logabsdet
                / (len(gram) * math.log1p(snr))
            ).clamp(0, 1)

        def factor(c):
            return torch.linalg.cholesky(c + ridge * c.diagonal().mean().clamp_min(eps) * eye(c))

        cc = torch.linalg.solve_triangular(factor(hh), hz, upper=False)
        cc = torch.linalg.solve_triangular(factor(zz), cc.T, upper=False).T
        transmission = capacity(cc @ cc.T if len(cc) <= cc.shape[1] else cc.T @ cc)
        excitation = capacity(hh / h.square().mean().clamp_min(eps))
        with torch.no_grad():
            # SIGReg on zero features: cos(0)=1 and sin(0)=0 for every projection.
            collapsed = (1 - sigreg.phi.float()).square() @ sigreg.weights.float() * batch
            demand = (
                (1 - endpoint_loss.detach().float() / collapsed).clamp(0, 1)
                * capacity(zz / z.square().mean().clamp_min(eps))
            ).sqrt()
        supply = torch.minimum(excitation, transmission)
        return ((demand + eps).log() - (supply + eps).log()).relu().square()

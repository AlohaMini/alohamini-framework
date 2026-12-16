"""Discrete RSSM and actor/value heads for continuous state-vector environments."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Independent, Normal, TanhTransform, TransformedDistribution
from torch.nn import functional as F


@dataclass
class DreamerConfig:
    hidden: int = 256
    deter: int = 2048
    stoch: int = 32
    classes: int = 16
    groups: int = 8
    bins: int = 255
    imagination: int = 15
    horizon: int = 333
    lam: float = 0.95
    entropy: float = 0.0003
    lr: float = 4e-5

    def __post_init__(self):
        if (
            min(self.hidden, self.deter, self.stoch, self.imagination, self.groups) < 1
            or self.deter % self.groups
            or self.classes < 2
            or self.bins < 3
            or self.bins % 2 != 1
            or self.horizon < 2
            or not 0 <= self.lam <= 1
            or self.lr <= 0
        ):
            raise ValueError("Invalid Dreamer network or imagination settings")


def symlog(x):
    return x.sign() * x.abs().log1p()


def dense(dim, width):
    return nn.Sequential(nn.Linear(dim, width), nn.RMSNorm(width), nn.SiLU())


def mlp(dim, width, out, layers=1):
    blocks = []
    for _ in range(layers):
        blocks.append(dense(dim, width))
        dim = width
    return nn.Sequential(*blocks, nn.Linear(dim, out))


class WorldAgent(nn.Module):
    def __init__(self, obs, actions, c):
        super().__init__()
        self.c, self.actions = c, actions
        z = c.stoch * c.classes
        self.embed = mlp(obs, c.hidden, c.hidden, 2)
        self.inputs = nn.ModuleList(dense(width, c.hidden) for width in (c.deter, z, actions))
        g = c.groups
        self.group_hidden = nn.Conv1d(c.deter + 3 * c.hidden * g, c.deter, 1, groups=g)
        self.group_norm = nn.RMSNorm(c.deter)
        self.gates = nn.Conv1d(c.deter, 3 * c.deter, 1, groups=g)
        self.prior = mlp(c.deter, c.hidden, z, 2)
        self.posterior = mlp(c.deter + c.hidden, c.hidden, z)
        width = c.deter + z
        self.decoder = mlp(width, c.hidden, obs, 3)
        self.reward = mlp(width, c.hidden, c.bins)
        self.cont = mlp(width, c.hidden, 1)
        self.actor = mlp(width, c.hidden, 2 * actions, 3)
        self.value = mlp(width, c.hidden, c.bins, 3)
        bins = torch.linspace(-20, 20, c.bins)
        buckets = bins.sign() * bins.abs().expm1()
        buckets[c.bins // 2] = 0
        self.register_buffer("buckets", buckets)
        self.register_buffer("percentiles", torch.zeros(2))
        for head in (self.reward, self.value):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def initial(self, x):
        return (
            x.new_zeros(len(x), self.c.deter),
            x.new_zeros(len(x), self.c.stoch * self.c.classes),
        )

    def distribution(self, logits):
        probs = logits.unflatten(-1, (self.c.stoch, self.c.classes)).softmax(-1)
        return probs * 0.99 + 0.01 / self.c.classes

    def latent(self, probs, greedy=False):
        index = (
            probs.argmax(-1)
            if greedy
            else torch.multinomial(probs.flatten(0, -2), 1).view(probs.shape[:-1])
        )
        z = F.one_hot(index, self.c.classes).to(probs.dtype)
        return (z + (probs - probs.detach())).flatten(-2)

    def transition(self, state, action):
        h, z = state
        blocks = self.c.groups
        embeds = torch.cat([mod(x) for mod, x in zip(self.inputs, (h, z, action), strict=True)], -1)
        parts = torch.cat(
            (h.reshape(len(h), blocks, -1), embeds[:, None].expand(-1, blocks, -1)), -1
        )
        x = self.group_hidden(parts.flatten(1)[:, :, None]).squeeze(-1)
        gates = self.gates(F.silu(self.group_norm(x))[:, :, None]).reshape(len(h), blocks, 3, -1)
        reset, cand, update = (t.reshape_as(h) for t in gates.unbind(2))
        return h.lerp((reset.sigmoid() * cand).tanh(), (update - 1).sigmoid())

    def observe(self, state, action, obs, greedy=False):
        h = self.transition(state, action)
        q = self.distribution(self.posterior(torch.cat((h, self.embed(symlog(obs))), -1)))
        return (h, self.latent(q, greedy)), q

    def policy(self, feat):
        loc, scale = self.actor(feat).chunk(2, -1)
        base = Independent(Normal(loc.tanh(), 0.1 + 0.9 * scale.sigmoid()), 1)
        return TransformedDistribution(base, [TanhTransform(cache_size=1)]), loc.tanh().tanh()

    def expected(self, logits):
        p = logits.softmax(-1)
        # Pair symmetric bins to avoid cancellation at zero initialization.
        n = len(self.buckets) // 2
        return ((p[..., n + 1 :] - p[..., :n].flip(-1)) * self.buckets[n + 1 :]).sum(-1)

    def categorical_loss(self, logits, target):
        value = target.detach().clamp(self.buckets[0], self.buckets[-1])
        right = torch.searchsorted(self.buckets, value.contiguous()).clamp(1, len(self.buckets) - 1)
        left = right - 1
        alpha = (value - self.buckets[left]) / (self.buckets[right] - self.buckets[left])
        logp = logits.log_softmax(-1)
        return -(
            logp.gather(-1, left[..., None]).squeeze(-1) * (1 - alpha)
            + logp.gather(-1, right[..., None]).squeeze(-1) * alpha
        )

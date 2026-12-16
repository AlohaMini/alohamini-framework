import math

import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, hidden, outputs):
    return nn.Sequential(
        nn.Linear(inputs, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, outputs),
    )


class GaussianActor(nn.Module):
    """A reparameterized diagonal Gaussian in normalized action coordinates."""

    def __init__(self, observations, actions, hidden):
        super().__init__()
        self.net = mlp(observations, hidden, 2 * actions)

    def sample(self, state):
        mean, log_std = self.net(state).chunk(2, dim=-1)
        distribution = torch.distributions.Normal(mean, log_std.clamp(-20, 2).exp())
        raw = distribution.rsample()
        # Stable log(1 - tanh(u)^2), including when tanh rounds to +/-1.
        correction = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        return raw.tanh(), (distribution.log_prob(raw) - correction).sum(-1)

    def forward(self, state):
        mean, _ = self.net(state).chunk(2, dim=-1)
        return mean.tanh()

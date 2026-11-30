"""SAC with automatic temperature adjustment (Haarnoja et al., 1812.05905)."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from alohamini.policies.gaussian_actor.model import mlp


class SoftActorCritic:
    def __init__(self, actor, observations, actions, *, hidden, lr, gamma, tau, target_entropy):
        self.actor = actor
        self.device = next(actor.parameters()).device
        self.critics = nn.ModuleList(mlp(observations + actions, hidden, 1) for _ in range(2)).to(
            self.device
        )
        self.targets = deepcopy(self.critics).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.zeros((), device=self.device))
        self.gamma, self.tau = gamma, tau
        self.target_entropy = -actions if target_entropy is None else target_entropy
        self.optimizers = {
            "actor": torch.optim.Adam(actor.parameters(), lr=lr),
            "critic": torch.optim.Adam(self.critics.parameters(), lr=lr),
            "temperature": torch.optim.Adam([self.log_alpha], lr=lr),
        }

    @staticmethod
    def q_values(critics, state, action):
        inputs = torch.cat((state, action), dim=-1)
        return torch.cat([q(inputs) for q in critics], dim=-1)

    @torch.no_grad()
    def backup(self, batch):
        action, logp = self.actor.sample(batch["next_state"])
        q = self.q_values(self.targets, batch["next_state"], action).min(-1).values
        value = q - self.log_alpha.exp() * logp
        return torch.where(
            batch["terminated"], batch["reward"], batch["reward"] + self.gamma * value
        )

    def optimize(self, name, loss):
        optimizer = self.optimizers[name]
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite SAC {name} loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    def update(self, batch):
        batch = {key: value.to(self.device) for key, value in batch.items()}
        target = self.backup(batch)
        q = self.q_values(self.critics, batch["state"], batch["action"])
        critic_loss = F.mse_loss(q, target[:, None].expand_as(q))
        self.optimize("critic", critic_loss)

        self.critics.requires_grad_(False)
        try:
            action, logp = self.actor.sample(batch["state"])
            q_policy = self.q_values(self.critics, batch["state"], action).min(-1).values
            actor_loss = (self.log_alpha.detach().exp() * logp - q_policy).mean()
            self.optimize("actor", actor_loss)
        finally:
            self.critics.requires_grad_(True)
        alpha_loss = -(self.log_alpha.exp() * (logp.detach() + self.target_entropy)).mean()
        self.optimize("temperature", alpha_loss)
        with torch.no_grad():
            for current, delayed in zip(
                self.critics.parameters(), self.targets.parameters(), strict=True
            ):
                delayed.lerp_(current, self.tau)
        return dict(
            critic_loss=critic_loss.item(),
            actor_loss=actor_loss.item(),
            entropy=-logp.detach().mean().item(),
            alpha=self.log_alpha.detach().exp().item(),
        )

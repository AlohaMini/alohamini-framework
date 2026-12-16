"""Fit the world model on replay and train a policy on imagined returns."""

from copy import deepcopy

import torch
from torch.nn import functional as F


def returns(rewards, discounts, next_values, lam):
    last = next_values[:, -1]
    result = []
    for t in reversed(range(rewards.shape[1])):
        last = rewards[:, t] + discounts[:, t] * torch.lerp(next_values[:, t], last, lam)
        result.append(last)
    return torch.stack(result[::-1], 1)


def kl(p, q):
    return (p * (p.log() - q.log())).sum((-1, -2)).clamp_min(1).mean()


class DreamerLearner:
    def __init__(self, agent):
        self.net = agent
        self.slow = deepcopy(agent.value).requires_grad_(False)
        self.optimizer = torch.optim.Adam(agent.parameters(), lr=agent.c.lr)

    def update(self, batch):
        n = self.net
        c = n.c
        b = {k: v.to(n.buckets.device) for k, v in batch.items()}
        obs = b["state"][:, 0]
        state, _ = n.observe(n.initial(obs), obs.new_zeros(len(obs), n.actions), obs)
        feats = [torch.cat(state, -1)]
        priors, posts = [], []
        for action, target in zip(b["action"].unbind(1), b["next_state"].unbind(1), strict=True):
            state, post = n.observe(state, action, target)
            priors.append(n.distribution(n.prior(state[0])))
            posts.append(post)
            feats.append(torch.cat(state, -1))
        prior, post = torch.stack(priors, 1), torch.stack(posts, 1)
        feats = torch.stack(feats, 1)
        nxt = feats[:, 1:]
        gamma = 1 - 1 / c.horizon
        cont = (~b["terminated"]).float() * gamma
        worlds = dict(
            rec=(n.decoder(nxt) - b["next_state"].sign() * b["next_state"].abs().log1p())
            .square()
            .sum(-1)
            .mean(),
            reward=n.categorical_loss(n.reward(nxt), b["reward"]).mean(),
            continuation=F.binary_cross_entropy_with_logits(n.cont(nxt).squeeze(-1), cont),
            dynamics=kl(post.detach(), prior),
            representation=0.1 * kl(post, prior.detach()),
        )
        # Anchor imagination before each executed action, including the first.
        start = feats[:, :-1].detach().flatten(0, 1)
        with torch.no_grad():
            imagined = [start]
            actions = []
            for _ in range(c.imagination):
                feat = imagined[-1]
                action = n.policy(feat)[0].sample().clamp(-1 + 1e-6, 1 - 1e-6)
                h = n.transition(feat.split([c.deter, c.stoch * c.classes], -1), action)
                imagined.append(torch.cat((h, n.latent(n.distribution(n.prior(h)))), -1))
                actions.append(action)
            path = torch.stack(imagined, 1)
            action = torch.stack(actions, 1)
            discounts = n.cont(path[:, 1:]).squeeze(-1).sigmoid()
            target = returns(
                n.expected(n.reward(path[:, 1:])),
                discounts,
                n.expected(n.value(path[:, 1:])),
                c.lam,
            )
            weight = F.pad(discounts[:, :-1], (1, 0), value=1).cumprod(1)
            n.percentiles.lerp_(target.quantile(target.new_tensor([0.05, 0.95])), 0.01)
            advantage = (target - n.expected(n.value(path[:, :-1]))) / (
                n.percentiles[1] - n.percentiles[0]
            ).clamp_min(1)
            replay_target = returns(b["reward"], cont, n.expected(n.value(nxt)), c.lam)
        features = path[:, :-1]
        actor = n.policy(features)[0]
        logp = actor.log_prob(action)
        entropy_estimate = -actor.log_prob(actor.rsample())
        policy = -(weight * (logp * advantage + c.entropy * entropy_estimate)).mean()
        logits = n.value(features)
        value = (
            weight
            * (
                n.categorical_loss(logits, target)
                + n.categorical_loss(logits, n.expected(self.slow(features)))
            )
        ).mean()
        replay = feats[:, :-1].detach()
        rv = n.value(replay)
        repval = (
            0.3
            * (
                n.categorical_loss(rv, replay_target)
                + n.categorical_loss(rv, n.expected(self.slow(replay)))
            ).mean()
        )
        losses = {**worlds, "policy": policy, "value": value, "replay_value": repval}
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite Dreamer objective")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(n.parameters(), 100.0, error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():
            for slow, live in zip(self.slow.parameters(), n.value.parameters(), strict=True):
                slow.lerp_(live, 0.02)
        return {k: float(v.detach()) for k, v in losses.items()}

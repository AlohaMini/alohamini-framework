"""Single-environment online collection and replay for off-policy learners."""

import numpy as np
import torch

from alohamini.rl.replay import UniformReplaySampler
from alohamini.rl.trainer import RLTrainer


class TransitionReplay:
    """Bounded CPU ring of transitions, sampled uniformly with replacement."""

    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.count = 0
        self.columns = {}
        self.sampler = UniformReplaySampler(capacity, self._batch, seed=seed)

    def __len__(self):
        return min(self.count, self.capacity)

    def _batch(self, indices):
        return {k: v[indices] for k, v in self.columns.items()}

    def add(self, transition):
        values = {key: torch.as_tensor(value, device="cpu") for key, value in transition.items()}
        if not self.columns:
            self.columns = {
                key: torch.empty((self.capacity, *value.shape), dtype=value.dtype)
                for key, value in values.items()
            }
        if values.keys() != self.columns.keys() or any(
            v.shape != self.columns[k].shape[1:] or v.dtype != self.columns[k].dtype
            for k, v in values.items()
        ):
            raise ValueError("Transition fields, shapes or dtypes changed")
        for key, value in values.items():
            self.columns[key][self.count % self.capacity].copy_(value)
        self.count += 1

    def sample(self, batch_size):
        if not self.count:
            raise ValueError("Cannot sample empty replay")
        self.sampler.size = len(self)
        return self.sampler.sample(batch_size)

    def state_dict(self):
        return dict(
            count=self.count,
            rng=self.sampler.get_rng_state(),
            columns={k: v[: len(self)].clone() for k, v in self.columns.items()},
        )

    def load_state_dict(self, state):
        count = state["count"]
        size = min(self.capacity, count)
        if count < 0 or any(len(v) != size for v in state["columns"].values()):
            raise ValueError("Invalid saved replay size")
        columns = {}
        for key, value in state["columns"].items():
            columns[key] = value.new_empty((self.capacity, *value.shape[1:]))
            columns[key][:size].copy_(value)
        self.sampler.set_rng_state(state["rng"])
        self.columns, self.count = columns, count


class ContinuousEnvironment:
    """One Gymnasium state-vector environment, with actions mapped to [-1, 1]."""

    def __init__(self, env):
        from gymnasium.spaces import Box

        self.env = env
        obs, act = env.observation_space, env.action_space
        for space in (obs, act):
            if not isinstance(space, Box) or len(space.shape) != 1 or not space.shape[0]:
                raise ValueError("Expected one-dimensional observation and action Box spaces")
            if not np.issubdtype(space.dtype, np.floating):
                raise ValueError("Expected floating-point observation and action spaces")
        self.low, self.high = (
            np.array(act.low, dtype=np.float64),
            np.array(act.high, dtype=np.float64),
        )
        if not np.all(np.isfinite(self.low) & np.isfinite(self.high) & (self.low < self.high)):
            raise ValueError("Actions need finite, strictly increasing bounds")
        self.contract = dict(
            observations=obs.shape[0], low=self.low.tolist(), high=self.high.tolist()
        )

    def observation(self, value):
        value = np.array(value, dtype=np.float32, copy=True)
        if value.shape != self.env.observation_space.shape or not np.isfinite(value).all():
            raise ValueError("Invalid state-vector observation")
        return value

    def random_action(self):
        return torch.rand(self.low.shape).mul_(2).sub_(1).numpy()

    def reset(self, seed):
        value, _ = self.env.reset(seed=seed)
        return self.observation(value)

    def step(self, action):
        if action.shape != self.low.shape or not np.all(np.abs(action) <= 1):
            raise ValueError("Invalid normalized policy action")
        physical = (
            self.low + (action.astype(np.float64) + 1.0) * 0.5 * (self.high - self.low)
        ).astype(self.env.action_space.dtype)
        obs, reward, terminated, truncated, info = self.env.step(physical)
        reward = np.float32(reward)
        if not np.isfinite(reward):
            raise ValueError("Non-finite environment reward")
        # An environment wrapper that overrides the action reports the executed target.
        actual = np.asarray(info.get("executed_action", physical), dtype=np.float64)
        if info.get("is_intervention") and "executed_action" not in info:
            raise ValueError("An intervention must report its executed_action in environment units")
        if actual.shape != self.low.shape or not np.all(
            (actual >= self.low) & (actual <= self.high)
        ):
            raise ValueError("Invalid executed action")
        normalized = (2 * (actual - self.low) / (self.high - self.low) - 1).astype(np.float32)
        return dict(
            action=normalized,
            reward=reward,
            intervention=bool(info.get("is_intervention", False)),
            next_state=self.observation(obs),
            terminated=bool(terminated),
            truncated=bool(truncated),
        )


def train_online(
    environment,
    select_action,
    algorithm,
    replay,
    *,
    start,
    steps,
    seed,
    batch_size,
    warmup,
    updates_per_step,
    on_step,
):
    """Collect one transition and update the policy before choosing the next action."""
    trainer = RLTrainer(algorithm, replay, batch_size=batch_size)
    state = environment.reset(seed + start)
    episode_return, episode_steps = 0.0, 0
    for step in range(start + 1, steps + 1):
        if step <= warmup:
            action = environment.random_action()
        else:
            action = select_action(state)
        transition = environment.step(action)
        replay.add(dict(state=state, **transition))
        metrics = {}
        if step >= max(warmup, batch_size):
            for _ in range(updates_per_step):
                metrics = trainer.update_once()
        episode_return += float(transition["reward"])
        episode_steps += 1
        if transition["terminated"] or transition["truncated"]:
            metrics.update(episode_return=episode_return, episode_steps=episode_steps)
            episode_return, episode_steps = 0.0, 0
        on_step(step, metrics)
        if step < steps and (transition["terminated"] or transition["truncated"]):
            state = environment.reset(seed + step)
        else:
            state = transition["next_state"]

"""Uniform contiguous sequences inside episodes, with a bounded transition ring."""

from collections import deque

import torch

from alohamini.rl.online import TransitionReplay


class SequenceReplay(TransitionReplay):
    def __init__(self, capacity, length, seed):
        super().__init__(capacity, seed)
        if not 1 <= length <= capacity:
            raise ValueError("Sequence length must be within replay capacity")
        self.length = length
        self.starts = deque()
        self.episode_start = 0

    def new_episode(self):
        self.episode_start = self.count

    def add(self, transition):
        super().add(transition)
        first = self.count - self.length
        if first >= self.episode_start:
            self.starts.append(first)
        if self.starts and self.starts[0] < self.count - self.capacity:
            self.starts.popleft()
        if transition["terminated"] or transition["truncated"]:
            self.new_episode()

    def _batch(self, indices):
        starts = torch.tensor([self.starts[i] for i in indices.tolist()])
        ids = (starts[:, None] + torch.arange(self.length)) % self.capacity
        return {key: value[ids] for key, value in self.columns.items()}

    def sample(self, batch_size):
        self.sampler.size = len(self.starts)
        if not self.starts:
            raise ValueError("Replay has no complete within-episode sequence")
        return self.sampler.sample(batch_size)

    def state_dict(self):
        return dict(
            super().state_dict(),
            starts=list(self.starts),
            episode_start=self.episode_start,
            length=self.length,
        )

    def load_state_dict(self, state):
        if self.length != state["length"]:
            raise ValueError("Replay sequence length changed")
        super().load_state_dict(state)
        self.starts = deque(state["starts"])
        self.episode_start = state["episode_start"]

"""Compose a frozen chunk policy with a trained Q-function for collection or evaluation."""

from collections import deque

import torch
from torch import nn

from alohamini.learning.stages import read_stage_weights

from .algorithm import ChunkCritic
from .configuration import QFunctionConfig, coordinate_system


class PlannerProcessor:
    def __init__(self, base, keys):
        self.base, self.keys = base, keys

    def __call__(self, batch):
        prepared = self.base(batch)
        prepared["_q_observation"] = {k: batch[k] for k in (*self.keys, "task")}
        return prepared

    def action(self, tensor, *, context=None):
        return self.base.action(tensor, context=context)


class PlannedChunks(nn.Module):
    def __init__(self, base, critic, processor, *, count, elites, temperature, denoise_steps):
        super().__init__()
        self.base, self.critic, self.processor = base, critic, processor
        self.config = base.config
        self.count, self.elites, self.temperature, self.steps = (
            count,
            elites,
            temperature,
            denoise_steps,
        )
        self.reset()

    def reset(self):
        self.base.reset()
        self.queue = deque()

    @torch.no_grad()
    def predict_action_chunk(self, batch, **kwargs):
        if kwargs:
            raise ValueError("Q-Planning does not accept an RTC prefix")
        normalized = self.base.sample_action_candidates(batch, self.count, steps=self.steps)
        physical = self.processor.action(normalized)
        return self.critic.plan(
            batch["_q_observation"],
            physical,
            elites=self.elites,
            temperature=self.temperature,
            output_candidates=normalized,
        )

    def select_action(self, batch):
        if not self.queue:
            self.queue.extend(
                self.predict_action_chunk(batch)[:, : self.config.n_action_steps].transpose(0, 1)
            )
        return self.queue.popleft()


def attach(native, path, *, count=64, elites=16, temperature=1.0, denoise_steps=3):
    import math

    if (
        type(count) is not int
        or count < 1
        or type(elites) is not int
        or not 0 <= elites <= count
        or not math.isfinite(temperature)
        or temperature <= 0
        or type(denoise_steps) is not int
        or denoise_steps < 1
    ):
        raise ValueError("Invalid Q-Planning sampling configuration")
    if not hasattr(native.model, "sample_action_candidates"):
        raise ValueError("The base policy must support independent candidate action chunks")
    if native.field_transform or native.fixed_dimensions:
        raise ValueError("Q-Planning currently scores recorded action coordinates")
    data, digest = read_stage_weights(path)
    if (
        data.get("format") != "qplanning-v1"
        or data["actions"] != native.source["features"]["action"]
        or data["fps"] != native.fps
        or data["coordinates"] != coordinate_system(native.source)
    ):
        raise ValueError("Q-function action fields, units or control FPS differ from the base")
    cfg = QFunctionConfig(**data["critic"])
    if cfg.h != native.config.action_horizon or not set(cfg.camera_keys) <= set(
        native.config.image_features
    ):
        raise ValueError("Q-function horizon or cameras differ from the base")
    state = data["model"]
    critic = ChunkCritic(cfg, state["action_mean"], state["action_scale"])
    critic.load_state_dict(state)
    critic.eval().to(next(native.model.parameters()).device)
    base_processor = native.processor
    native.processor = PlannerProcessor(base_processor, cfg.camera_keys)
    native.model = PlannedChunks(
        native.model,
        critic,
        base_processor,
        count=count,
        elites=elites,
        temperature=temperature,
        denoise_steps=denoise_steps,
    ).eval()
    return digest

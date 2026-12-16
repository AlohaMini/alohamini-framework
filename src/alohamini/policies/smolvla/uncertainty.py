"""SmolVLA velocity and observation readouts for a frozen last-layer posterior."""

import torch
from transformers.cache_utils import DynamicCache

from .modeling_smolvla import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


class SmolVLAFlowObservation:
    """One prefix per observation. Sigma points reuse its keys, values and token masks."""

    @torch.no_grad()
    def __init__(self, policy, batch, *, augmented):
        self.core = policy.model
        self.horizon = policy.config.chunk_size
        self.width = policy.config.max_action_dim
        self.action_dim = policy.config.action_feature.shape[0]
        self.num_steps = policy.config.num_steps
        images, image_masks = policy.prepare_images(batch)
        self.valid, self.cache, self.pooled = self.core.encode_observation(
            images,
            image_masks,
            batch[OBS_LANGUAGE_TOKENS],
            batch[OBS_LANGUAGE_ATTENTION_MASK],
            policy.prepare_state(batch),
            pool_modalities=augmented,
        )
        self.device = self.valid.device

    def time_grid(self):
        # SmolVLA predicts noise minus data and integrates from noise at t=1.
        return [1 - step / self.num_steps for step in range(self.num_steps + 1)]

    def _features(self, states, time):
        size = states.shape[0]
        cache = DynamicCache()
        for index, layer in enumerate(self.cache.layers):
            # Self attention may append suffix K/V. Keep the original prefix immutable.
            cache.update(
                layer.keys.expand(size, -1, -1, -1),
                layer.values.expand(size, -1, -1, -1),
                index,
            )
        times = torch.as_tensor(time, device=self.device, dtype=torch.float32).expand(size)
        return self.core.denoise_features(self.valid.expand(size, -1), cache, states.float(), times)

    def velocity(self, states, time):
        return self.core.action_out_proj(self._features(states, time))

    def __call__(self, states, time):
        features = self._features(states, time)
        velocity = self.core.action_out_proj(features)
        # Appendix A.10 fits 480 expert features. An affine bias in the native
        # head stays at its checkpoint value in both posterior variants.
        if self.pooled is None:
            return velocity, features
        observation = self.pooled[:, None].expand(len(states), self.horizon, -1)
        return velocity, torch.cat((features, observation), dim=-1)

    def fit_rows(self, actions, padding, seeds):
        """A uniform flow time and a standard normal chunk per training frame (Eq. 1)."""
        size, horizon, width = actions.shape
        if (size, horizon, width) != (len(seeds), self.horizon, self.action_dim):
            raise ValueError("Recorded actions do not match the CoMP head")
        noise = torch.empty(size, horizon, self.width, device="cpu", dtype=torch.float32)
        time = torch.empty(size, device="cpu", dtype=torch.float32)
        for index, seed in enumerate(seeds):
            generator = torch.Generator(device="cpu").manual_seed(seed)
            noise[index].normal_(generator=generator)
            time[index].uniform_(generator=generator)
        noise, time = noise.to(self.device), time.to(self.device)
        clean = torch.nn.functional.pad(actions, (0, self.width - width))
        x = time[:, None, None] * noise + (1 - time[:, None, None]) * clean
        _, rows = self(x, time)
        return rows[~padding]

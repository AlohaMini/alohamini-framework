"""Off-policy h-step categorical TD and value-weighted chunk selection."""

from copy import deepcopy

import torch
from torch import nn

from .model import QFunction, T5TextEncoder, _expected_value, _two_hot_target


class ChunkCritic(nn.Module):
    def __init__(self, config, mean, std):
        super().__init__()
        self.config = config
        self.text = (
            T5TextEncoder(config.text_encoder_model) if config.use_text_conditioning else None
        )
        self.q = QFunction(config, len(mean), self.text.hidden_size if self.text else 0)
        self.register_buffer("centers", torch.linspace(config.v_min, config.v_max, config.num_bins))
        self.register_buffer("action_mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer(
            "action_scale", torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-8)
        )

    def context(self, batch, *, offset=0, network=None):
        imgs = torch.stack(
            [
                batch[k][:, offset] if batch[k].ndim == 5 else batch[k]
                for k in self.config.camera_keys
            ],
            1,
        ).to(self.centers.device)
        if imgs.dtype == torch.uint8:
            imgs = imgs.float() / 255
        text = self.text.eval().encode(batch["task"], imgs.device) if self.text else None
        return (self.q if network is None else network).encode_context(imgs, text)

    def logits(self, network, context, physical):
        return network.forward_with_context(
            context, (physical - self.action_mean) / self.action_scale
        )

    @torch.no_grad()
    def plan(
        self, batch, physical_candidates, *, elites=16, temperature=1.0, output_candidates=None
    ):
        """Candidates are [batch,count,horizon,physical action fields]."""
        if physical_candidates.ndim != 4 or physical_candidates.shape[2:] != (
            self.config.h,
            len(self.action_mean),
        ):
            raise ValueError("Candidate horizon and action fields must match the Q-function")
        b, n = physical_candidates.shape[:2]
        if not n or not 0 <= elites <= n or not temperature > 0:
            raise ValueError("Invalid candidate count, elite count or temperature")
        self.eval()
        context = self.context(batch).repeat_interleave(n, dim=1)
        scores = _expected_value(
            self.logits(self.q, context, physical_candidates.flatten(0, 1)), self.centers
        ).reshape(b, n)
        best, idx = scores.topk(elites or n, dim=1)
        values = physical_candidates if output_candidates is None else output_candidates
        if values.shape != physical_candidates.shape:
            raise ValueError("Output candidates must correspond to the scored physical actions")
        chosen = values[torch.arange(b, device=idx.device)[:, None], idx]
        return (chosen * torch.softmax(best / temperature, dim=1)[:, :, None, None]).sum(1)


class QPlanningLearner:
    def __init__(self, model, *, lr=3e-4, backbone_lr=9e-5):
        self.model = model
        self.target = deepcopy(model.q).requires_grad_(False).eval()
        encoder = model.q.image_encoder.backbone
        ids = {id(p) for p in encoder.parameters()}
        self.optimizer = torch.optim.AdamW(
            [
                {
                    "params": [
                        p for p in model.q.parameters() if p.requires_grad and id(p) not in ids
                    ]
                },
                {"params": [p for p in encoder.parameters() if p.requires_grad], "lr": backbone_lr},
            ],
            lr=lr,
            weight_decay=1e-4,
        )

    def update(self, batch):
        m = self.model.train()
        c = m.config
        action = batch["action"].to(m.centers)
        rews = batch["reward"].to(m.centers)
        with torch.no_grad():
            next_logit = m.logits(
                self.target, m.context(batch, offset=1, network=self.target), action[:, c.h :]
            )
            discount = c.gamma ** torch.arange(c.h, device=rews.device)
            y = (rews * discount).sum(1) + c.gamma**c.h * batch["bootstrap"].to(
                m.centers
            ) * _expected_value(next_logit, m.centers)
            probs = _two_hot_target(y, m.centers, c.hl_gauss_sigma)
        logits = m.logits(m.q, m.context(batch), action[:, : c.h])
        loss = -(probs * logits.float().log_softmax(-1)).sum(-1).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.q.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():
            for p, src in zip(self.target.parameters(), m.q.parameters(), strict=True):
                p.lerp_(src, c.target_tau)
            for target, source in zip(self.target.buffers(), m.q.buffers(), strict=True):
                target.copy_(source)
        return {"loss": loss.detach().item(), "target": y.mean().item()}

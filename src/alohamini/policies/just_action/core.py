"""Wan action flow with training-only supervision from frozen future VAE latents."""

import torch
from torch.nn import functional as F

from alohamini.policies.fastwam.wan import FastWAM

from .foresight import SharedForesightProjector, encode_foresight_vae_direct, per_frame_targets


class JustActionCore(FastWAM):
    def configure_foresight(self, config):
        self.readout = config.readout_layer
        self.offsets = config.future_offsets
        self.foresight_weight = config.foresight_weight
        dim = self.video_expert.hidden_dim
        keys = [f"{self.readout}_{offset}" for offset in self.offsets]
        self.foresight_projectors = torch.nn.ModuleDict(
            {
                "shared": SharedForesightProjector(
                    dim,
                    dim,
                    keys,
                    hidden_dim=config.projector_width,
                    ffn_dim=4 * config.projector_width,
                    num_heads=config.projector_heads,
                    num_layers=config.projector_layers,
                )
            }
        ).to(device=self.device, dtype=self.torch_dtype)

    def foresight_loss(self, hidden, latents, padding):
        with torch.no_grad():
            teacher, tokens = encode_foresight_vae_direct(
                latents,
                patch_size=self.video_expert.patch_size,
                output_dim=self.video_expert.hidden_dim,
            )
            valid = None
            if padding is not None:
                factor = self.vae.temporal_downsample_factor
                tail = padding[:, 1:].reshape(len(padding), -1, factor).all(-1)
                valid = ~torch.cat((padding[:, :1], tail), 1)
            targets, masks = per_frame_targets(teacher, tokens, valid)
        projector = self.foresight_projectors["shared"]
        features = projector.backbone(hidden[:, :tokens])
        terms = []
        for offset in self.offsets:
            predicted = projector.head(features, f"{self.readout}_{offset}")
            distance = 1 - F.cosine_similarity(
                predicted.float(), targets[:, offset].float(), dim=-1
            ).mean(-1)
            mask = masks[:, offset]
            terms.append((distance * mask).sum() / mask.sum().clamp_min(1))
        return torch.stack(terms).mean()

    def training_loss(self, sample, tiled=False):
        inputs = self.build_inputs(sample, tiled=tiled)
        latent = inputs["input_latents"]
        actions = inputs["action"]
        enc = dict(context=inputs["context"], context_mask=inputs["context_mask"])
        obs = inputs["first_frame_latents"]
        if obs is None:
            obs = latent[:, :, :1]
        video = self.video_expert.pre_dit(
            x=obs,
            timestep=latent.new_zeros(len(latent)),
            action=None,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
            **enc,
        )
        noise = torch.randn_like(actions)
        schedule = self.train_action_scheduler
        time = schedule.sample_training_t(
            batch_size=len(actions), device=actions.device, dtype=actions.dtype
        )
        action = self.action_expert.pre_dit(
            action_tokens=schedule.add_noise(actions, noise, time), timestep=time, **enc
        )
        streams = dict(video=video, action=action)
        mask = self._build_mot_attention_mask(
            video_seq_len=video["tokens"].shape[1],
            action_seq_len=actions.shape[1],
            video_tokens_per_frame=video["meta"]["tokens_per_frame"],
            device=actions.device,
        )
        out, hidden = self.mot(
            embeds_all={k: v["tokens"] for k, v in streams.items()},
            attention_mask=mask,
            freqs_all={k: v["freqs"] for k, v in streams.items()},
            t_mod_all={k: v["t_mod"] for k, v in streams.items()},
            context_all={
                k: dict(context=v["context"], mask=v["context_mask"]) for k, v in streams.items()
            },
            return_video_hidden_layers=[self.readout],
        )
        predicted = self.action_expert.post_dit(out["action"], action)
        target = schedule.training_target(actions, noise, time)
        error = (predicted.float() - target.float()).square().mean(-1)
        if inputs["action_is_pad"] is None:
            per_sample = error.mean(1)
        else:
            valid = ~inputs["action_is_pad"]
            per_sample = (error * valid).sum(1) / valid.sum(1).clamp_min(1)
        action_loss = (
            per_sample * schedule.training_weight(time).to(per_sample)
        ).mean() * self.loss_lambda_action
        foresight = (
            self.foresight_loss(hidden[self.readout], latent, inputs["image_is_pad"])
            * self.foresight_weight
        )
        return action_loss + foresight, dict(
            loss_action=action_loss.detach(), loss_foresight=foresight.detach()
        )

"""Joint video/action flow matching and single-block receding-horizon control."""

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from alohamini.learning.action_fields import active_action_values, zero_fixed_actions
from alohamini.policies.chunk import ChunkPolicy

from ._vendor.flow_match_scheduler import FlowMatchScheduler
from ._vendor.wan_video_dit_action_casual_chunk import CausalWanModel
from ._vendor.wan_video_image_encoder import WanImageEncoder
from ._vendor.wan_video_text_encoder import WanTextEncoder
from ._vendor.wan_video_vae import WanVideoVAE


class DreamZeroPolicy(ChunkPolicy):
    name = "dreamzero"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = CausalWanModel(**config.dit)
        self.vae = WanVideoVAE().requires_grad_(False)
        self.text_encoder = WanTextEncoder().requires_grad_(False)
        self.image_encoder = WanImageEncoder().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(config.assets_path, local_files_only=True)
        self.schedule = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.schedule.set_timesteps(1000, training=True)
        self.reset()

    def save_assets(self, path):
        self.tokenizer.save_pretrained(path)

    def reset_motor_heads(self):
        from ._vendor.wan_video_dit_action_casual_chunk import CategorySpecificLinear

        for head in (
            self.model.action_encoder,
            self.model.action_decoder,
            self.model.state_encoder,
        ):
            for layer in head.modules():
                if isinstance(layer, CategorySpecificLinear):
                    with torch.no_grad():
                        layer.W.normal_(std=0.02)
                        layer.b.zero_()

    def video(self, batch, *, training):
        views = []
        for key in self.config.camera_keys:
            view = batch[key]
            if view.ndim == 4:
                view = view[:, None]
            views.append(view if training else view[:, :1])
        head, left, right = views
        grid = torch.cat(
            (torch.cat((head, right), -1), torch.cat((left, torch.zeros_like(head)), -1)), -2
        )
        return (grid.transpose(1, 2) * 2 - 1).to(self.model.patch_embedding.weight.dtype)

    @torch.no_grad()
    def condition(self, video, tasks):
        self.vae.eval()
        self.text_encoder.eval()
        self.image_encoder.eval()
        ids = self.tokenizer(
            list(tasks),
            padding="max_length",
            max_length=self.model.text_len,
            truncation=True,
            return_tensors="pt",
        ).to(video.device)
        text = self.text_encoder(ids.input_ids, ids.attention_mask).masked_fill(
            ~ids.attention_mask.bool()[:, :, None], 0
        )
        image = video[:, :, :1]
        clip = self.image_encoder.encode_image(image.transpose(1, 2))
        num_frames = 4 * self.model.num_frame_per_block
        blank = F.pad(image, (0, 0, 0, 0, 0, num_frames))
        y = self.vae.encode(blank)
        mask = y.new_zeros((len(y), 4, *y.shape[2:]))
        mask[:, :, 0] = 1
        if (y.shape[-1] // 2) * (y.shape[-2] // 2) != self.model.frame_seqlen:
            raise ValueError("Camera tile resolution must match the pretrained spatial token grid")
        return text, clip, torch.cat((mask, y), 1)

    def state(self, batch):
        state = batch["observation.state"].reshape(len(batch["task"]), 1, -1)
        return F.pad(state, (0, self.model.max_state_dim - state.shape[-1])).to(
            self.model.patch_embedding.weight.dtype
        )

    def forward(self, batch):
        video = self.video(batch, training=True)
        text, clip, y = self.condition(video, batch["task"])
        with torch.no_grad():
            latents = self.vae.encode(video)
        actions = batch["action"].to(latents.dtype)
        width = actions.shape[-1]
        actions = F.pad(actions, (0, self.model.action_dim - width))
        b, _, frames, _, _ = latents.shape
        if frames != 1 + self.model.num_frame_per_block:
            raise ValueError("Incomplete video training block")
        idx = torch.randint(1000, (b, 2), device=latents.device)
        grid = self.schedule.timesteps.to(latents.device)
        weights = self.schedule.linear_timesteps_weights.to(latents.device)
        vi = torch.cat((idx[:, :1], idx[:, 1:].expand(-1, frames - 1)), 1)
        ai = idx[:, 1:].expand(-1, actions.size(1))
        vt, at = grid[vi], grid[ai]
        vs = (vt[:, None, :, None, None] / 1000).to(latents.dtype)
        ac = (at[:, :, None] / 1000).to(actions.dtype)
        vz, az = torch.randn_like(latents), torch.randn_like(actions)
        vid, act = self.model(
            latents.lerp(vz, vs),
            timestep=vt,
            context=text,
            clip_feature=clip,
            y=y,
            seq_len=frames * self.model.frame_seqlen,
            state=self.state(batch),
            embodiment_id=idx[:, 0] * 0,
            action=zero_fixed_actions(actions.lerp(az, ac), self.config),
            timestep_action=at,
            clean_x=latents,
        )
        vl = ((vid.float() - (vz - latents).float()).square().mean((1, 3, 4)) * weights[vi]).mean()
        residual = act[:, :, :width].float() - (az - actions)[:, :, :width].float()
        error = active_action_values(residual, self.config).square().mean(-1)
        valid = ~batch.get("action_is_pad", torch.zeros_like(ai, dtype=torch.bool))
        al = (error * weights[ai] * valid).sum() / valid.sum().clamp_min(1)
        return (vl + al) * batch.get("_loss_weight", 1.0), dict(
            video=vl.detach(), action=al.detach()
        )

    @torch.no_grad()
    def predict_action_chunk(self, batch):
        video = self.video(batch, training=False)
        text, clip, y = self.condition(video, batch["task"])
        first = y[:, 4:, :1]
        m = self.model
        b = len(first)
        cache = [first.new_empty(2, b, 0, m.num_heads, m.dim // m.num_heads) for _ in m.blocks]
        fields = dict(context=text, clip_feature=clip, crossattn_cache=None)
        zeros = first.new_zeros(b, 1)
        _, _, cache = m(
            first,
            timestep=zeros,
            y=y[:, :, :1],
            seq_len=m.frame_seqlen,
            kv_cache=cache,
            current_start_frame=0,
            **fields,
        )
        frames = m.num_frame_per_block
        z = torch.randn_like(y[:, 4:, 1:])
        a = z.new_empty(b, self.config.chunk_size, m.action_dim).normal_()
        state = self.state(batch)
        sigmas = torch.linspace(1, 0, self.config.denoising_steps + 1, device=z.device)
        sigmas = 5 * sigmas / (1 + 4 * sigmas)
        for sigma, nxt in zip(sigmas[:-1], sigmas[1:], strict=True):
            t = sigma * 1000
            v, u, _ = m(
                z,
                timestep=t.expand(b, frames),
                y=y[:, :, 1:],
                seq_len=m.frame_seqlen * frames,
                kv_cache=cache,
                current_start_frame=1,
                action=zero_fixed_actions(a, self.config),
                timestep_action=t.expand(b, a.size(1)),
                state=state,
                embodiment_id=zeros[:, 0].long(),
                **fields,
            )
            z = z + (nxt - sigma) * v
            a = a + (nxt - sigma) * u
        return a[:, :, : self.config.action_feature.shape[0]]

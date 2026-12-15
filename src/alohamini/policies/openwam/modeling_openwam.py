"""OpenWAM-alpha tensor path, using the platform's optimizer and distributed runtime."""

import hashlib
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule

from alohamini.learning.frozen_features import FrozenFeatureCache
from alohamini.policies.chunk import ChunkPolicy

from ._vendor.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
from ._vendor.model.architectures.utils.common import downsample_video_mask_to_latent
from ._vendor.model.video_backbone.wan.models.dit import WanModel
from ._vendor.model.video_backbone.wan.models.text_encoder import (
    HuggingfaceTokenizer,
    WanTextEncoder,
)
from ._vendor.model.video_backbone.wan.models.vae import WanVideoVAE38
from ._vendor.model.video_backbone.wan.shared.diffusion.flow_match import FlowMatchScheduler
from ._vendor.model.video_backbone.wan_backbone import Wan22Ti2v
from .semantic import WIDTH, action_padding, scatter


class AlphaArchitecture(DualSystemSelfAttnArchitecture):
    def _init_video_backbone(self, cfg):
        spec = cfg["native_config"]
        holder = SimpleNamespace(
            dit=WanModel(**spec.wan),
            vae=WanVideoVAE38(**spec.vae),
            text_encoder=WanTextEncoder(**spec.text_encoder),
            tokenizer=HuggingfaceTokenizer(
                spec.assets_path,
                seq_len=512,
                clean="whitespace",
                local_files_only=True,
                trust_remote_code=False,
            ),
            scheduler=FlowMatchScheduler("Wan"),
            height_division_factor=32,
            width_division_factor=32,
            time_division_factor=4,
            time_division_remainder=1,
        )
        self.video_backbone = Wan22Ti2v(holder, shift_video=spec.shift)


class OpenWAMPolicy(ChunkPolicy):
    name = "openwam"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.semantic = config.action_representation == "alpha80"
        if self.semantic:
            self.action_slots = config.alpha80_layout["features"]["action"]["slots"]
            self.state_slots = config.alpha80_layout["features"]["observation.state"]["slots"]
        self.network = AlphaArchitecture(
            dict(
                native_config=config,
                dim=config.action_hidden_dim,
                ffn_dim=config.action_ffn_dim,
                action_dim=WIDTH if self.semantic else config.action_feature.shape[0],
                state_dim=WIDTH if self.semantic else config.robot_state_feature.shape[0],
                use_proprioception=True,
                bridge_interval=1,
                shift_action=config.shift,
                attention_mask_mode="mutual",
                video_attention_mask_mode="first_frame_causal",
                mot_checkpoint_mixed_attn=config.gradient_checkpointing,
            )
        )
        self.network.to(dtype=getattr(torch, config.dtype))
        for module in (self.network.video_backbone.vae, self.network.video_backbone.text_encoder):
            module.requires_grad_(False).eval()
        self.network.init_training_schedulers()
        self._text_cache = FrozenFeatureCache(max_bytes=512 * 1024 * 1024)
        self.network.video_backbone.text_encoder.register_load_state_dict_post_hook(
            self._invalidate_text_cache
        )
        self.reset()

    def _invalidate_text_cache(self, *_args):
        self._text_cache = FrozenFeatureCache(max_bytes=self._text_cache.max_bytes)

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._invalidate_text_cache()
        return result

    def _text_cache_precision(self, ref):
        encoder = self.network.video_backbone.text_encoder
        autocast_dtype = (
            torch.get_autocast_dtype(ref.device.type)
            if torch.is_autocast_enabled(ref.device.type)
            else None
        )
        return ref.device, next(encoder.parameters()).dtype, autocast_dtype

    @staticmethod
    def _text_key(ids_row, mask_row, precision):
        digest = hashlib.sha256()
        digest.update(repr(precision).encode())
        digest.update(b":")
        digest.update(ids_row.contiguous().numpy().tobytes())
        digest.update(b":")
        digest.update(mask_row.contiguous().numpy().tobytes())
        return digest.hexdigest()

    @torch.no_grad()
    def _run_text_encoder(self, ids_cpu, mask_cpu, device):
        vb = self.network.video_backbone
        ids = ids_cpu.to(device, non_blocking=True)
        mask = mask_cpu.to(device, non_blocking=True)
        return vb.text_encoder(ids, mask).masked_fill(~mask.bool()[..., None], 0)

    @torch.no_grad()
    def _encode_text(self, tasks, ref):
        vb = self.network.video_backbone
        ids_cpu, mask_cpu = vb._tokenizer(tasks, return_mask=True, add_special_tokens=True)
        seq_lens = mask_cpu.sum(-1).to(ref.device, non_blocking=True)
        if isinstance(self, FSDPModule):
            # Every rank must run the sharded encoder collectives in the same order.
            context = self._run_text_encoder(ids_cpu, mask_cpu, ref.device)
            return context, seq_lens
        precision = self._text_cache_precision(ref)
        keys = [
            self._text_key(ids_row, mask_row, precision)
            for ids_row, mask_row in zip(ids_cpu, mask_cpu, strict=True)
        ]
        row_by_key = {}
        for index, key in enumerate(keys):
            row_by_key.setdefault(key, index)

        def produce(missing):
            indices = [row_by_key[key] for key in missing]
            encoded = self._run_text_encoder(ids_cpu[indices], mask_cpu[indices], ref.device)
            return list(encoded.unbind(0))

        features = self._text_cache.get_many(keys, produce)
        context = torch.stack(features, dim=0).to(ref.device, non_blocking=True)
        return context, seq_lens

    @torch.no_grad()
    def prepare_runtime_cache(self, tasks, *, batch_size=8):
        """Synchronously precompute frozen UMT5 features for known train/eval tasks."""
        if isinstance(self, FSDPModule):
            return 0
        self._invalidate_text_cache()
        unique_tasks = sorted({t for t in tasks if isinstance(t, str) and t.strip()})
        if not unique_tasks:
            return 0
        ref = self._runtime()
        vb = self.network.video_backbone
        precision = self._text_cache_precision(ref)
        ids_cpu, mask_cpu = vb._tokenizer(unique_tasks, return_mask=True, add_special_tokens=True)
        # The final layer norm keeps the encoder output in its weight dtype under autocast.
        elem_size = vb.text_encoder.norm.weight.element_size()
        entry_bytes = ids_cpu.shape[1] * vb.text_encoder.dim * elem_size
        keys = [
            self._text_key(ids_row, mask_row, precision)
            for ids_row, mask_row in zip(ids_cpu, mask_cpu, strict=True)
        ]
        unique_indices = list(dict.fromkeys(keys))
        if len(unique_indices) * entry_bytes > self._text_cache.max_bytes:
            return 0
        row_by_key = {}
        for index, key in enumerate(keys):
            row_by_key.setdefault(key, index)
        for start in range(0, len(unique_indices), batch_size):
            chunk_keys = unique_indices[start : start + batch_size]

            def produce(missing):
                indices = [row_by_key[key] for key in missing]
                encoded = self._run_text_encoder(ids_cpu[indices], mask_cpu[indices], ref.device)
                return list(encoded.unbind(0))

            self._text_cache.get_many(chunk_keys, produce)
        return len(unique_indices)

    def train(self, mode=True):
        super().train(mode)
        self.network.video_backbone.vae.eval()
        self.network.video_backbone.text_encoder.eval()
        return self

    def _runtime(self):
        ref = next(self.parameters())
        # Forward-time metadata only: FSDP owns parameter movement and materialization.
        self.network._device, self.network._dtype = ref.device, ref.dtype
        for backbone in self.network.backbones.values():
            backbone._device, backbone._dtype = ref.device, ref.dtype
        return ref

    def _canvas(self, batch):
        height, width = self.config.canvas_size
        frames = next(batch[key] for key in self.config.camera_layout if key is not None)
        if frames.ndim == 4:
            frames = frames[:, None]
        b, t = frames.shape[:2]
        canvas = frames.new_zeros(b, t, 3, height, width)
        split = height * 2 // 3
        slots = [
            (0, split, 0, width),
            (split, height, 0, width // 2),
            (split, height, width // 2, width),
        ]
        for key, (top, bottom, left, right) in zip(self.config.camera_layout, slots, strict=True):
            if key is None:
                continue
            value = batch[key]
            if value.ndim == 4:
                value = value[:, None]
            if value.shape[:2] != (b, t):
                raise ValueError("All OpenWAM cameras must share a temporal window")
            value = F.interpolate(
                value.flatten(0, 1),
                (bottom - top, right - left),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            canvas[..., top:bottom, left:right] = value.reshape(b, t, 3, bottom - top, right - left)
        return canvas.permute(0, 2, 1, 3, 4).mul(2).sub(1)

    @torch.no_grad()
    def _encode(self, batch):
        ref = self._runtime()
        vb = self.network.video_backbone
        pixels = self._canvas(batch).to(dtype=ref.dtype)
        latents = vb.vae.batch_encode(pixels, device=ref.device)
        context, seq_lens = self._encode_text(batch["task"], ref)
        return dict(
            input_latents=latents,
            context=context,
            seq_lens=seq_lens,
            first_frame_latents=latents[:, :, :1],
            fuse_vae_embedding_in_latents=True,
        )

    @property
    def active_slots(self):
        indices = getattr(self.config, "active_slot_indices", range(len(self.action_slots)))
        return [self.action_slots[i] for i in indices]

    @property
    def inactive_slots(self):
        used = set(self.active_slots)
        return [slot for slot in range(WIDTH) if slot not in used]

    def forward(self, batch):
        inputs = self._encode(batch)
        pad = torch.stack(
            [batch[key + "_is_pad"] for key in self.config.camera_layout if key is not None]
        ).any(0)
        inputs.update(
            actions=batch["action"],
            proprio=batch["observation.state"],
            action_is_pad=batch["action_is_pad"],
            video_is_pad=downsample_video_mask_to_latent(pad, skip_first=True),
            use_gradient_checkpointing=self.config.gradient_checkpointing,
        )
        if self.semantic:
            slots = self.active_slots
            values, padding = batch["action"], batch["action_is_pad"]
            if indices := getattr(self.config, "active_slot_indices", None):
                values = values[..., indices]
                if padding.ndim == values.ndim:
                    padding = padding[..., indices]
            inputs.update(
                actions=scatter(values, slots),
                proprio=scatter(batch["observation.state"], self.state_slots),
                action_is_pad=action_padding(padding, values, slots),
            )
        output = self.network.compute_loss(
            **inputs, lambda_video=self.config.lambda_video, lambda_action=self.config.lambda_action
        )
        return output["loss"] * batch.get("_loss_weight", 1.0), {
            key: output[key] for key in ("loss_video", "loss_action")
        }

    @torch.no_grad()
    def predict_action_chunk(self, batch):
        # Only current observations condition inference. Never encode future supervision.
        batch = dict(batch)
        for key in self.config.image_features:
            if batch[key].ndim == 5:
                batch[key] = batch[key][:, 0]
            elif batch[key].ndim != 4:
                raise ValueError("OpenWAM requires BCHW images or a training video window")
        inputs = self._encode(batch)
        first = inputs.pop("input_latents")
        b, c, _, h, w = first.shape
        nlatent = 1 + self.config.chunk_size // (4 * self.config.video_stride)
        video = torch.randn(b, c, nlatent, h, w, dtype=first.dtype, device=first.device)
        action = torch.randn(
            b,
            self.config.chunk_size,
            WIDTH if self.semantic else self.config.action_feature.shape[0],
            dtype=first.dtype,
            device=first.device,
        )
        proprio = batch["observation.state"].to(first.dtype)
        if self.semantic:
            proprio = scatter(proprio, self.state_slots)
            inactive_slots = self.inactive_slots
            inactive_noise = action[..., inactive_slots].clone()
        sigma = torch.linspace(1, 0, self.config.num_steps + 1, device=first.device)
        sigma = self.config.shift * sigma / (1 + (self.config.shift - 1) * sigma)
        for now, after in zip(sigma[:-1], sigma[1:], strict=True):
            video[:, :, :1] = first
            t = (now * 1000).expand(b).to(first.dtype)
            v_video, v_action = self.network(
                action,
                t,
                proprio=proprio,
                latents=video,
                timestep=t,
                **inputs,
            )
            video = video + (after - now) * v_video
            action = action + (after - now) * v_action
            if self.semantic:
                # Upstream clamps unused clean targets to zero along their noise path.
                action[..., inactive_slots] = after * inactive_noise
        if self.semantic:
            action = action[..., self.action_slots]
        return action.float()

    def save_assets(self, path):
        self.network.video_backbone._tokenizer.tokenizer.save_pretrained(path)

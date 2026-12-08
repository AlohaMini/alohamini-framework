"""JAM's shared causal predictor with platform observation and action windows."""

from copy import deepcopy
from pathlib import Path

import torch
from torch.distributed.fsdp import FSDPModule

from alohamini.policies.chunk import ChunkPolicy

from ._vendor.action_heads import LiberoActionHead, RoboTwinPoseActionHead
from ._vendor.data.sampling import coverage_weights
from ._vendor.layers import MLPAggregator
from ._vendor.models import (
    JAM,
    DINOv3VisionBackbone,
    InstructionConditioner,
    MotionAlignmentMLP,
    RGBReadoutProbe,
)
from ._vendor.predictor import SharedCausalPredictor
from ._vendor.regularizers import VISReg
from ._vendor.training.losses import compute_losses, prepare_images


class RecordedActionHead(LiberoActionHead):
    def __init__(self, width, *args, **kwargs):
        self.action_dim = self.action_entity_dim = width
        super().__init__(*args, **kwargs)


class JAMPolicy(ChunkPolicy):
    name = "jam"

    def __init__(self, config):
        super().__init__()
        self.config = config
        r = self.recipe = deepcopy(config.recipe)
        r["data"]["adapter"] = config.action_protocol
        r["train"]["context_length"] = config.history_frames
        stride, horizon = config.observation_stride, config.chunk_size
        r["motion_alignment"]["stride"] = (
            stride * max(1, (horizon // stride) // 2)
            if config.recipe["data"]["adapter"] == "robotwin"
            else horizon
        )
        root = Path(config.assets_path) / "backbones"
        vision = DINOv3VisionBackbone(
            root / "dinov3", local_files_only=True, init_from_config_only=True
        )
        dim = r["model"]["embed_dim"]
        text = InstructionConditioner(
            root / "siglip",
            dim,
            max_length=r["instruction_conditioner"]["max_length"],
            local_files_only=True,
            init_from_config_only=True,
        )
        width = config.action_feature.shape[0]
        entity = 8 if config.action_protocol == "robotwin" else width
        predictor = SharedCausalPredictor(
            dim,
            **r["predictor"],
            action_dim=width,
            action_entity_dim=entity,
            reference_dt=1 / r["reference_fps"],
            context_length=config.history_frames,
            action_chunk_size=config.chunk_size,
            policy_prediction_steps=config.chunk_size,
            policy_horizon_seconds=config.chunk_size / config.fps,
        )
        views = len(config.camera_keys)
        aggregator = MLPAggregator(
            vision.config.hidden_size,
            dim,
            hidden_dim=r["aggregator"]["hidden_dim"],
            max_num_views=views,
            image_types=("raw", "diff"),
        )
        self.model = JAM(vision, aggregator, predictor, text)
        opts = r["action_head"]
        args = dict(
            hidden=opts["hidden_dim"],
            heads=opts["heads"],
            depth=opts["depth"],
            time_dim=opts["time_dim"],
            mlp_ratio=opts["mlp_ratio"],
            dropout=opts["dropout"],
            qk_rms_norm=opts["qk_rms_norm"],
            qk_rms_norm_eps=opts["qk_rms_norm_eps"],
            action_chunk_size=config.chunk_size,
            reference_dt=1 / r["reference_fps"],
            attention_mode=opts["attention_mode"],
        )
        if config.action_protocol == "robotwin":
            self.model.action_head = RoboTwinPoseActionHead(
                dim,
                **args,
                action_center=torch.zeros(width),
                action_scale=torch.ones(width),
                future_center=torch.tensor(([0.0] * 7 + [0.5]) * 2),
                future_scale=torch.tensor(([1.0] * 7 + [-0.5]) * 2),
            )
        else:
            self.model.action_head = RecordedActionHead(width, dim, **args)
            r["loss"].pop("current_pose", None)
        self.model.motion_alignment_mlp = MotionAlignmentMLP(
            dim, r["motion_alignment"]["hidden_dim"]
        )
        self.model.rgb_readout = RGBReadoutProbe(
            dim, num_views=views, hidden=r["motion_alignment"]["rgb_readout"]["hidden_dim"]
        )
        reg = {
            k: v
            for k, v in r["distribution_regularizer"].items()
            if k not in {"type", "ddp_gather", "max_pool_size"}
        }
        self.model.difference_distribution_regularizer = VISReg(embed_dim=dim, **reg)
        self.state_regularizer = VISReg(embed_dim=dim, **reg)
        count = r["vision_backbone"]["finetune_last_layers"]
        if count >= 0:
            vision.requires_grad_(False)
            if count:
                for layer in vision.spatial_layers[-count:]:
                    layer.requires_grad_(True)
                vision.vision_model.norm.requires_grad_(True)
        self.reset()

    def import_release(self, path):
        release = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if release.get("jam_format_version") != 2 or (
            self.config.action_protocol == "robotwin"
            and release.get("jam_action_prefix_version") != 2
        ):
            raise ValueError("Unsupported JAM release or issued-command reference version")
        state = release["jam_ema_state"]
        # Transformers 5 flattens the SigLIP text_model wrapper.
        own = self.model.state_dict()
        state = {
            (
                k.replace(
                    "instruction_conditioner.encoder.text_model.",
                    "instruction_conditioner.encoder.",
                )
                if k not in own
                else k
            ): v
            for k, v in state.items()
        }
        if self.config.action_protocol != "recorded":
            self.model.load_state_dict(state, strict=True)
            return
        reset = ("action_head.", "predictor.action_conditioner.")
        shared = {k: v for k, v in state.items() if not k.startswith(reset)}
        result = self.model.load_state_dict(shared, strict=False)
        if result.unexpected_keys or any(not k.startswith(reset) for k in result.missing_keys):
            raise ValueError(f"Incompatible JAM release: {result}")

    def save_assets(self, path):
        root = path / "backbones"
        self.model.vision_backbone.config.save_pretrained(root / "dinov3")
        self.model.instruction_conditioner.encoder.config.save_pretrained(root / "siglip")
        self.model.instruction_conditioner.tokenizer.save_pretrained(root / "siglip")

    def _frames(self, batch):
        views = [batch[k] for k in self.config.camera_keys]
        frames = torch.stack([v[:, None] if v.ndim == 4 else v for v in views], dim=2)
        mask = torch.ones(frames.shape[:2], dtype=torch.bool, device=frames.device)
        for key in self.config.camera_keys:
            if key + "_is_pad" in batch:
                mask &= ~batch[key + "_is_pad"].reshape_as(mask)
        return (frames.clamp(0, 1) * 255).round().byte(), mask

    def _embedded(self, data):
        return self.model.encode_frames(
            prepare_images(data),
            self.recipe["vision_backbone"]["microbatch_size"],
            data["seq_valid_mask"],
        )

    def forward(self, batch):
        c = self.config
        frames, valid = self._frames(batch)
        weight = batch.get("_loss_weight", 1.0)
        if not self.training and isinstance(self, FSDPModule) and weight == 0:
            # The evaluation sampler supplied a placeholder to participate in
            # collectives; its frames must contribute to neither global VISReg pool.
            valid = torch.zeros_like(valid)
        b, t = valid.shape
        stride, horizon = c.observation_stride, c.chunk_size
        device = frames.device
        idx = torch.arange(t, device=device)[:, None] * stride + torch.arange(
            horizon, device=device
        )
        times = torch.arange(t, device=device).expand(b, -1) * stride / c.fps
        action_time = (1 + torch.arange(horizon, device=device)).expand(b, t, -1) / c.fps
        history = batch["past_action"]
        history_pad = batch["past_action_is_pad"]
        commands = torch.cat((history[:, 1:], batch["action"]), dim=1)
        padded = torch.cat((history_pad[:, 1:], batch["action_is_pad"]), dim=1)
        available = idx < commands.shape[1]
        indices = idx.clamp_max(commands.shape[1] - 1)
        start = (batch["sequence_index"] + 1 - history.shape[1]).clamp_min(0)
        n = c.history_frames
        data = dict(
            seq=frames,
            seq_valid_mask=valid,
            text=batch["task"],
            pad_mask=valid[:, :-1] & valid[:, 1:],
            start_idx=start,
            sample_stride=torch.full_like(start, stride),
            action_target=commands[:, indices],
            action_valid=available & ~padded[:, indices],
            frame_time=times,
            transition_dt=times.diff(),
            action_time=action_time,
            world_sampling_weight=torch.stack(
                [coverage_weights(int(i), stride, t, 1) for i in start]
            ).to(device),
            policy_sampling_weight=torch.stack(
                [coverage_weights(int(i), stride, t, t - n) for i in start]
            ).to(device),
        )
        if c.action_protocol == "robotwin":
            data.update(
                observed_pose=batch["observation.state"],
                observed_pose_valid=valid,
                last_action=torch.cat([history[:, :1], commands[:, idx[1:, 0] - 1]], 1),
                last_action_valid=torch.cat([~history_pad[:, :1], ~padded[:, idx[1:, 0] - 1]], 1),
            )
        result = compute_losses(
            self.model,
            self._embedded(data),
            data,
            self.state_regularizer,
            self.recipe,
            training=self.training,
            # Replicated evaluation keeps per-batch pools. FSDP pools span the ranks.
            collective_regularizers=self.training or isinstance(self, FSDPModule),
        )
        return result["loss"] * weight, result["raw"]

    def predict_action_chunk(self, batch):
        c = self.config
        frames, valid = self._frames(batch)
        frames, valid = frames[:, : c.history_frames], valid[:, : c.history_frames]
        b, t = valid.shape
        z = self._embedded(dict(seq=frames, seq_valid_mask=valid))
        txt, mask = self.model.encode_instruction(batch["task"], device=z.device, dtype=z.dtype)
        times = torch.arange(t, device=z.device).expand(b, -1) * c.observation_stride / c.fps
        h = self.model.predictor(z, txt, mask, state_time=times, state_valid=valid)["state_h"][
            :, -1
        ]
        at = (1 + torch.arange(c.chunk_size, device=z.device)).expand(b, -1) / c.fps
        kwargs = {}
        if c.action_protocol == "robotwin":
            # Offline replay supplies the issued reference. At reset its observed pose is used.
            poses = batch["observation.state"].reshape(b, -1, 16)
            reference = poses[:, min(c.history_frames, poses.shape[1]) - 1]
            if "past_action" in batch:
                reference = torch.where(
                    batch["past_action_is_pad"][:, -1, None], reference, batch["past_action"][:, -1]
                )
            elif self._issued_command is not None:
                reference = self._issued_command
            kwargs = dict(
                last_action=reference,
                last_action_valid=torch.ones_like(reference[:, 0], dtype=torch.bool),
            )
        return self.model.predict_actions(
            h,
            z_now=z[:, -1],
            action_time=at,
            future_time=at[:, -1],
            text_tokens=txt,
            text_mask=mask,
            **kwargs,
        )

    def reset(self):
        super().reset()
        self._issued_command = None

    def select_action(self, batch):
        command = super().select_action(batch)
        self._issued_command = command.detach()
        return command

import json
import math
import shutil
from copy import deepcopy
from pathlib import Path

import torch

from alohamini.policies.chunk import ChunkPolicy

from ._vendor.lang_cache import LangCache
from .configuration import VIEWS
from .language import FILES, language_batch


def build_core(config):
    from ._vendor.dpc import DPCModel
    from ._vendor.encoder import DPCEncoder

    recipe = json.loads(Path(__file__).with_name("wam_660k.json").read_text())
    recipe.update(
        use_fa4=config.use_fa4, grad_checkpointing=config.gradient_checkpointing, far_goal_prob=0.0
    )
    return DPCModel(encoder=DPCEncoder(**recipe.pop("encoder")), **recipe)


def pack(value, slots):
    active = [(i, s) for i, s in enumerate(slots) if s is not None]
    src, dst = zip(*active, strict=True)
    result = value.new_zeros((*value.shape[:-1], 80))
    result[..., list(dst)] = value[..., list(src)]
    mask = torch.zeros(80, dtype=torch.bool, device=value.device)
    mask[list(dst)] = True
    return result, mask


class DPCPolicy(ChunkPolicy):
    name = "dpc_wam"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.cache = LangCache(config.assets_path)
        self.core = build_core(config)
        self.target_encoder = deepcopy(self.core.encoder).eval().requires_grad_(False)
        self.core.set_target_encoder(self.target_encoder)
        self.reset()

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    @torch.no_grad()
    def update(self):
        for target, source in zip(
            self.target_encoder.parameters(), self.core.encoder.parameters(), strict=True
        ):
            target.lerp_(source.to(target.dtype), 1 - self.config.target_decay)
        for target, source in zip(
            self.target_encoder.buffers(), self.core.encoder.buffers(), strict=True
        ):
            target.copy_(source)

    def get_optim_params(self):
        backbone = list(self.core.encoder.backbone.parameters())
        ids = {id(p) for p in backbone}
        return [
            {"params": [p for p in self.parameters() if p.requires_grad and id(p) not in ids]},
            {"params": [p for p in backbone if p.requires_grad], "lr_scale": 0.1},
        ]

    def _video(self, batch, current=False):
        images = {}
        for slot, name in self.config.camera_layout.items():
            x = batch["observation.images." + name]
            if x.ndim == 4:
                x = x.unsqueeze(1)
            images[slot] = x[:, :1] if current else x
        template = images["primary"]
        return {k: images[k] if k in images else torch.zeros_like(template) for k in VIEWS}

    def _conditions(self, batch):
        if self.cache.dir != Path(self.config.assets_path):
            self.cache = LangCache(self.config.assets_path)
        value = batch["observation.state"]
        state, mask = pack(
            value[:, 0] if value.ndim == 3 else value,
            self.config.u80_layout["observation.state"]["slots"],
        )
        return dict(
            lang_proprio=state,
            lang_proprio_mask=mask.expand_as(state),
            **language_batch(self.cache, batch["task"], value.device),
        )

    def forward(self, batch):
        slots = self.config.u80_layout["action"]["slots"]
        active = getattr(self.config, "active_slot_indices", range(len(slots)))
        selected = [slot if i in active else None for i, slot in enumerate(slots)]
        a, mask = pack(batch["action"], selected)
        valid = ~batch["action_is_pad"]
        out = self.core(
            video=self._video(batch),
            action=a,
            action_mask=valid[:, :, None] & mask,
            frame_valid=torch.ones(len(a), self.core.num_frames, device=a.device, dtype=torch.bool),
            **self._conditions(batch),
        )
        return out["loss"] * batch.get("_loss_weight", 1.0), {
            k: out[k].detach() for k in ("loss_a", "loss_z", "loss_skip")
        }

    @torch.no_grad()
    def predict_action_chunk(self, batch):
        video = self._video(batch, current=True)
        z = self.core.encoder(list(video.values()))
        z = z.expand(-1, self.core.num_frames, -1, -1)
        slots = self.config.u80_layout["action"]["slots"]
        K = self.core.action_chunk_size
        dummy = z.new_zeros(len(z), (self.core.num_frames - 1) * K, 80)
        mask = torch.zeros(80, dtype=torch.bool, device=z.device)
        active = getattr(self.config, "active_slot_indices", range(len(slots)))
        mask[[slots[i] for i in active]] = True
        blocks = (
            math.ceil(self.config.chunk_size / (K * self.core.frames_per_block))
            * self.core.frames_per_block
        )
        out = self.core.sample(
            None,
            dummy,
            mode="open_loop",
            z_clean=z,
            n_context_blocks=1,
            num_blocks=blocks,
            num_steps=self.config.num_inference_steps,
            action_mask=mask,
            **self._conditions(batch),
        )
        return out["a_pred"][:, :blocks].flatten(1, 2)[:, : self.config.chunk_size, slots].float()

    def save_assets(self, path):
        path.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            source = Path(self.config.assets_path) / name
            if source.resolve() != (path / name).resolve():
                shutil.copyfile(source, path / name)

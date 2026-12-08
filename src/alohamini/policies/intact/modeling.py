from contextlib import nullcontext
from types import SimpleNamespace

import torch
from torch import nn
from transformers import ViTConfig, ViTModel

from alohamini.policies.chunk import ChunkPolicy
from alohamini.policies.lewm.modeling_lewm import GlobalSIGReg, LeWMPolicy
from alohamini.policies.sadl.regularizer import SharedBatchNorm1d, supply_loss

from ._vendor.jepa import JEPA
from ._vendor.module import MLP, ARPredictor, Embedder, IntentActionActor
from ._vendor.objectives import paired_intent_action_loss, predict_adjacent_latents


class IntactPolicy(ChunkPolicy):
    name = "intact"
    set_goal = LeWMPolicy.set_goal

    def __init__(self, config):
        super().__init__()
        self.config = c = config
        self.camera = next(iter(c.image_features))
        size = c.image_features[self.camera].shape[-1]
        dim, width = c.embed_dim, c.action_block * c.action_feature.shape[0]
        encoder = ViTModel(
            ViTConfig(
                image_size=size,
                patch_size=c.patch_size,
                hidden_size=dim,
                num_hidden_layers=c.encoder_depth,
                num_attention_heads=c.encoder_heads,
                intermediate_size=c.encoder_mlp_dim,
            ),
            add_pooling_layer=False,
            use_mask_token=False,
        )
        if c.gradient_checkpointing:
            encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        norm = SharedBatchNorm1d if c.sadl_weight else nn.BatchNorm1d
        self.world = JEPA(
            encoder,
            ARPredictor(
                num_frames=c.history_size,
                input_dim=dim,
                hidden_dim=dim,
                output_dim=dim,
                depth=c.predictor_depth,
                heads=c.predictor_heads,
                mlp_dim=c.predictor_mlp_dim,
                dim_head=c.predictor_head_dim,
                dropout=c.dropout,
            ),
            Embedder(input_dim=width, emb_dim=dim),
            MLP(dim, c.projector_hidden_dim, dim, norm_fn=norm),
            MLP(dim, c.projector_hidden_dim, dim, norm_fn=norm),
            IntentActionActor(
                embed_dim=dim,
                action_emb_dim=dim,
                action_dim=width,
                hidden_dim=c.actor_hidden_dim,
                depth=c.actor_depth,
            ),
        )
        self.sigreg = GlobalSIGReg(c.sigreg_knots, c.sigreg_projections)
        self._goal = None
        self.reset()

    def forward(self, batch):
        c = self.config
        pixels = batch[self.camera]
        b, t = pixels.shape[:2]
        if t != c.num_frames:
            raise ValueError("INTACT training requires the full future RGB window")
        actions = batch["action"].reshape(b, t - 1, -1)
        prev = torch.cat([batch["past_action"].reshape(b, 1, -1), actions[:, :-1]], 1)
        # oneDNN on AVX2 CPUs can run the BF16 ViT forward but lacks the
        # corresponding GELU and patch-embedding backward kernels.
        cpu_amp = pixels.device.type == "cpu" and torch.is_autocast_enabled("cpu")
        with torch.autocast("cpu", enabled=False) if cpu_amp else nullcontext():
            h = self.world.encoder(
                (pixels.float() if cpu_amp else pixels).flatten(0, 1), interpolate_pos_encoding=True
            ).last_hidden_state[:, 0]
        z = self.world.projector(h).reshape(b, t, -1)
        # The final embedding has no outgoing transition; its action embedding is never read.
        ae = self.world.action_encoder(actions)
        pred = predict_adjacent_latents(
            self.world, z, torch.cat([ae, ae[:, -1:]], 1), c.history_size
        )
        prediction = (pred.float() - z[:, 1:].float()).square().mean()
        reg = self.sigreg(z.transpose(0, 1))
        cfg = SimpleNamespace(
            loss=SimpleNamespace(
                intent=SimpleNamespace(local_weight=c.local_weight, goal_weight=c.goal_weight)
            )
        )
        terms = paired_intent_action_loss(self.world, z, prev, actions, cfg)
        total = prediction + c.sigreg_weight * reg + terms["intent_loss"]
        metrics = dict(
            prediction_loss=prediction.detach(),
            sigreg_loss=reg.detach(),
            local_nll=terms["local_nll"],
            goal_nll=terms["goal_nll"],
        )
        if c.sadl_weight:
            bridge = supply_loss(
                h.reshape(b, t, -1), z, reg, self.sigreg, global_batch=self.training
            )
            total = total + c.sadl_weight * bridge
            metrics["sadl_loss"] = bridge.detach()
        return total * batch.get("_loss_weight", 1.0), metrics

    @torch.no_grad()
    def predict_action_chunk(self, batch):
        if self.training or self._goal is None:
            raise ValueError("INTACT Direct requires eval mode and an explicit goal image")
        x = batch[self.camera]
        x = x[:, None] if x.ndim == 4 else x[:, :1]
        goal = self._goal[self.camera].to(x).expand(len(x), -1, -1, -1)
        actions = self.world.get_action(
            dict(pixels=x, goal=goal[:, None], action=batch["past_action"].reshape(len(x), 1, -1)),
            horizon=self.config.chunk_size // self.config.action_block,
        )
        return actions.reshape(len(x), self.config.chunk_size, -1).float()

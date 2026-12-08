"""Prismatic fusion and scalar action tokens from OpenVLA (see SOURCE.json)."""

from pathlib import Path

import timm
import torch
from torch import nn
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from alohamini.learning.resources import local_tokenizer
from alohamini.policies.chunk import ChunkPolicy
from alohamini.policies.lora import LoRALinear


class OpenVLAPolicy(ChunkPolicy):
    name = "openvla"

    def __init__(self, config):
        super().__init__()
        self.config = config
        dtype = getattr(torch, config.dtype)
        self.vision_backbone = nn.ModuleDict()
        for name, model_id, size in zip(
            ("featurizer", "fused_featurizer"),
            config.timm_model_ids,
            config.image_sizes,
            strict=True,
        ):
            tower = timm.create_model(model_id, img_size=size, pretrained=False, num_classes=0)
            self.vision_backbone[name] = tower.to(dtype=dtype)
        vision_dim = sum(tower.embed_dim for tower in self.vision_backbone.values())
        llama = LlamaConfig.from_dict(config.text_config)
        self.language_model = LlamaForCausalLM._from_config(llama, dtype=dtype)
        self.projector = nn.Sequential()
        self.projector.add_module("fc1", nn.Linear(vision_dim, 4 * vision_dim, dtype=dtype))
        self.projector.add_module("act1", nn.GELU())
        self.projector.add_module("fc2", nn.Linear(4 * vision_dim, llama.hidden_size, dtype=dtype))
        self.projector.add_module("act2", nn.GELU())
        self.projector.add_module(
            "fc3", nn.Linear(llama.hidden_size, llama.hidden_size, dtype=dtype)
        )

        # The upstream checkpoint includes the final (unused) vision block and pooling heads.
        for tower in self.vision_backbone.values():
            for unused in (tower.blocks[-1], tower.norm, tower.attn_pool, tower.fc_norm):
                if unused is not None:
                    unused.requires_grad_(False)
            if config.gradient_checkpointing:
                tower.set_grad_checkpointing(True)
        if config.gradient_checkpointing:
            self.language_model.gradient_checkpointing_enable({"use_reentrant": False})
        if config.finetuning_mode == "lora":
            targets = [
                (name, module)
                for name, module in self.named_modules()
                if isinstance(module, nn.Linear)
                and module.weight.requires_grad
                and module is not self.language_model.lm_head
            ]
            self.requires_grad_(False)
            for name, base in targets:
                parent, key = name.rsplit(".", 1)
                layer = LoRALinear(base, config.lora_rank, config.lora_alpha, config.lora_dropout)
                nn.init.normal_(layer.lora_A, std=1 / config.lora_rank)
                setattr(self.get_submodule(parent), key, layer)
        self.reset()

    def _prefix(self, batch):
        patches = []
        for image, tower in zip(
            batch["pixel_values"].chunk(2, dim=1), self.vision_backbone.values(), strict=True
        ):
            tokens = tower.forward_intermediates(
                image.to(tower.patch_embed.proj.weight.dtype),
                indices=[len(tower.blocks) - 2],
                norm=False,
                stop_early=True,
                output_fmt="NLC",
                intermediates_only=True,
            )[0]
            patches.append(tokens)
        image = self.projector(torch.cat(patches, dim=-1))
        text = self.language_model.get_input_embeddings()(batch["input_ids"])
        mask = batch["attention_mask"]
        prefix = torch.cat([text[:, :1], image.to(text.dtype), text[:, 1:]], dim=1)
        mask = torch.cat([mask[:, :1], mask.new_ones(image.shape[:2]), mask[:, 1:]], dim=1)
        if (
            prefix.shape[1] + self.config.action_feature.shape[0] + 1
            > self.language_model.config.max_position_embeddings
        ):
            raise ValueError("OpenVLA image, instruction and actions exceed the Llama context")
        return prefix, mask

    def _bins(self, device):
        return torch.linspace(-1, 1, self.config.n_action_bins, device=device, dtype=torch.float64)

    def encode_actions(self, actions):
        return self.config.action_vocab_size - torch.bucketize(
            actions.double().clamp(-1, 1).contiguous(), self._bins(actions.device), right=True
        )

    def decode_actions(self, ids):
        edges = self._bins(ids.device)
        centers = (edges[1:] + edges[:-1]) / 2
        return centers[(self.config.action_vocab_size - 1 - ids).clamp(0, len(centers) - 1)].float()

    def forward(self, batch):
        prefix, mask = self._prefix(batch)
        action_ids = self.encode_actions(batch["action"][:, 0])
        targets = F.pad(action_ids, (0, 1), value=self.language_model.config.eos_token_id)
        # Right padding stays at the end of each example, also for unequal prompt lengths.
        start = mask.sum(-1)
        steps = torch.arange(targets.shape[1], device=mask.device)
        positions = start[:, None] + steps
        embeds = F.pad(prefix, (0, 0, 0, targets.shape[1]))
        index = positions.unsqueeze(-1).expand(-1, -1, embeds.shape[-1])
        embeds = embeds.scatter(1, index, self.language_model.get_input_embeddings()(targets))
        mask = F.pad(mask, (0, targets.shape[1])).scatter(1, positions, 1)
        states = self.language_model.model(
            inputs_embeds=embeds, attention_mask=mask, use_cache=False
        ).last_hidden_state
        rows = torch.arange(len(start), device=start.device)[:, None]
        logits = self.language_model.lm_head(states[rows, positions - 1])
        loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
        return loss * batch.get("_loss_weight", 1.0), {"action_ce": loss.detach()}

    @torch.no_grad()
    def predict_action_chunk(self, batch):
        prefix, mask = self._prefix(batch)
        lm = self.language_model
        out = lm.model(inputs_embeds=prefix, attention_mask=mask, use_cache=True)
        lengths = mask.sum(-1)
        last = out.last_hidden_state[torch.arange(len(lengths), device=mask.device), lengths - 1]
        ids = []
        stop = self.config.action_vocab_size
        begin = stop - self.config.n_action_bins
        for i in range(self.config.action_feature.shape[0]):
            logits = lm.lm_head(last)
            if self.config.openx_action_order:
                token = logits.argmax(-1)
            else:
                token = logits[:, begin:stop].argmax(-1) + begin
            ids.append(token)
            if i + 1 < self.config.action_feature.shape[0]:
                mask = F.pad(mask, (0, 1), value=1)
                out = lm.model(
                    input_ids=token[:, None],
                    attention_mask=mask,
                    position_ids=(lengths + i)[:, None],
                    past_key_values=out.past_key_values,
                    use_cache=True,
                )
                last = out.last_hidden_state[:, -1]
        return self.decode_actions(torch.stack(ids, dim=-1))[:, None]

    def save_assets(self, path):
        local_tokenizer(self.config.assets_path).save_pretrained(Path(path))

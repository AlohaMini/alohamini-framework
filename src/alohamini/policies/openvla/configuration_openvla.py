"""Architecture and fine-tuning settings for the released fused OpenVLA base."""

import math
from dataclasses import dataclass, field

from alohamini.policies.configuration import PolicyConfig


@dataclass
class OpenVLAConfig(PolicyConfig):
    assets_path: str = ""
    text_config: dict = field(default_factory=dict)
    timm_model_ids: tuple = (
        "vit_large_patch14_reg4_dinov2.lvd142m",
        "vit_so400m_patch14_siglip_224",
    )
    image_sizes: tuple = (224, 224)
    image_mean: tuple = ((0.485, 0.456, 0.406), (0.5, 0.5, 0.5))
    image_std: tuple = ((0.229, 0.224, 0.225), (0.5, 0.5, 0.5))
    n_action_bins: int = 256
    pad_to_multiple_of: int = 64
    dtype: str = "bfloat16"
    chunk_size: int = 1
    n_action_steps: int = 1
    finetuning_mode: str = "lora"
    lora_rank: int = 32
    lora_alpha: float = 16
    lora_dropout: float = 0.0
    openx_action_order: tuple = ()
    image_augmentation: bool = True
    gradient_checkpointing: bool = False
    optimizer_lr: float = 5e-4
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 0.0
    normalization_mapping: dict = field(
        default_factory=lambda: {
            "ACTION": "QUANTILES",
            "STATE": "IDENTITY",
            "VISUAL": "IDENTITY",
        }
    )

    def __post_init__(self):
        super().__post_init__()
        if self.chunk_size != 1 or self.n_action_steps != 1 or len(self.image_features) != 1:
            raise ValueError("Original OpenVLA requires exactly one camera and one action step")
        if (
            not self.assets_path
            or "vocab_size" not in self.text_config
            or self.text_config.get("model_type", "llama") != "llama"
        ):
            raise ValueError("OpenVLA requires local tokenizer assets and Llama architecture")
        if (
            len(self.timm_model_ids) != 2
            or len(self.image_sizes) != 2
            or (self.image_sizes[0] != self.image_sizes[1] or self.image_sizes[0] < 1)
        ):
            raise ValueError(
                "OpenVLA requires two patch-aligned vision towers of the same input size"
            )
        for value in (self.image_mean, self.image_std):
            if len(value) != 2 or any(
                len(channels) != 3 or not all(math.isfinite(x) for x in channels)
                for channels in value
            ):
                raise ValueError("OpenVLA requires two sets of RGB normalization statistics")
        if any(x <= 0 for channels in self.image_std for x in channels):
            raise ValueError("OpenVLA image standard deviations must be positive")
        if self.finetuning_mode not in {"lora", "full"} or not 0 <= self.lora_dropout < 1:
            raise ValueError("Invalid OpenVLA fine-tuning mode or LoRA dropout")
        if not 2 <= self.n_action_bins < self.action_vocab_size or self.pad_to_multiple_of < 0:
            raise ValueError("OpenVLA action bins must fit the unpadded Llama vocabulary")
        if self.openx_action_order and (
            not isinstance(self.openx_action_order, (list, tuple))
            or len(self.openx_action_order) != 7
            or any(not isinstance(k, str) or not k.strip() for k in self.openx_action_order)
            or len(set(self.openx_action_order)) != 7
            or self.action_feature.shape != (7,)
        ):
            raise ValueError("OXE requires seven explicit distinct XYZ/RPY/gripper action names")
        if self.normalization_mapping.get("ACTION") != "QUANTILES":
            raise ValueError("OpenVLA action tokenization requires quantile normalization")

    @property
    def action_vocab_size(self):
        return self.text_config["vocab_size"] - self.pad_to_multiple_of

from dataclasses import dataclass, field
from math import isfinite

from alohamini.policies.configuration import PolicyConfig


@dataclass
class IntactConfig(PolicyConfig):
    num_frames: int = 8
    action_block: int = 5
    history_size: int = 3
    chunk_size: int = 25
    n_action_steps: int = 5
    embed_dim: int = 192
    encoder_depth: int = 12
    encoder_heads: int = 3
    encoder_mlp_dim: int = 768
    patch_size: int = 14
    predictor_depth: int = 6
    predictor_heads: int = 16
    predictor_head_dim: int = 64
    predictor_mlp_dim: int = 2048
    projector_hidden_dim: int = 2048
    actor_hidden_dim: int = 1024
    actor_depth: int = 3
    dropout: float = 0.1
    local_weight: float = 0.1
    goal_weight: float = 0.05
    sigreg_weight: float = 0.02
    sadl_weight: float = 0.0
    sigreg_knots: int = 17
    sigreg_projections: int = 1024
    gradient_checkpointing: bool = False
    optimizer_lr: float = 5e-4
    optimizer_betas: tuple = (0.9, 0.999)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-3
    optimizer_grad_clip_norm: float = 1.0
    normalization_mapping: dict = field(
        default_factory=lambda: {
            "VISUAL": "MEAN_STD",
            "ACTION": "MEAN_STD",
            "STATE": "MEAN_STD",
        }
    )

    def __post_init__(self):
        super().__post_init__()
        if not isfinite(self.sadl_weight) or self.sadl_weight < 0:
            raise ValueError("sadl_weight must be finite and nonnegative")
        if len(self.image_features) != 1:
            raise ValueError("INTACT requires one RGB camera")
        _, h, w = next(iter(self.image_features.values())).shape
        if self.patch_size < 1 or h != w or h % self.patch_size:
            raise ValueError("INTACT needs square images divisible by patch_size")
        if self.history_size < 2 or self.num_frames <= self.history_size:
            raise ValueError("INTACT requires num_frames > history_size >= 2")
        if self.action_block < 1 or not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError("Invalid INTACT action block or execution length")
        if self.chunk_size % self.action_block:
            raise ValueError("INTACT chunk_size must be a multiple of action_block")
        if self.normalization_mapping.get("ACTION") != "MEAN_STD":
            raise ValueError("INTACT requires z-score action normalization")
        if any(
            not isfinite(w) or w < 0
            for w in (self.local_weight, self.goal_weight, self.sigreg_weight)
        ):
            raise ValueError("INTACT loss weights must be nonnegative and finite")

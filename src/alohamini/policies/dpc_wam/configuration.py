from dataclasses import dataclass, field
from math import isfinite

from alohamini.policies.configuration import PolicyConfig

VIEWS = ("primary", "wrist", "aux")


@dataclass
class DPCConfig(PolicyConfig):
    assets_path: str = ""
    camera_layout: dict = field(default_factory=dict)
    u80_layout: dict = field(default_factory=dict)
    chunk_size: int = 32
    n_action_steps: int = 16
    num_inference_steps: int = 10
    use_fa4: bool = False
    gradient_checkpointing: bool = False
    target_decay: float = 0.99999
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0
    normalization_mapping: dict = field(
        default_factory=lambda: dict(VISUAL="IDENTITY", STATE="QUANTILES", ACTION="QUANTILES")
    )
    normalization_clip: dict = field(
        default_factory=lambda: {"action": [-3, 3], "observation.state": [-3, 3]}
    )

    def __post_init__(self):
        super().__post_init__()
        if not 1 <= self.n_action_steps <= self.chunk_size <= 64 or self.num_inference_steps < 1:
            raise ValueError(
                "Require 1 <= n_action_steps <= chunk_size <= 64 and positive denoising steps"
            )
        if not isfinite(self.target_decay) or not 0 <= self.target_decay < 1:
            raise ValueError("target_decay must be in [0,1)")
        names = set(k.removeprefix("observation.images.") for k in self.image_features)
        if not self.camera_layout:
            defaults = dict(primary="forward", wrist="wrist_left", aux="wrist_right")
            self.camera_layout = {s: c for s, c in defaults.items() if c in names}
        if (
            set(self.camera_layout) - set(VIEWS)
            or "primary" not in self.camera_layout
            or len(set(self.camera_layout.values())) != len(self.camera_layout)
            or set(self.camera_layout.values()) != names
        ):
            raise ValueError(
                "DPC camera_layout must assign each selected camera once, including primary"
            )
        for key, feature in (
            ("action", self.action_feature),
            ("observation.state", self.robot_state_feature),
        ):
            slots = self.u80_layout.get(key, {}).get("slots", [])
            if (
                feature is None
                or not slots
                or len(slots) != feature.shape[0]
                or len({s for s in slots if s is not None}) != sum(s is not None for s in slots)
                or any(
                    (s is None and key == "action")
                    or (s is not None and (type(s) is not int or not 0 <= s < 80))
                    for s in slots
                )
            ):
                raise ValueError(f"DPC requires a named U80 layout for {key}")

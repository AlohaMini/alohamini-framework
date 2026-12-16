"""Released JAM geometry and the selected recorded-action contract."""

from dataclasses import dataclass, field

from alohamini.policies.configuration import PolicyConfig


@dataclass
class JAMConfig(PolicyConfig):
    assets_path: str = ""
    recipe: dict = field(default_factory=dict)
    action_protocol: str = "recorded"
    action_order: list = field(default_factory=list)
    pose_state_order: list = field(default_factory=list)
    camera_keys: list = field(default_factory=list)
    history_frames: int = 12
    observation_stride: int = 2
    fps: float = 30.0
    chunk_size: int = 8
    n_action_steps: int = 8
    optimizer_lr: float = 1e-4
    optimizer_lr_backbone: float = 5e-5
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0
    normalization_mapping: dict = field(
        default_factory=lambda: dict(VISUAL="IDENTITY", STATE="IDENTITY", ACTION="MIN_MAX")
    )

    def __post_init__(self):
        super().__post_init__()
        if self.action_protocol not in {"recorded", "libero", "robotwin"}:
            raise ValueError("Unsupported JAM action_protocol")
        if self.action_protocol != "recorded":
            dim = 7 if self.action_protocol == "libero" else 16
            if (
                len(self.action_order) != dim
                or len(set(self.action_order)) != dim
                or self.action_feature.shape != (dim,)
            ):
                raise ValueError("Benchmark actions require an explicit ordered field contract")
            self.normalization_mapping["ACTION"] = "IDENTITY"
        if (
            self.fps <= 0
            or min(self.history_frames, self.observation_stride) < 1
            or not 0 < self.n_action_steps <= self.chunk_size
            or self.chunk_size % self.observation_stride
        ):
            raise ValueError("Invalid JAM physical-time window")
        if (
            set(self.camera_keys) != set(self.image_features)
            or len(self.camera_keys) != self.recipe["aggregator"]["max_num_views"]
        ):
            raise ValueError("Select the release camera roles in order using --cameras")

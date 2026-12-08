from dataclasses import dataclass, field

from alohamini.policies.fastwam.configuration_fastwam import FastWAMConfig


@dataclass
class JustActionConfig(FastWAMConfig):
    n_action_steps: int = 10
    readout_layer: int = 18
    future_offsets: list = field(default_factory=lambda: [1, 2])
    projector_width: int = 1536
    projector_heads: int = 24
    projector_layers: int = 2
    foresight_weight: float = 0.6

    def __post_init__(self):
        super().__post_init__()
        latent_frames = 1 + (self.num_video_frames - 1) // self.action_video_freq_ratio // 4
        if not self.future_offsets or any(
            type(o) is not int or not 1 <= o < latent_frames for o in self.future_offsets
        ):
            raise ValueError("Future offsets must index encoded future frames")
        if (
            not 1 <= self.readout_layer <= self.video_dit_config["num_layers"]
            or self.foresight_weight <= 0
        ):
            raise ValueError("Invalid foresight readout depth or loss weight")

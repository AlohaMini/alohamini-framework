"""Q-Planning's released LIBERO critic and planning parameters."""

from dataclasses import dataclass


@dataclass
class QFunctionConfig:
    dino_model_name: str
    text_encoder_model: str
    camera_keys: list[str]
    h: int = 32
    dim_model: int = 1024
    n_heads: int = 16
    dim_feedforward: int = 4096
    n_decoder_layers: int = 18
    image_resize_h: int = 224
    image_resize_w: int = 224
    freeze_backbone: bool = False
    use_text_conditioning: bool = True
    dropout: float = 0.1
    pre_norm: bool = True
    feedforward_activation: str = "gelu"
    pool: str = "cls"
    v_min: float = -0.01
    v_max: float = 1.01
    num_bins: int = 101
    hl_gauss_sigma: float = 0.0075
    gamma: float = 0.99
    target_tau: float = 0.005

    def __post_init__(self):
        if (
            not self.camera_keys
            or len(set(self.camera_keys)) != len(self.camera_keys)
            or min(self.h, self.n_decoder_layers) < 1
        ):
            raise ValueError("Q-Planning needs distinct ordered cameras and positive horizon/depth")
        if (
            self.num_bins < 2
            or not self.v_min < self.v_max
            or self.hl_gauss_sigma <= 0
            or not 0 <= self.gamma <= 1
            or not 0 < self.target_tau <= 1
        ):
            raise ValueError("Invalid categorical TD or target network parameters")


def add_planner_options(parser):
    parser.add_argument(
        "--qplanner.path", dest="qplanner_path", help="Q-Planning critic checkpoint"
    )
    for name, kind in (
        ("count", int),
        ("elites", int),
        ("temperature", float),
        ("denoise_steps", int),
    ):
        parser.add_argument(f"--qplanner.{name}", dest=f"qplanner_{name}", type=kind)


def pop_planner_options(options):
    settings = {}
    for name in ("count", "elites", "temperature", "denoise_steps"):
        value = options.pop(f"qplanner_{name}", None)
        if value is not None:
            settings[name] = value
    if settings and not options.get("qplanner_path"):
        raise ValueError("Planner sampling options require --qplanner.path")
    return settings


def coordinate_system(info):
    metadata = info.get("robot_metadata") or {}
    motors = metadata.get("motors") or {}
    return dict(
        action_units=info.get("action_units"),
        robot_model=metadata.get("robot_model"),
        motor_normalization={name: value.get("normalization") for name, value in motors.items()},
    )

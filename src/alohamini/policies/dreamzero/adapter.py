"""DreamZero AgiBot 14B data protocol and local checkpoint loading."""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from alohamini.learning.resources import tokenizer_check, training_weights
from alohamini.policies.chunk import ChunkAlgorithm
from alohamini.policies.configuration import PolicyConfig


@dataclass
class DreamZeroConfig(PolicyConfig):
    dtype: str = "bfloat16"
    assets_path: str = ""
    dit: dict = field(default_factory=dict)
    camera_keys: list[str] = field(default_factory=list)
    chunk_size: int = 48
    n_action_steps: int = 48
    denoising_steps: int = 16
    normalization_mapping: dict = field(
        default_factory=lambda: dict(VISUAL="IDENTITY", ACTION="MIN_MAX", STATE="MIN_MAX")
    )
    optimizer_lr: float = 1e-5
    optimizer_weight_decay: float = 1e-5
    optimizer_grad_clip_norm: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if (
            self.dit.get("model_type") != "i2v"
            or self.chunk_size != self.dit["num_action_per_block"]
            or self.chunk_size % (self.dit["num_frame_per_block"] * 4)
        ):
            raise ValueError("DreamZero requires one complete released video/action block")
        if not 0 < self.n_action_steps <= self.chunk_size or self.denoising_steps < 1:
            raise ValueError("Invalid deployment horizon or denoising steps")
        if len(self.camera_keys) != 3 or set(self.camera_keys) != set(self.image_features):
            raise ValueError("Select the head, left wrist and right wrist cameras in that order")
        if (
            self.action_feature.shape[0] > self.dit.get("action_dim", 32)
            or "observation.state" not in self.input_features
            or self.input_features["observation.state"].shape[0] > self.dit.get("max_state_dim", 64)
        ):
            raise ValueError("State or action exceeds the pretrained slot geometry")


class DreamZeroAlgorithm(ChunkAlgorithm):
    action_field_mode = "mask"

    config_class = DreamZeroConfig
    loss_terms = ("video", "action")
    asset_fields = ("assets_path",)
    fsdp_classes = ("CausalWanAttentionBlock",)
    supports_field_transforms = True

    @staticmethod
    def apply_preset(settings):
        cfg = deepcopy(settings)
        cfg.setdefault("batch_size", 1)
        cfg.setdefault("mixed_precision", "bfloat16")
        cfg.setdefault("image_size", [176, 320])
        cfg.setdefault("state", "auto")
        cfg["paper_preset"] = dict(
            name="dreamzero-agibot-recorded",
            revision="ab790c198fbce33503358efbbd4187ce9a89adf3",
            source="https://github.com/dreamzero0/dreamzero",
            data=dict(
                views=["head", "left wrist", "right wrist"],
                video="RGB grid, [-1,1], 9 frames per block",
                action="48 recorded controls and current state; training-split limits",
                language="recorded instruction, local UMT5",
            ),
            overrides=deepcopy(
                settings.get("paper_preset", {}).get(
                    "overrides", {k: v for k, v in settings.items() if k != "paper_preset"}
                )
            ),
        )
        return cfg

    @staticmethod
    def options(settings, device):
        cfg = deepcopy(settings.get("model", {}))
        if settings.get("resume") or "dit" in cfg:
            return cfg
        root = Path(settings["pretrained_path"])
        head = json.loads((root / "config.json").read_text())["action_head_cfg"]["config"]
        cfg["dit"] = {k: v for k, v in head["diffusion_model_cfg"].items() if not k.startswith("_")}
        cfg.setdefault("chunk_size", head["action_horizon"])
        cfg.setdefault("n_action_steps", cfg["chunk_size"])
        return cfg

    @staticmethod
    def prepare_options(opts, samples):
        opts["camera_keys"] = ["observation.images." + name for name in samples.cameras]

    @staticmethod
    def sample_spec(options, *, cameras=()):
        h = options.get("chunk_size", 48)
        n = options.get("dit", {}).get("num_frame_per_block", 2) * 4
        if h % n:
            raise ValueError("Action horizon must cover integer intervals between video frames")
        windows = {"observation.images." + k: list(range(0, h + 1, h // n)) for k in cameras}
        windows["action"] = list(range(h))
        return dict(delta_indices=windows, include_task=True, drop_n_last_frames=h)

    @staticmethod
    def inference_spec(options, *, cameras=()):
        return dict(delta_indices={"action": list(range(options["chunk_size"]))}, include_task=True)

    evaluation_sample_spec = inference_spec

    def training_asset_checks(self, settings, options):
        yield tokenizer_check("umt5.tokenizer", options["assets_path"])

    def build(self, options, stats=None):
        import torch
        from accelerate import init_empty_weights

        from .modeling import DreamZeroPolicy

        config = self.config_class(**deepcopy(options))
        # Pretrained parameters are immediately filled by the platform's strict loader.
        # Keep initialized buffers (including rotary frequencies) on the CPU.
        with init_empty_weights(include_buffers=False):
            model = DreamZeroPolicy(config)
        dtype = getattr(torch, config.dtype)
        materialized = {}
        for module in model.modules():
            for name, param in list(module.named_parameters(recurse=False, remove_duplicate=False)):
                if id(param) not in materialized:
                    materialized[id(param)] = torch.nn.Parameter(
                        torch.empty_like(param, device="cpu", dtype=dtype),
                        requires_grad=param.requires_grad,
                    )
                setattr(module, name, materialized[id(param)])
        return model

    def initialize(self, model, settings):
        from alohamini.learning.weights import load_weights

        load_weights(model, training_weights(self, settings, model), prefix="action_head.")
        # The new data defines different motor coordinates, even for equal-width arms.
        model.reset_motor_heads()

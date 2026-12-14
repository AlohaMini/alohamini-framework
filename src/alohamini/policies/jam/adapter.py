"""JAM data, pretrained resources, optimization and checkpoint integration."""

import json
from copy import deepcopy
from pathlib import Path

from alohamini.learning.resources import file_check, json_check, tokenizer_check, training_weights
from alohamini.policies.chunk import ChunkAlgorithm

from .configuration_jam import JAMConfig


class JAMAlgorithm(ChunkAlgorithm):
    action_field_mode = "compact"

    @staticmethod
    def select_action_field_mode(options):
        return "compact" if options.get("action_protocol", "recorded") == "recorded" else "native"

    config_class = JAMConfig
    asset_fields = ("assets_path",)
    visual_backbone_modules = ("model.vision_backbone",)
    fsdp_classes = ("StateCausalBlock", "DINOv3ViTLayer")
    loss_terms = (
        "action",
        "world_transition",
        "policy_transition",
        "motion_alignment",
        "state_visreg",
        "difference_visreg",
    )

    @staticmethod
    def validate_remote_config(config):
        if config.get("action_protocol") == "robotwin":
            raise ValueError("The RoboTwin pose head requires sequential issued commands")

    @staticmethod
    def apply_preset(settings):
        cfg = deepcopy(settings)
        if cfg.get("paper_preset"):
            return cfg
        base = Path(cfg.get("pretrained_path") or ".") / "config.json"
        robotwin = base.is_file() and json.loads(base.read_text()).get("benchmark") == "robotwin"
        cfg.setdefault("batch_size", 8 if robotwin else 16)
        if not cfg.get("num_epochs"):
            cfg.setdefault("steps", 200000 if robotwin else 16000)
        cfg.setdefault("image_size", [224, 224])
        if robotwin:
            cfg.setdefault("image_resize_mode", "pad")
        cfg.setdefault("mixed_precision", "bfloat16")
        cfg.setdefault(
            "state", "auto" if cfg.get("model", {}).get("action_protocol") == "robotwin" else "none"
        )
        cfg.setdefault("seed", 42)
        cfg.setdefault("optimizer", {}).setdefault(
            "lr_backbone", cfg.get("model", {}).get("optimizer_lr_backbone", 5e-5)
        )
        cfg.setdefault(
            "scheduler",
            {
                "type": "cosine",
                "warmup_steps": 500,
                "decay_steps": 200000 if robotwin else 16000,
                "decay_lr": 1e-6,
            },
        )
        cfg["ema"] = {"enable": True, "decay": 0.999, **(cfg.get("ema") or {})}
        cfg["paper_preset"] = dict(
            name="jam-jepa",
            revision="51ba68d11edb48f40a08577c36f744f8428e9742",
            source="https://github.com/Mengmouxu/JAM",
            reference="configs/robotwin.yaml" if robotwin else "configs/libero.yaml",
            images="Ordered RGB views; ImageNet normalization",
            language="frozen SigLIP tokens",
            time="causal history; video and command endpoints in seconds",
            action="Named recorded coordinates, training-split limits; explicit benchmark order",
            overrides=deepcopy(settings),
        )
        return cfg

    @staticmethod
    def options(settings, device):
        options = deepcopy(settings.get("model", {}))
        if settings.get("resume"):
            return options
        root = Path(options.get("assets_path") or settings.get("pretrained_path") or ".").resolve()
        raw = json.loads((root / "config.json").read_text()) if not options.get("recipe") else {}
        recipe = options.setdefault("recipe", raw.get("training_recipe"))
        if not recipe:
            raise ValueError("JAM requires the official local config.json and backbones")
        options["assets_path"] = str(root)
        options.setdefault("chunk_size", recipe["action_head"]["action_chunk_size"])
        options.setdefault("n_action_steps", options["chunk_size"])
        options.setdefault("history_frames", recipe["train"]["context_length"])
        source = recipe["data"]["sources"][0]
        ratio = round(source.get("action_fps", source["native_fps"]) / source["native_fps"])
        options.setdefault("observation_stride", source["sample_stride"] * ratio)
        return options

    @staticmethod
    def prepare_options(options, samples):
        options["camera_keys"] = ["observation.images." + k for k in samples.cameras]
        options["fps"] = samples.info["fps"]
        protocol = options.get("action_protocol", "recorded")
        if protocol != "recorded":
            if protocol != options["recipe"]["data"]["adapter"]:
                raise ValueError("JAM benchmark protocol must match the pretrained checkpoint")
            feats = getattr(samples, "model_features", samples.info["features"])
            if feats["action"].get("names") != options.get("action_order"):
                raise ValueError("JAM action_order must match dataset action names")
            if protocol == "robotwin" and (
                not options.get("pose_state_order")
                or getattr(samples.selection, "feature", {}).get("names")
                != options["pose_state_order"]
                or len(options["pose_state_order"]) != 16
            ):
                raise ValueError("RoboTwin requires observed left/right XYZ,wxyz,gripper")

    @staticmethod
    def live_history_spec(options, *, cameras=()):
        start = -(options["history_frames"] - 1) * options["observation_stride"]
        return {
            "observation.images." + c: list(range(start, 1, options["observation_stride"]))
            for c in cameras
        }

    def inference_spec(self, options, *, cameras=()):
        windows = self.live_history_spec(options, cameras=cameras)
        windows["action"] = list(range(options["chunk_size"]))
        if options.get("action_protocol") == "robotwin":
            windows["past_action"] = [-1]
        return dict(include_task=True, delta_indices=windows)

    evaluation_sample_spec = inference_spec

    def sample_spec(self, options, *, cameras=()):
        stride, horizon = options.get("observation_stride", 2), options["chunk_size"]
        start = -(options.get("history_frames", 12) - 1) * stride
        offsets = list(range(start, horizon + 1, stride))
        windows = {"observation.images." + c: offsets for c in cameras}
        windows["action"] = list(range(horizon))
        windows["past_action"] = list(range(start - 1, 0))
        if options.get("action_protocol") == "robotwin":
            windows["observation.state"] = offsets
        return dict(include_task=True, delta_indices=windows, drop_n_last_frames=horizon)

    def training_weight_sources(self, settings, options):
        return {
            "policy": file_check(
                "policy", Path(settings["pretrained_path"]) / "model.ckpt", kind="weights"
            )
        }

    def training_asset_checks(self, settings, options):
        root = Path(options["assets_path"]) / "backbones"
        yield json_check("vision.config", root / "dinov3/config.json")
        yield json_check("text.config", root / "siglip/config.json")
        yield tokenizer_check("text.tokenizer", root / "siglip")

    @staticmethod
    def processor(model, stats, device):
        from .processor import JAMProcessor

        return JAMProcessor(model.config, stats, device)

    def build(self, options, stats=None):
        from .modeling_jam import JAMPolicy

        return JAMPolicy(JAMConfig(**deepcopy(options)))

    def initialize(self, model, settings):
        model.import_release(training_weights(self, settings, model))

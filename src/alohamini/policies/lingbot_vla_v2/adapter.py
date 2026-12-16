"""Native LingBot registry, dataset protocol, initialization and checkpoints."""

import json
from copy import deepcopy
from dataclasses import fields
from pathlib import Path

import numpy as np

from alohamini.datasets.statistics import ExactQuantileStats
from alohamini.learning.metrics import MetricSpec, loss_count
from alohamini.policies.chunk import ChunkAlgorithm, local_assets, local_bpe_assets

from .configuration import CAMERA_ALIASES, LingBotConfig, camera_aliases, resolve_camera_mapping
from .semantic import JOINTS, configure, relative_actions, validate_layout


def _image_names(features):
    return [
        key.removeprefix("observation.images.")
        for key in features
        if key.startswith("observation.images.")
    ]


def _configure_cameras(cfg):
    model = cfg.setdefault("model", {})
    selected = cfg.get("cameras")
    if "input_features" in model and not model.get("camera_slots"):
        # Fine-tuning an older native checkpoint preserves its compact layout.
        saved = _image_names(model["input_features"])
        if not saved:
            raise ValueError("LingBot checkpoint has no visual inputs")
        cfg["cameras"] = saved if selected is None else selected
        return saved[0]

    slots = model.get("camera_slots")
    if slots is None:
        features = {}
        if source := cfg.get("pretrained_path"):
            base = Path(source).expanduser() / "config.json"
            if base.is_file():
                features = json.loads(base.read_text()).get("input_features", {})
        slots = _image_names(features)
        slots = slots or [group[1] for group in CAMERA_ALIASES]
    mapping = model.get("camera_mapping", {})
    if selected is None and cfg.get("dataset"):
        from alohamini.datasets.tools import dataset_info

        info = dataset_info(cfg["dataset"])
        available = (
            info.get("cameras")
            or info.get("robot_metadata", {}).get("cameras")
            or _image_names(info["features"])
        )
    elif selected is None:
        available = [mapping.get(slot, camera_aliases(slot)[0]) for slot in slots]
    else:
        available = selected
    mapping = resolve_camera_mapping(slots, available, mapping)
    if selected is not None and set(mapping.values()) != set(selected):
        raise ValueError("Map every selected LingBot camera to a slot with --policy.camera_mapping")
    model.update(camera_slots=slots, camera_mapping=mapping)
    cfg["cameras"] = list(mapping.values()) if selected is None else list(selected)
    return mapping.get(slots[0])


class LingBotAlgorithm(ChunkAlgorithm):
    action_field_mode = "mask"

    @staticmethod
    def bind_action_fields(model, processor, fields):
        from alohamini.learning.action_fields import mask_flow_inputs

        layout = model.config.layout
        if tuple(layout["names"]) != fields.names:
            raise ValueError("LingBot action field order does not match semantic slots")
        slots = layout["slots"]
        active = [slots[i] for i in fields.active if slots[i] is not None]
        if not active:
            raise ValueError("LingBot requires an active action slot")
        mask_flow_inputs(
            model.model.action_in_proj, [slots[i] for i in fields.fixed if slots[i] is not None]
        )
        processor.action_slots = active
        model.config.active_action_slots = active

    training_parameter_fields = {"nheads": "action_num_attention_heads"}
    visual_backbone_modules = ("model.qwenvl.model.visual",)

    tokenizer_fields = ("text_tokenizer_path",)
    single_weight_file = True
    asset_fields = ("tokenizer_path", "text_tokenizer_path", "image_processor_path", "teacher_root")
    config_class = LingBotConfig
    # Dual-stream attention directly calls decoder projections; wrapping decoder
    # parents does not gather them. These leaf module forwards are actually invoked.
    fsdp_classes = (
        "Qwen3VLVisionBlock",
        "Qwen3VLTextMLP",
        "Qwen2MLP",
        "Qwen2FusedExperts",
        "Qwen2RMSNorm",
        "FixQwen2RMSNorm",
        "AdaRMSNorm",
    )

    def apply_preset(self, settings):
        cfg = deepcopy(settings)
        if cfg.get("resume") and "paper_preset" in cfg:
            return cfg
        cfg.setdefault("state", "auto")
        teacher = _configure_cameras(cfg)
        cfg.setdefault("image_size", [256, 256])
        cfg.setdefault("mixed_precision", "bfloat16")
        cfg.setdefault("return_uint8", True)
        cfg.setdefault("ema", {"enable": False})
        cfg["paper_preset"] = dict(
            name="lingbot-vla-v2-alohamini-v1",
            source="https://github.com/Robbyant/lingbot-vla-v2",
            revision="be969b8fd117fb70550c5d4bf4bc328211b5b1b6",
            protocol={
                "images": "global,left wrist,right wrist; 256x256; Qwen3-VL 65536 pixels",
                "language": "Qwen chat user turn, 72 tokens",
                "time": "50 actions, current/future teacher frames",
                "actions": (
                    "joint position relative to current state; absolute gripp"
                    "ers and base velocities"
                ),
                "normalization": (
                    "train split mean/std after relative conversion, before 55D packing"
                ),
                "slots": [list(x) for x in JOINTS],
            },
            adaptations={
                "optimizer": "platform AdamW with official MoE expert LR multiplier; not Muon",
                "lift": cfg.get("model", {}).get("lift_mode", "hold"),
                "camera_order": list(cfg["model"].get("camera_slots") or cfg["cameras"]),
                "camera_mapping": deepcopy(cfg["model"].get("camera_mapping", {})),
                "teacher_camera": teacher,
            },
            overrides=deepcopy(
                settings.get("paper_preset", {}).get(
                    "overrides", {k: v for k, v in settings.items() if k != "paper_preset"}
                )
            ),
        )
        return cfg

    def options(self, settings, device):
        result = deepcopy(settings.get("model", {}))
        if settings.get("resume"):
            return result
        source = Path(settings.get("pretrained_path") or result.get("assets_path", "")).expanduser()
        if (source / "policy.json").is_file():
            return result
        if not (source / "config.json").is_file():
            raise FileNotFoundError(
                "LingBot --policy.path must contain the released LeRobot "
                "base config.json and model.safetensors"
            )
        base = json.loads((source / "config.json").read_text())
        allowed = {f.name for f in fields(LingBotConfig)} - {
            "input_features",
            "output_features",
            "state_slots",
            "action_slots",
            "relative_exclude_joints",
            "action_feature_names",
            "layout",
            "canonical_joints",
            "dtype",
            "use_relative_actions",
        }
        result = {**{k: v for k, v in base.items() if k in allowed}, **result}
        configured = Path(result.get("tokenizer_path", "")).expanduser()
        backbone = configured if (configured / "config.json").is_file() else source / configured
        if not (backbone / "config.json").is_file():
            backbone = source / "assets"
        result["tokenizer_path"] = str(local_assets(backbone))
        text = result.get("text_tokenizer_path") or (
            source / "chat_template_tokenizer"
            if (source / "chat_template_tokenizer").is_dir()
            else backbone
        )
        image = result.get("image_processor_path") or (
            source / "image_processor" if (source / "image_processor").is_dir() else backbone
        )
        result["text_tokenizer_path"] = str(local_bpe_assets(text))
        result["image_processor_path"] = str(local_assets(image))
        result["canonical_joints"] = dict(JOINTS)
        result.setdefault("use_relative_actions", True)
        if result.get("align_params"):
            root = Path(result.get("teacher_root") or source).expanduser().resolve()
            result["teacher_root"] = str(root)
            for section, key, relative in (
                ("depth", "moge_path", "moge/model.pt"),
                ("depth", "morgbd_path", "depth/model.pt"),
                ("video", "ckpt_path", "dino_video/teacher_step_10000.pth"),
                ("video", "config_path", "dino_video/config.yaml"),
            ):
                if section in result["align_params"]:
                    path = root / relative
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    result["align_params"][section][key] = str(path)
        return result

    prepare_options = staticmethod(configure)

    def sample_spec(self, options, *, cameras=()):
        chunk = options.get("chunk_size", 50)
        delta = {"action": list(range(chunk))}
        if options.get("align_params"):
            if slots := options.get("camera_slots"):
                mapping = resolve_camera_mapping(slots, cameras, options.get("camera_mapping", {}))
                if slots[0] not in mapping:
                    raise ValueError(
                        "LingBot teacher supervision requires a real camera in the first slot"
                    )
            delta.update({f"observation.images.{c}": [0, chunk - 1] for c in cameras})
        return dict(delta_indices=delta, include_task=True, exclude_fixed_state=False)

    def inference_spec(self, options, *, cameras=()):
        return dict(
            delta_indices={"action": list(range(options.get("chunk_size", 50)))},
            include_task=True,
            exclude_fixed_state=False,
        )

    evaluation_sample_spec = inference_spec

    def statistics(self, samples, options=None):
        stats = samples.statistics(keys=("observation.state",))
        tracker = ExactQuantileStats()
        for i, row in enumerate(samples.sample_indices):
            state = samples.selection.frame(samples.rows[row])
            entry = samples.action_metadata(i)
            values = relative_actions(state, entry["action"].numpy(), options["layout"])
            tracker.update(values[~entry["action_is_pad"].numpy()])
        stats["action"] = {k: v.tolist() for k, v in tracker.get_statistics().items()}
        return stats

    def validate_statistics(self, stats, expected, names, *, manifest=None):
        for key in ("observation.state", "action"):
            for field in ("mean", "std"):
                value = np.asarray(stats[key][field])
                if (
                    value.shape != (18,)
                    or not np.isfinite(value).all()
                    or (field == "std" and (value < 0).any())
                ):
                    raise ValueError("Invalid LingBot named-coordinate statistics")
        if manifest and manifest.get("config", {}).get("layout"):
            layout = manifest["config"]["layout"]
            validate_layout(layout)
            if layout["names"] != list(names):
                raise ValueError("LingBot checkpoint field names differ")

    @staticmethod
    def loss_counts(batch):
        return {
            "_loss_weight": int((~batch["action_is_pad"]).sum()),
            "_aux_loss_weight": len(batch["action"]),
        }

    def metric_specs(self, config):
        slots = getattr(config, "active_action_slots", config.layout["slots"])
        specs = [
            MetricSpec(
                "flow_loss",
                "flow_loss",
                "valid_actions",
                loss_count("_loss_weight", sum(s is not None for s in slots)),
                console="flow",
            )
        ]
        names = ["seq_wise_loss", "router_z_loss"]
        if config.align_params:
            names += ["depth_loss"]
            if config.align_params["depth"].get("use_future_depth"):
                names += ["future_depth_loss"]
            if config.align_params.get("use_future_video"):
                names += ["future_video_loss"]
                if config.align_params.get("video", {}).get("use_current_patch_loss"):
                    names += ["current_video_loss"]
        return specs + [MetricSpec(n, n, "samples", loss_count("_aux_loss_weight")) for n in names]

    def build(self, options, stats=None):
        from .modeling import LingBotPolicy

        return LingBotPolicy(self.config_class(**deepcopy(options)))

    def processor(self, model, stats, device):
        from .processor import LingBotProcessor

        return LingBotProcessor(model.config, stats, device)

    def initialize(self, model, settings):
        from safetensors.torch import load_model

        from alohamini.learning.resources import training_weights

        load_model(model, training_weights(self, settings, model).single_file(), strict=True)

    def training_asset_checks(self, settings, options):
        from transformers import AutoConfig, AutoImageProcessor

        from alohamini.learning.resources import ResourceCheck, file_check

        yield from super().training_asset_checks(settings, options)
        yield ResourceCheck(
            "tokenizer_path",
            "config",
            options["tokenizer_path"],
            lambda path: AutoConfig.from_pretrained(path, local_files_only=True),
        )
        yield ResourceCheck(
            "image_processor_path",
            "processor",
            options["image_processor_path"],
            lambda path: AutoImageProcessor.from_pretrained(
                path, local_files_only=True, trust_remote_code=False
            ),
        )
        for section, keys in (
            ("depth", ("moge_path", "morgbd_path")),
            ("video", ("ckpt_path", "config_path")),
        ):
            configured = options.get("align_params", {}).get(section)
            if configured:
                for key in keys:
                    yield file_check(f"teacher.{section}.{key}", configured.get(key))

    def checkpoint_options(self, path, options, device, n_action_steps, temporal_ensemble_coeff):
        result = deepcopy(options)
        if temporal_ensemble_coeff not in ("checkpoint", None):
            raise ValueError("LingBot does not use ACT temporal ensembling")
        result["tokenizer_path"] = str(path / "assets")
        result["text_tokenizer_path"] = result["image_processor_path"] = result["tokenizer_path"]
        if n_action_steps is not None:
            result["n_action_steps"] = n_action_steps
        return result

    def save(self, path, model, manifest, model_state=None):
        from alohamini.learning.checkpoint import save_weights

        model.save_assets(path / "assets")
        manifest["config"]["tokenizer_path"] = "assets"
        manifest["config"]["text_tokenizer_path"] = "assets"
        manifest["config"]["image_processor_path"] = "assets"
        manifest.setdefault("field_transforms", []).append(
            dict(operation="lingbot_slots", layout=deepcopy(model.config.layout))
        )
        save_weights(path / "model.safetensors", model, model_state)

"""OpenVLA with platform datasets, training, resource resolution and checkpoints."""

import json
from copy import deepcopy
from pathlib import Path

from alohamini.learning.processor import quantile_statistics
from alohamini.policies.chunk import ChunkAlgorithm, local_assets

from .configuration_openvla import OpenVLAConfig
from .preset import apply_preset


class OpenVLAAlgorithm(ChunkAlgorithm):
    action_field_mode = "compact"

    @staticmethod
    def select_action_field_mode(options):
        # The native token sequence has one token per field. OXE has a fixed seven-token order.
        return "native" if options.get("openx_action_order") else "compact"

    config_class = OpenVLAConfig
    visual_backbone_modules = ("vision_backbone",)
    fsdp_classes = ("Block", "LlamaDecoderLayer", "Embedding")
    asset_fields = tokenizer_fields = ("assets_path",)
    supports_field_transforms = True
    loss_terms = ("action_ce",)

    apply_preset = staticmethod(apply_preset)

    @staticmethod
    def options(settings, device):
        options = deepcopy(settings.get("model", {}))
        if settings.get("resume"):
            return options
        root = Path(settings.get("pretrained_path") or ".").expanduser()
        if not (root / "policy.json").is_file():
            if not (root / "config.json").is_file():
                raise ValueError(
                    "OpenVLA requires --policy.path to a local openvla-7b base or native checkpoint"
                )
            base = json.loads((root / "config.json").read_text())
            if (
                base.get("model_type") != "openvla"
                or not base.get("use_fused_vision_backbone")
                or base.get("image_resize_strategy") != "resize-naive"
                or base.get("llm_backbone_id") != "llama2-7b-pure"
                or base.get("timm_override_act_layers", [None, None]) != [None, None]
            ):
                raise ValueError("Expected fused openvla-7b with resize-naive preprocessing")
            architecture = {
                k: base[k]
                for k in (
                    "text_config",
                    "timm_model_ids",
                    "image_sizes",
                    "n_action_bins",
                    "pad_to_multiple_of",
                )
            }
            processor = json.loads((root / "preprocessor_config.json").read_text())
            if (
                processor.get("image_resize_strategy") != "resize-naive"
                or processor.get("interpolations") != ["bicubic", "bicubic"]
                or processor.get("input_sizes") != [[3, n, n] for n in base["image_sizes"]]
            ):
                raise ValueError("OpenVLA processor geometry must match both vision towers")
            normalization = processor["tvf_normalize_params"]
            architecture["image_mean"] = [item["mean"] for item in normalization]
            architecture["image_std"] = [item["std"] for item in normalization]
            options = {**architecture, **options}
            options.setdefault("assets_path", str(root))
        options["assets_path"] = str(local_assets(options.get("assets_path", "")))
        return options

    @staticmethod
    def sample_spec(options, *, cameras=()):
        if cameras and len(cameras) != 1:
            raise ValueError("OpenVLA requires one selected camera; pass --cameras with one name")
        return dict(include_task=True, delta_indices={"action": [0]})

    @staticmethod
    def prepare_options(options, samples):
        order = options.get("openx_action_order")
        if order:
            features = getattr(samples, "model_features", {})
            action = features.get("action", samples.info["features"]["action"])
            if list(order) != action.get("names"):
                raise ValueError("OpenVLA OXE field order must match the selected action metadata")

    @staticmethod
    def statistics(samples, options=None):
        return quantile_statistics(samples)

    def build(self, options, stats=None):
        from .modeling_openvla import OpenVLAPolicy

        return OpenVLAPolicy(self.config_class(**deepcopy(options)))

    @staticmethod
    def processor(model, stats, device):
        from .processor import OpenVLAProcessor

        return OpenVLAProcessor(model, stats, device)

    def initialize(self, model, settings):
        from alohamini.learning.resources import training_weights
        from alohamini.learning.weights import load_weights

        # Upstream renamed timm LayerScale.gamma before exporting through Transformers.
        key_mapping = {
            name.removesuffix(".gamma") + ".scale_factor": name
            for name in model.vision_backbone.state_dict()
            if name.endswith(".gamma")
        }
        key_mapping = {
            "vision_backbone." + k: "vision_backbone." + v for k, v in key_mapping.items()
        }
        adapters = tuple(
            k for k, _ in model.named_parameters() if k.endswith((".lora_A", ".lora_B"))
        )
        load_weights(
            model,
            training_weights(self, settings, model),
            reinitialize=adapters,
            key_mapping=key_mapping,
        )

"""Native training and checkpoint interface for the published DPC WAM."""

from copy import deepcopy
from pathlib import Path

from alohamini.learning.processor import quantile_statistics
from alohamini.learning.resources import file_check, training_weights
from alohamini.learning.weights import load_weights
from alohamini.paths import WorkspacePaths
from alohamini.policies.chunk import ChunkAlgorithm
from alohamini.policies.openwam.semantic import ROTATION, semantic_fields

from .configuration import DPCConfig


def field_layout(transform, features):
    if (
        not transform
        or transform.state != "tcp"
        or transform.action != "tcp_delta"
        or transform.geometry.rotation.representation != ROTATION
        or transform.configuration.get("tcp_delta_frame", "base") != "base"
    ):
        raise ValueError(
            "DPC requires absolute TCP state and anchor-relative TCP actions in the arm base frame"
        )
    grips = {
        f"{arm['name']}.gripper": arm["gripper"]
        for arm in transform.geometry.descriptor["arms"]
        if arm.get("gripper")
    }
    declared = semantic_fields(grips)
    result = {}
    for key in ("action", "observation.state"):
        names = features[key]["names"]
        units = features[key]["units"]
        slots = []
        bounds = {}
        for index, (name, unit) in enumerate(zip(names, units, strict=True)):
            field = name.removeprefix("delta.")
            if field not in declared or unit != declared[field][1]:
                raise ValueError(f"No DPC U80 slot for {key} field {name} ({unit})")
            slot = declared[field][0]
            if slot in (*range(9), *range(34, 43)) and name.startswith("delta.") != (
                key == "action"
            ):
                raise ValueError(f"DPC pose reference mismatch for {name}")
            if key == "observation.state" and slot >= 68:
                slot = {"x.vel": 77, "y.vel": 78, "theta.vel": 79, "lift_axis.height_mm": None}[
                    field
                ]
            if field in grips:
                grip = grips[field]
                if grip["closed"] >= grip["open"]:
                    raise ValueError("DPC gripper metadata must declare increasing aperture")
                bounds[str(index)] = [grip["closed"], grip["open"]]
            elif slot in (*range(3, 9), *range(37, 43)):
                bounds[str(index)] = [-1.0, 1.0]
            slots.append(slot)
        result[key] = dict(names=list(names), units=list(units), slots=slots, bounds=bounds)
    return result


class DPCAlgorithm(ChunkAlgorithm):
    action_field_mode = "slots"
    config_class = DPCConfig
    supports_field_transforms = True
    asset_fields = ("assets_path",)
    visual_backbone_modules = ("core.encoder.backbone",)
    fsdp_classes = ("WanCrossAttention", "SelfAttentionBlock")
    loss_terms = ("loss_z", "loss_a", "loss_skip")

    @staticmethod
    def apply_preset(settings):
        cfg = deepcopy(settings)
        data = cfg.setdefault("data", {})
        for name, value in dict(
            state_representation="tcp",
            action_representation="tcp_delta",
            tcp_delta_frame="base",
            rotation_representation=ROTATION,
        ).items():
            if data.setdefault(name, value) != value:
                raise ValueError(f"DPC requires data.{name}={value}")
        cfg.setdefault("state", "auto")
        cfg.setdefault("image_size", [224, 224])
        cfg.setdefault("mixed_precision", "bfloat16")
        cfg.setdefault("batch_size", 16)
        if not cfg.get("num_epochs"):
            cfg.setdefault("steps", 30000)
        cfg.setdefault("scheduler", {"type": "none"})
        cfg.setdefault(
            "paper_preset",
            dict(
                name="dpc-wam-660k",
                source="kdwonn/DPC",
                revision="1a5a11a7fe570dd84bb9d3f4e4b1e329af5b0c70",
                reference="kdwon/DPC/wam_660k/.hydra/config.yaml",
                fields=(
                    "dual arm U80, column rotation6d, chunk-relative action, absolute "
                    "proprio; q01/q99; umT5 128 tokens; primary/wrist/aux RGB"
                ),
                time="17 frames every 4 rows; 64 actions; 5 latent frames",
                adaptations=(
                    "Complete windows; in-window skip targets; unit rotation gain; constant "
                    "fine-tuning LR; memoryless open-loop inference"
                ),
                overrides=deepcopy(settings),
            ),
        )
        return cfg

    @staticmethod
    def options(settings, device):
        options = deepcopy(settings.get("model", {}))
        options.setdefault("assets_path", str(WorkspacePaths().pretrained / "dpc_wam" / "language"))
        return options

    @staticmethod
    def prepare_options(options, samples):
        layout = field_layout(samples.field_transform, samples.model_features)
        if "u80_layout" in options and options["u80_layout"] != layout:
            raise ValueError("DPC checkpoint field layout differs from dataset")
        options["u80_layout"] = layout
        options.setdefault("n_action_steps", min(16, options.get("chunk_size", 32)))

    @staticmethod
    def sample_spec(options, *, cameras=()):
        return dict(
            include_task=True,
            delta_indices={
                "action": list(range(64)),
                **{f"observation.images.{c}": list(range(0, 65, 4)) for c in cameras},
            },
            drop_n_last_frames=64,
        )

    @staticmethod
    def evaluation_sample_spec(options, *, cameras=()):
        return dict(
            include_task=True,
            delta_indices={
                "action": list(range(options.get("chunk_size", 32))),
                **{f"observation.images.{c}": [0] for c in cameras},
            },
        )

    @staticmethod
    def statistics(samples, options=None):
        stats = quantile_statistics(samples)
        for key, f in options["u80_layout"].items():
            for i, (low, high) in f["bounds"].items():
                stats[key]["q01"][int(i)], stats[key]["q99"][int(i)] = low, high
        return stats

    def training_asset_checks(self, settings, options):
        from .language import FILES

        for filename in FILES:
            yield file_check("language." + filename, Path(options["assets_path"]) / filename)

    def validate_statistics(self, stats, expected, names, *, manifest=None):
        super().validate_statistics(stats, expected, names, manifest=manifest)
        layout = (manifest or {}).get("config", {}).get("u80_layout")
        if layout is None:
            return
        if layout["action"]["names"] != list(names):
            raise ValueError("DPC action fields differ from the checkpoint")
        for key, feature in layout.items():
            for index, (low, high) in feature["bounds"].items():
                i = int(index)
                if (stats[key]["q01"][i], stats[key]["q99"][i]) != (low, high):
                    raise ValueError(f"DPC rotation or gripper bounds differ for {key}")
        if "format" in manifest:
            from alohamini.datasets.field_transforms import FieldTransforms

            transform = FieldTransforms(manifest["data_fields"])
            features = transform.features(
                manifest["state_feature"],
                manifest["state_units"],
                manifest["source_info"]["features"]["action"],
            )
            if field_layout(transform, features) != layout:
                raise ValueError("DPC checkpoint U80 mapping differs from frozen FK/IK fields")

    def build(self, options, stats=None):
        from .modeling import DPCPolicy

        return DPCPolicy(self.config_class(**deepcopy(options)))

    def initialize(self, model, settings):
        load_weights(model.core, training_weights(self, settings, model))
        model.target_encoder.load_state_dict(model.core.encoder.state_dict(), strict=True)

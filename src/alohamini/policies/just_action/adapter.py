"""Just Action Models (Wan), using the platform FastWAM processor and model assets."""

import re
from copy import deepcopy
from pathlib import Path

import torch

from alohamini.learning.metrics import MetricSpec, loss_count
from alohamini.learning.resources import file_check, training_weights
from alohamini.policies.fastwam.adapter import FastWAMAlgorithm

from .configuration import JustActionConfig


class JustActionAlgorithm(FastWAMAlgorithm):
    config_class = JustActionConfig
    fsdp_classes = ("MoTLayer", "ForesightBlock")

    def apply_preset(self, settings):
        cfg = super().apply_preset(settings)
        cfg["paper_preset"].update(
            name="just-action-wan-libero",
            source="https://github.com/y0urOy/JAM",
            reference_revision="731fba17f1a1321cb2b914f17a0ba598acceed10",
            reference_recipe=dict(
                steps=20000,
                per_device_batch=16,
                lr=1e-4,
                seed=42,
                readout_layer=18,
                future_offsets=[1, 2],
                foresight_weight=0.6,
                teacher="frozen Wan2.2 VAE",
            ),
        )
        cfg["paper_preset"]["paper"] = "https://arxiv.org/abs/2610.37219"
        cfg["paper_preset"]["adaptations"] = [
            "Fresh motor projections for named recorded state and action coordinates",
            "Frozen Wan encoder assets use Diffusers storage",
        ]
        if "num_epochs" not in cfg:
            cfg.setdefault("steps", 20000)
        cfg.setdefault("seed", 42)
        return cfg

    @staticmethod
    def metric_specs(config):
        return [
            MetricSpec(k, k, "samples", loss_count("_loss_weight"), console=k)
            for k in ("loss_foresight", "loss_action")
        ]

    def options(self, settings, device):
        if (
            settings.get("resume")
            or (Path(settings.get("pretrained_path") or ".") / "policy.json").is_file()
        ):
            return super().options(settings, device)
        root = Path(settings["pretrained_path"])
        if not root.is_file():
            raise ValueError("Use --policy.path pointing to the original JAM Wan .pt file")
        opts = deepcopy(settings.get("model", {}))
        opts["device"] = device
        for k in self.asset_fields:
            if not opts.get(k) or not Path(opts[k]).expanduser().is_dir():
                raise ValueError(f"Just Action requires local --policy.{k}")
            opts[k] = str(Path(opts[k]).expanduser().resolve())
        return opts

    def training_weight_sources(self, settings, options):
        return {"policy": file_check("policy", settings["pretrained_path"], kind="weights")}

    def build(self, options, stats=None):
        from .modeling import JustActionPolicy

        return JustActionPolicy(self.config_class(**deepcopy(options)), stats)

    def initialize(self, model, settings):
        state = torch.load(
            training_weights(self, settings, model),
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        target = model.model.mot
        values = {
            re.sub(r"^mixtures\.([^.]+)\.blocks\.(\d+)\.", r"layers.\2.blocks.\1.", k): v
            for k, v in state["mot"].items()
        }
        # Recorded controls may have a different width and physical meaning.
        heads = ("mixtures.action.action_encoder.", "mixtures.action.head.")
        values = {k: v for k, v in values.items() if not k.startswith(heads)}
        missing, unexpected = target.load_state_dict(values, strict=False)
        if unexpected or any(not k.startswith(heads) for k in missing):
            raise ValueError("Released JAM Wan MoT geometry differs from configuration")
        model.model.foresight_projectors.load_state_dict(state["foresight_projectors"], strict=True)

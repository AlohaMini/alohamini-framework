from copy import deepcopy
from pathlib import Path

from alohamini.learning.resources import file_check, training_weights
from alohamini.policies.chunk import ChunkAlgorithm
from alohamini.policies.lewm.adapter import LeWMAlgorithm
from alohamini.policies.lewm.processor_lewm import LeWMProcessor

from .configuration import IntactConfig


class IntactProcessor(LeWMProcessor):
    def __call__(self, batch):
        result = super().__call__(batch)
        if "past_action" in batch:
            past = batch["past_action"]
            if "past_action_is_pad" in batch:
                past = past.masked_fill(batch["past_action_is_pad"][..., None], 0)
            result["past_action"] = self.numeric({"action": past})["action"]
        return result


class IntactAlgorithm(LeWMAlgorithm):
    config_class = IntactConfig
    supports_field_transforms = False
    loss_terms = ("prediction_loss", "sigreg_loss", "local_nll", "goal_nll")
    loss_counts = staticmethod(ChunkAlgorithm.loss_counts)

    def metric_specs(self, config):
        from alohamini.learning.metrics import MetricSpec, loss_count

        specs = ChunkAlgorithm.metric_specs(self, config)
        if getattr(config, "sadl_weight", 0):
            specs.append(
                MetricSpec("sadl_loss", "sadl_loss", "samples", loss_count("_loss_weight"))
            )
        return specs

    @staticmethod
    def apply_preset(settings):
        cfg = deepcopy(settings)
        if cfg.get("paper_preset"):
            return cfg
        for k, v in dict(
            state="none",
            image_size=[224, 224],
            seed=3072,
            batch_size=256,
            mixed_precision="bfloat16",
            trainable_dtype="float32",
        ).items():
            cfg.setdefault(k, v)
        if not cfg.get("steps"):
            cfg.setdefault("num_epochs", 1)
        cfg.setdefault("scheduler", {"type": "none"})
        cfg["paper_preset"] = dict(
            name="intact-goal-e1",
            source="zju3dv/INTACT-JEPA",
            revision="f0907464299f29a19844fdcae835f8a47749e5d9",
            reference="config/train/intact_goal.yaml",
            cameras="One ImageNet-normalized RGB view at 224",
            state="none",
            language="none",
            action=(
                "Named recorded coordinates in dataset units. Training-split z-score; raw "
                "zero before episode start."
            ),
            time=(
                "8 frames at 5-row intervals, 7 target blocks and the previous block; "
                "final image supplies training goal"
            ),
            training=(
                "Single-task E1, AdamW 5e-4, batch 256, 1 epoch, SIGReg .02, local NLL "
                ".1, goal NLL .05"
            ),
            overrides=deepcopy(settings),
        )
        return cfg

    @staticmethod
    def prepare_options(options, samples):
        block = options.get("action_block", 5)
        options.setdefault("chunk_size", 5 * block)
        options.setdefault("n_action_steps", min(block, options["chunk_size"]))

    @staticmethod
    def sample_spec(options, *, cameras=()):
        block = options.get("action_block", 5)
        end = block * (options.get("num_frames", 8) - 1)
        return dict(
            delta_indices={
                "action": list(range(end)),
                "past_action": list(range(-block, 0)),
                **{f"observation.images.{c}": list(range(0, end + 1, block)) for c in cameras},
            },
            drop_n_last_frames=end,
        )

    @staticmethod
    def evaluation_sample_spec(options, *, cameras=()):
        spec = LeWMAlgorithm.evaluation_sample_spec(options, cameras=cameras)
        spec["delta_indices"]["past_action"] = list(range(-options.get("action_block", 5), 0))
        return spec

    @staticmethod
    def live_applied_action_steps(config):
        return config.action_block

    def build(self, options, stats=None):
        from .modeling import IntactPolicy

        return IntactPolicy(IntactConfig(**deepcopy(options)))

    def processor(self, model, stats, device):
        return IntactProcessor(model.config, stats, device)

    def training_weight_sources(self, settings, options):
        source = settings.get("pretrained_path")
        if not source:
            return {}
        p = Path(source)
        return {
            "policy": file_check(
                "policy", p / "weights_epoch_1.pt" if p.is_dir() else p, kind="weights"
            )
        }

    def initialize(self, model, settings):
        if settings.get("pretrained_path"):
            import torch

            state = torch.load(
                training_weights(self, settings, model), map_location="cpu", weights_only=True
            )
            model.world.load_state_dict(state.get("state_dict", state), strict=True)

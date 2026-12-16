from alohamini.policies.fastwam.modeling_fastwam import FastWAMPolicy

from .core import JustActionCore


class JustActionPolicy(FastWAMPolicy):
    name = "just_action"
    core_type = JustActionCore

    def __init__(self, config, stats=None):
        super().__init__(config, stats)
        self.model.configure_foresight(config)

    def get_optim_params(self):
        return super().get_optim_params() + list(self.model.foresight_projectors.parameters())

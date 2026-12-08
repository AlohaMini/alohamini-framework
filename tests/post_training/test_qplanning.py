import torch

from alohamini.rl.qplanning.algorithm import ChunkCritic, QPlanningLearner
from alohamini.rl.qplanning.configuration import QFunctionConfig


def test_qplanning_h_step_targets_and_batched_candidate_selection(tmp_path):
    from transformers import Dinov2Config, Dinov2Model

    Dinov2Model(
        Dinov2Config(
            hidden_size=16, num_attention_heads=2, num_hidden_layers=1, image_size=32, patch_size=8
        )
    ).save_pretrained(tmp_path)
    c = QFunctionConfig(
        str(tmp_path),
        "",
        ["observation.images.forward"],
        h=2,
        dim_model=16,
        n_heads=2,
        dim_feedforward=32,
        n_decoder_layers=1,
        num_bins=11,
        image_resize_h=32,
        image_resize_w=32,
        use_text_conditioning=False,
    )
    critic = ChunkCritic(c, [7.0, 2.0], [2.0, 1.0])
    learner = QPlanningLearner(critic)
    batch = dict(
        action=torch.rand(2, 4, 2),
        reward=torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
        bootstrap=torch.tensor([False, False]),
        task=["a", "b"],
        **{c.camera_keys[0]: torch.rand(2, 2, 3, 32, 32)},
    )
    metrics = learner.update(batch)
    assert abs(metrics["target"] - c.gamma) < 1e-6
    samples = torch.randn(2, 3, 2, 2)
    selected = critic.plan(batch, samples, elites=1)
    assert selected.shape == (2, 2, 2)
    assert (selected[:, None] == samples).flatten(2).all(-1).any(1).all()


def test_qplanning_deploys_the_saved_critic(tmp_path, monkeypatch):
    from dataclasses import asdict
    from types import SimpleNamespace

    from transformers import Dinov2Config, Dinov2Model

    from alohamini.learning.stages import save_stage_checkpoint
    from alohamini.policies.registry import algorithm
    from alohamini.rl.qplanning.configuration import coordinate_system
    from alohamini.rl.qplanning.deployment import attach
    from tests.policies.test_diffusion_fastwam import fake_frozen_assets, fastwam_options

    fake_frozen_assets(monkeypatch)
    base = algorithm("fastwam").build(fastwam_options()).eval()
    key = "observation.images.forward"
    critic_assets = tmp_path / "dino"
    Dinov2Model(
        Dinov2Config(
            hidden_size=16, num_attention_heads=2, num_hidden_layers=1, image_size=32, patch_size=8
        )
    ).save_pretrained(critic_assets)
    config = QFunctionConfig(
        str(critic_assets),
        "",
        [key],
        h=4,
        dim_model=16,
        n_heads=2,
        dim_feedforward=32,
        n_decoder_layers=1,
        num_bins=11,
        image_resize_h=32,
        image_resize_w=32,
        use_text_conditioning=False,
    )
    feature = dict(dtype="float32", shape=[18], names=[f"motor{i}" for i in range(18)])
    info = {"features": {"action": feature}}
    critic = ChunkCritic(config, [2] * 18, [0.5] * 18)
    save_stage_checkpoint(
        tmp_path,
        1,
        {"model": critic},
        dict(
            format="qplanning-v1",
            critic=asdict(config),
            coordinates=coordinate_system(info),
            actions=feature,
            fps=30,
        ),
        {},
    )

    class Processor:
        def __call__(self, batch):
            return dict(batch)

        def action(self, values, **kwargs):
            return values * 0.5 + 2

    native = SimpleNamespace(
        model=base,
        processor=Processor(),
        source=info,
        fps=30,
        config=base.config,
        field_transform=None,
        fixed_dimensions=None,
    )
    attach(native, tmp_path / "checkpoint", count=3, elites=1, denoise_steps=1)
    batch = native.processor(
        {key: torch.rand(1, 3, 32, 32), "observation.state": torch.rand(1, 18), "task": ["pick"]}
    )
    action = native.processor.action(native.model.select_action(batch))
    assert action.shape == (1, 18) and action.isfinite().all()
    assert len(native.model.queue) == 1
    native.model.reset()
    assert not native.model.queue

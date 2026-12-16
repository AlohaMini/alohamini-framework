import pytest
import torch

from alohamini.learning.observation_history import AppliedActionHistory
from alohamini.policies.registry import algorithm


def tiny_options():
    return dict(
        action_block=1,
        num_frames=3,
        history_size=2,
        chunk_size=2,
        n_action_steps=1,
        embed_dim=16,
        encoder_depth=1,
        encoder_heads=2,
        encoder_mlp_dim=24,
        patch_size=8,
        predictor_depth=1,
        predictor_heads=2,
        predictor_head_dim=8,
        predictor_mlp_dim=24,
        projector_hidden_dim=24,
        actor_hidden_dim=24,
        actor_depth=1,
        sigreg_projections=12,
    )


@pytest.mark.parametrize("weight", [0.0, 0.01])
def test_goal_policy_training_save_and_direct(tmp_path, weight):
    component = algorithm("intact")
    key = "observation.images.forward"
    opts = dict(
        **tiny_options(),
        input_features={key: dict(type="VISUAL", shape=[3, 16, 16])},
        output_features={"action": dict(type="ACTION", shape=[2])},
        sadl_weight=weight,
    )
    model = component.build(opts)
    images = torch.rand(2, 3, 3, 16, 16)
    batch = {key: images, "past_action": torch.zeros(2, 1, 2), "action": torch.randn(2, 2, 2)}
    loss, metrics = model(batch)
    loss.backward()
    assert torch.isfinite(loss) and ("sadl_loss" in metrics) == bool(weight)
    assert torch.isfinite(next(model.world.encoder.parameters()).grad).all()
    model.eval()
    model.set_goal({key: images[:1, -1]})
    reference = model.predict_action_chunk(batch)
    component.save(tmp_path, model, {})
    restored = component.build(opts).eval()
    component.load(tmp_path, restored)
    restored.set_goal({key: images[:1, -1]})
    torch.testing.assert_close(
        reference,
        restored.predict_action_chunk({key: images[:, :1], "past_action": batch["past_action"]}),
    )
    assert reference.shape == (2, 2, 2)


def test_padded_and_live_history_use_the_same_constant_action_encoding():
    from alohamini.policies.intact.adapter import IntactProcessor

    config = algorithm("intact").config_class(
        input_features={"observation.images.forward": dict(type="VISUAL", shape=[3, 224, 224])},
        output_features={"action": dict(type="ACTION", shape=[2])},
    )
    stats = {
        "observation.images.forward": dict(mean=[[[0.0]]] * 3, std=[[[1.0]]] * 3),
        "action": dict(mean=[4.0, 570.0], std=[2.0, 0.0], min=[1.0, 570.0], max=[7.0, 570.0]),
    }
    processor = IntactProcessor(config, stats, "cpu")
    history = AppliedActionHistory(config.action_block, ["joint", "lift"])
    start = history.read(dict(command_result_schema=1, command_results=[]))
    live = processor(dict(past_action=start))["past_action"]
    padding = torch.ones(start.shape[:2], dtype=torch.bool)
    padded = processor(dict(past_action=torch.ones_like(start), past_action_is_pad=padding))[
        "past_action"
    ]
    torch.testing.assert_close(live, padded)
    torch.testing.assert_close(live, torch.tensor([-2.0, 0.0]).expand_as(live))

    from alohamini.learning.action_fields import ActionFields, CompactActionProcessor

    fields = ActionFields(("joint", "lift"), {"lift": 570.0}, "compact")
    compact = CompactActionProcessor(
        IntactProcessor(config, fields.compact_statistics(stats, None), "cpu"), fields
    )
    prepared = compact(dict(past_action=start, action=start))
    torch.testing.assert_close(prepared["past_action"], live[..., :1])
    torch.testing.assert_close(prepared["action"], live[..., :1])
    assert prepared["_action_low"].tolist() == [-1.5]
    assert prepared["_action_high"].tolist() == [1.5]
    history = AppliedActionHistory(config.action_block, ["joint", "lift"], active=(0,))
    history.read(dict(command_result_schema=1, command_results=[]))
    applied = dict(result_id=1, status="applied", targets={"joint": 6.0})
    row = history.read(dict(command_result_schema=1, command_results=[applied]))
    assert compact(dict(past_action=row))["past_action"][0, -1].tolist() == [1.0]
    decoded = compact.action(prepared["action"])
    assert decoded.shape[-1] == 1
    full = fields.assemble(decoded, fields.targets)
    torch.testing.assert_close(full, torch.tensor([0.0, 570.0]).expand_as(full))


def test_applied_history_ignores_old_and_rejected_commands():
    history = AppliedActionHistory(2, ["j"])

    def read(*results):
        return (
            history.read(dict(command_result_schema=1, command_results=list(results)))
            .flatten()
            .tolist()
        )

    def event(i, status, v):
        return dict(result_id=i, status=status, targets={"j": v})

    assert read(event(5, "applied", 8)) == [0.0, 0.0]
    assert read(event(6, "rejected", 9), event(7, "applied", 2)) == [0.0, 2.0]
    assert read(event(7, "applied", 2), event(8, "applied", 3)) == [2.0, 3.0]
    with pytest.raises(ValueError, match="lost"):
        read(event(10, "applied", 4))

    live = AppliedActionHistory(2, ["j"])
    payload = dict(host_session_id="robot", control_epoch=1, applied_actions=[])
    assert live.read(payload).count_nonzero() == 0
    payload["applied_actions"] = [event(1, "applied", 3), event(2, "applied", 4)]
    assert live.read(payload).flatten().tolist() == [3, 4]
    assert live.read(payload).flatten().tolist() == [3, 4]
    with pytest.raises(ValueError, match="session changed"):
        live.read({**payload, "control_epoch": 2})


def test_sadl_bridge_gradient_reaches_encoder_only():
    from alohamini.policies.lewm.modeling_lewm import GlobalSIGReg
    from alohamini.policies.sadl.regularizer import supply_loss

    rng = torch.Generator().manual_seed(22)
    h = (2 + 0.025 * torch.randn(6, 3, 4, generator=rng)).requires_grad_()
    z = torch.randn(6, 3, 4, generator=rng, requires_grad=True)
    endpoint = torch.tensor(0.005, requires_grad=True)
    value = supply_loss(h, z, endpoint, GlobalSIGReg(17, 16), global_batch=False)
    # CanonicalCapacityMatching at the published SADL revision, same inputs.
    torch.testing.assert_close(value.detach(), torch.tensor(53.81944275))
    value.backward()
    assert value > 0 and torch.isfinite(h.grad).all() and h.grad.norm() > 0
    assert z.grad is None and endpoint.grad is None


def test_lewm_optional_sadl_preserves_the_base_objective():
    from tests.policies.test_gr00t_lewm import options, raw_batch

    component = algorithm("lewm")
    opts = options("lewm", state=False)
    base = component.build(opts).eval()
    model = component.build({**opts, "sadl_weight": 0.01}).eval()
    model.load_state_dict(base.state_dict(), strict=True)
    batch = raw_batch("lewm")
    torch.manual_seed(25)
    original, original_terms = base(batch)
    torch.manual_seed(25)
    total, terms = model(batch)
    for name, value in original_terms.items():
        torch.testing.assert_close(value, terms[name])
    torch.testing.assert_close(total, original + 0.01 * terms["sadl_loss"])

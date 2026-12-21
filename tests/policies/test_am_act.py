from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from alohamini.learning.metrics import MetricAccumulator
from alohamini.learning.policy import make_policy
from alohamini.policies.am_act.classification import (
    BASE_CLASSES,
    class_weights,
    classification_metrics,
    prepare_options,
)
from alohamini.policies.am_act.latent_prior import gaussian_kl
from alohamini.policies.registry import algorithm
from tests.training.test_native_learning import batch, model_options


def conditional_options(**overrides):
    options = model_options(
        state=False,
        posterior_condition="image_action",
        prior_type="conditional_gaussian",
        latent_inference_mode="sample",
    )
    options.update(overrides)
    return options


def test_weights_keep_stop_one_and_clip_each_direction():
    assert class_weights([4, 100, 25], reference_index=1) == [5, 1, 2]
    assert class_weights([0, 100, 400], reference_index=1) == [5, 1, 1]
    assert class_weights([0, 0, 1], reference_index=1) == [5, 1, 1]
    assert class_weights([4, 100, 25], "inverse_frequency", reference_index=1) == [5, 1, 4]
    assert class_weights([0, 100, 1], "none", reference_index=1) == [1, 1, 1]


def test_auto_classes_use_named_unique_numeric_rows_only():
    # Deliberately permuted coordinates: no inference from vector width or index.
    names = ["theta.vel", "arm", "y.vel", "x.vel"]
    data = SimpleNamespace(
        info={"features": {"action": {"names": names}}},
        rows=[{"action": [0, 2, 0, x]} for x in [0, 0, -0.15, 0.15, 0.15]],
        _used_rows={"action": {0, 1, 2, 3}},
    )
    options = {}
    prepare_options(options, data)
    assert options["discrete_action_dims"] == [3, 2, 0]
    assert options["discrete_action_values"] == list(BASE_CLASSES.values())
    assert options["discrete_action_class_counts"] == [[1, 2, 1], [0, 4, 0], [0, 4, 0]]
    assert options["discrete_action_class_weights"][1] == [5, 1, 5]
    options["discrete_action_class_weights"] = [[2, 1, 3]] * 3
    options["discrete_action_weight_source"] = "manual"
    prepare_options(options, data)
    assert options["discrete_action_class_weights"] == [[2, 1, 3]] * 3

    partial = {"fixed_action_dims": [2]}
    prepare_options(partial, data)
    assert partial["discrete_action_dims"] == [3, 0]
    fixed = {"fixed_action_dims": [0, 2, 3]}
    prepare_options(fixed, data)
    assert fixed["discrete_action_dims"] == []
    assert not fixed["base_classification"]


def test_base_speeds_follow_selected_training_targets_per_axis():
    names = ["theta.vel", "arm", "y.vel", "x.vel"]
    data = SimpleNamespace(
        info={"features": {"action": {"names": names}}},
        rows=[
            {"action": [45, 0, 0.20000001, -0.15]},
            {"action": [-75, 0, -0.20, 0.20]},
            {"action": [0, 0, 0, 0.25]},
            {"action": [0, 0, 0, 0]},
            {"action": [60, 0, 0.25, -0.25]},  # Held out.
        ],
        _used_rows={"action": {0, 1, 2, 3}},
    )
    options = {"discrete_action_mask_absent_classes": True}
    algorithm("am_act").prepare_options(options, data)
    assert options["discrete_action_dims"] == [3, 2, 0]
    assert options["discrete_action_values"] == [
        [-0.25, -0.20, -0.15, 0, 0.15, 0.20, 0.25],
        [-0.20, 0, 0.20],
        [-75, -45, 0, 45, 75],
    ]
    assert options["discrete_action_class_counts"] == [
        [0, 0, 1, 1, 0, 1, 1],
        [1, 2, 1],
        [1, 0, 2, 1, 0],
    ]
    assert options["discrete_action_active_classes"][2] == [True, False, True, True, False]

    # A saved or manually configured head must keep its shape and physical speeds.
    data._used_rows["action"].add(4)
    prepare_options(options, data)
    assert options["discrete_action_values"][1] == [-0.20, 0, 0.20]
    assert options["discrete_action_class_counts"][1] == [1, 2, 2]
    custom = {"discrete_action_dims": [3], "discrete_action_values": [[-0.1, 0, 0.1]]}
    prepare_options(custom, data)
    assert custom["discrete_action_values"] == [[-0.1, 0, 0.1]]
    assert custom["discrete_action_class_counts"] == [[2, 1, 2]]


def test_base_detection_rejects_nonfinite_targets_and_skips_disabled_axes():
    data = SimpleNamespace(
        info={"features": {"action": {"names": list(BASE_CLASSES)}}},
        rows=[{"action": [float("nan"), 0, 0]}],
        _used_rows={"action": {0}},
    )
    with pytest.raises(ValueError, match="x.vel.*finite"):
        prepare_options({}, data)
    options = {"base_classification": False}
    prepare_options(options, data)
    assert "discrete_action_values" not in options


def test_absent_classes_resolve_once_and_reactivate_with_new_training_data():
    data = SimpleNamespace(
        info={"features": {"action": {"names": list(BASE_CLASSES)}}},
        rows=[{"action": [0, 0, 0]}, {"action": [0.15, 0, 45]}],
        _used_rows={"action": {0, 1}},
    )
    options = {"discrete_action_mask_absent_classes": True}
    prepare_options(options, data)
    assert options["discrete_action_active_classes"] == [
        [False, True, True],
        [False, True, False],
        [False, True, True],
    ]
    data.rows.append({"action": [-0.15, 0, 0]})
    # A held-out row must not influence active classes.
    prepare_options(options, data)
    assert options["discrete_action_active_classes"][0] == [False, True, True]
    data._used_rows["action"].add(2)
    prepare_options(options, data)
    assert options["discrete_action_active_classes"][0] == [True, True, True]


@pytest.mark.parametrize("active", [[False, True, True], [False, True, False]])
def test_masked_classifier_has_binary_or_constant_loss_and_no_absent_gradient(active):
    options = model_options(
        state=False,
        use_vae=False,
        discrete_action_dims=[14],
        discrete_action_values=[[-1, 0, 1]],
        discrete_action_mask_absent_classes=True,
        discrete_action_active_classes=[active],
    )
    stats = {"action": {"mean": [0.0] * 18, "std": [1.0] * 18}}
    model = make_policy("am_act", options, stats)
    head = model.model.discrete_action_heads[0]
    with torch.no_grad():
        head.weight.zero_()
        head.bias.copy_(torch.tensor([1e5, 2.0, 1.0]))
    data = batch(False)
    data["action"][..., 14] = 0
    # Padding in a suppressed class must not produce inf * 0 -> NaN.
    data["action"][data["action_is_pad"]] = -1
    loss, metrics = model(data)
    expected = torch.nn.functional.cross_entropy(
        torch.tensor([[2.0, 1.0]]) if active[2] else torch.tensor([[2.0]]),
        torch.tensor([0]),
    )
    assert metrics["classification_loss_dim_14"] == pytest.approx(expected.item())
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(head.bias.grad).all()
    assert head.bias.grad[0] == 0
    assert (model.predict_action_chunk(data)[..., 14] == 0).all()
    if not active[2]:
        assert (head.bias.grad == 0).all()


def test_loss_groups_cannot_silently_omit_continuous_axes():
    with pytest.raises(ValueError, match="omit continuous"):
        make_policy("am_act", model_options(action_loss_groups={"left": list(range(7))}))


def test_conditional_kl_matches_torch_distribution():
    from torch.distributions import Normal, kl_divergence

    torch.manual_seed(1)
    mq, lq, mp, lp = [torch.randn(3, 8) for _ in range(4)]
    expected = kl_divergence(Normal(mq, (lq / 2).exp()), Normal(mp, (lp / 2).exp()))
    torch.testing.assert_close(gaussian_kl(mq, lq, mp, lp), expected)
    torch.testing.assert_close(gaussian_kl(mq, lq, mq, lq), torch.zeros_like(mq))


@pytest.mark.parametrize("pooling,queries", [("gap", 1), ("multi_query_attention", 4)])
def test_shared_vision_posterior_padding_and_prior_gradients(pooling, queries):
    options = conditional_options(latent_visual_pooling=pooling)
    options["input_features"]["observation.images.wrist"] = {"type": "VISUAL", "shape": (3, 32, 32)}
    model = make_policy("am_act", options)
    data = batch(False)
    data["observation.images.wrist"] = torch.rand(2, 3, 32, 32)
    calls = []
    handle = model.model.backbone.register_forward_hook(lambda *args: calls.append(1))
    torch.manual_seed(12)
    loss, metrics = model(data)
    loss.backward()
    assert len(calls) == 2
    assert torch.isfinite(loss) and metrics["kld_loss"] >= 0
    assert model.model.latent_prior.net[-1].weight.grad.abs().sum() > 0
    assert model.model.vae_encoder_latent_output_proj.weight.grad.abs().sum() > 0
    assert model.model.visual_pooling.camera.weight.grad.abs().sum() > 0
    assert model.model.vae_encoder_pos_enc.shape[1] == 1 + queries + options["chunk_size"]
    changed = deepcopy(data)
    changed["action"][data["action_is_pad"]] = 10000
    torch.manual_seed(12)
    changed_loss, _ = model(changed)
    torch.testing.assert_close(changed_loss, loss)
    handle.remove()


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"prior_reconstruction_weight": -1}, "prior_reconstruction_weight"),
        ({"latent_free_bits": float("nan")}, "latent_free_bits"),
        ({"latent_fixed_prior_std": 1}, "boolean"),
        ({"latent_diagnostics": "false"}, "boolean"),
        ({"use_vae": False, "latent_diagnostics": True}, "use_vae"),
        ({"use_vae": False, "latent_free_bits": 0.1}, "use_vae"),
        ({"latent_fixed_prior_std": True}, "conditional_gaussian"),
        ({"prior_reconstruction_weight": 1}, "conditional_gaussian"),
    ],
)
def test_invalid_latent_training_options(overrides, match):
    with pytest.raises(ValueError, match=match):
        algorithm("am_act").config_class(**model_options(**overrides))


@pytest.mark.parametrize("weight", [0, 0.4])
def test_prior_reconstruction_uses_shared_features_and_trains_prior(weight):
    options = conditional_options(
        kl_weight=0,
        prior_reconstruction_weight=weight,
        latent_inference_mode="mean",
        discrete_action_dims=[14],
        discrete_action_values=[[-1, 0, 1]],
        discrete_action_class_weights=[[1, 3, 2]],
        discrete_action_loss_weight=2,
        fixed_action_dims=[17],
        action_loss_groups={"arms": list(range(14)), "base": [14, 15, 16, 17]},
        action_loss_weights={"base": 3},
    )
    stats = {"action": {"mean": [0.0] * 18, "std": [1.0] * 18}}
    model = make_policy("am_act", options, stats)
    data = batch(False)
    data["action"][data["action_is_pad"]] = 10000
    data["action"][..., 17] = -1000
    calls = []
    handle = model.model.backbone.register_forward_hook(lambda *args: calls.append(1))
    loss, metrics = model({**data, "_reconstruction_weight": 0.3})
    handle.remove()
    assert len(calls) == 1
    loss.backward()
    prior_grad = model.model.latent_prior.net[-1].weight.grad
    assert (prior_grad.abs().sum().item() > 0) == bool(weight)
    assert ("prior_reconstruction_weighted" in metrics) == bool(weight)
    with torch.no_grad():
        # With dropout disabled, ordinary mean inference gives the auxiliary branch's targets.
        prior_loss, report = model.eval()(data)
    expected_l1 = (report["l1_loss_arms"] + 3 * report["l1_loss_base"]) / 4
    torch.testing.assert_close(prior_loss, expected_l1 + 2 * report["classification_loss"])
    if weight:
        torch.testing.assert_close(metrics["prior_reconstruction_weighted"], weight * prior_loss)
    expected = metrics["l1_loss"] + 2 * metrics["classification_loss"] + weight * prior_loss
    torch.testing.assert_close(loss, 0.3 * expected)


def test_latent_free_bits_and_fixed_prior_keep_raw_kl():
    options = conditional_options(latent_dim=2, kl_weight=2)
    model = make_policy(
        "am_act", {**options, "latent_fixed_prior_std": True, "latent_free_bits": 0.375}
    )
    model.load_state_dict(make_policy("am_act", options).state_dict(), strict=True)
    with torch.no_grad():
        head = model.model.latent_prior.net[-1]
        head.weight.zero_()
        head.bias.copy_(torch.tensor([0.0, 0.0, 3.0, 3.0]))
    # Per-sample KLs are [0, 0.5] and [2, 0]. A floor after batch averaging would differ.
    handle = model.model.vae_encoder_latent_output_proj.register_forward_hook(
        lambda _module, _inputs, out: out.new_tensor([[0, 1, 0, 0], [2, 0, 0, 0]])
    )
    data = batch(False)
    loss, metrics = model({**data, "_kl_weight": 0.25})
    handle.remove()
    assert metrics["kld_loss"].item() == pytest.approx(1.25)
    assert metrics["kld_loss_weighted"].item() == pytest.approx(2 * 1.625)
    torch.testing.assert_close(loss, metrics["l1_loss"] + 0.25 * 2 * 1.625)
    model.eval()
    with torch.no_grad():
        torch.manual_seed(23)
        _, _, info = model.model(
            {"observation.images": [data["observation.images.forward"]]}, return_latent_info=True
        )
        torch.manual_seed(23)
        torch.testing.assert_close(info["sample"], torch.randn(2, 2))


@pytest.mark.parametrize("prior_type", ["conditional_gaussian", "standard_normal"])
@torch.no_grad()
def test_latent_diagnostics_isolate_posterior_from_inference(prior_type):
    options = conditional_options(prior_type=prior_type, latent_free_bits=1)
    model = make_policy("am_act", options).eval()
    data = batch(False)
    torch.manual_seed(23)
    original, original_metrics = model(data)
    assert "prior_mean_l1" not in original_metrics
    model.config.latent_diagnostics = True
    posterior = []
    handle = model.model.vae_encoder_latent_output_proj.register_forward_hook(
        lambda _module, _inputs, output: posterior.append(output)
    )
    torch.manual_seed(23)
    loss, metrics = model(data)
    torch.testing.assert_close(loss, original, rtol=0, atol=0)
    assert "kld_loss" not in metrics
    mu, logvar = posterior[0].chunk(2, dim=-1)
    prepared = {"observation.images": [data["observation.images.forward"]]}
    model.config.latent_inference_mode = "mean"
    prior_actions, _, info = model.model(prepared, return_latent_info=True)
    posterior_actions, _ = model.model(prepared, latent_sample=mu)
    raw = gaussian_kl(mu, logvar, *info["prior"]).sum(-1).mean()
    torch.testing.assert_close(metrics["latent_eval_kl"], raw)
    valid = ~data["action_is_pad"]
    for key, actions in (
        ("prior_mean_l1", prior_actions),
        ("posterior_mean_l1", posterior_actions),
    ):
        torch.testing.assert_close(metrics[key], (actions - data["action"])[valid].abs().mean())
    # Offline prediction batches can contain labels. They must never activate the oracle.
    predicted = model.predict_action_chunk({**data, "action": data["action"] + 1000})
    torch.testing.assert_close(predicted, prior_actions)
    assert len(posterior) == 1
    handle.remove()


def test_phase_retains_z_but_updates_vision_and_reset_discards_queue():
    model = make_policy("am_act", conditional_options())
    data = batch(False)
    calls = []
    handle = model.model.backbone.register_forward_hook(lambda *args: calls.append(1))
    prior_calls = []
    prior_handle = model.model.latent_prior.register_forward_hook(
        lambda *args: prior_calls.append(1)
    )
    first = model.select_action(data)
    z = model._cached_z.clone()
    model.select_action(data)
    assert len(calls) == 1  # existing chunk execution does not rerun vision
    changed = {
        **data,
        "observation.images.forward": torch.zeros_like(data["observation.images.forward"]),
    }
    updated = model.select_action(changed)
    assert len(calls) == 2
    assert len(prior_calls) == 1
    torch.testing.assert_close(model._cached_z, z, rtol=0, atol=0)
    assert not torch.equal(first, updated)
    model.refresh_latent()
    assert model._cached_z is None and not model._action_queue
    model.select_action(changed)
    assert len(prior_calls) == 2
    assert not torch.equal(model._cached_z, z)
    handle.remove()
    prior_handle.remove()


def test_latent_modes_and_explicit_z_change_predictions():
    data = batch(False)
    model = make_policy("am_act", conditional_options(latent_inference_mode="mean"))
    a = model.predict_action_chunk(data)
    torch.testing.assert_close(model.predict_action_chunk(data), a, rtol=0, atol=0)
    prepared = {**data, "observation.images": [data["observation.images.forward"]]}
    zeros = torch.zeros(2, model.config.latent_dim)
    with torch.no_grad():
        a = model.model(prepared, latent_sample=zeros)[0]
        b = model.model(prepared, latent_sample=torch.ones_like(zeros))[0]
    assert (a - b).abs().max() > 1e-5


def test_warmup_advances_on_update_only_and_survives_strict_loading():
    options = conditional_options(latent_kl_warmup_steps=4, kl_weight=1)
    model = make_policy("am_act", options)
    for _ in range(2):
        _, metrics = model(batch(False))
        assert float(metrics["kld_loss_weighted"]) == pytest.approx(metrics["kld_loss"] / 4)
    assert model.kl_updates == 0
    model.update()
    restored = make_policy("am_act", options)
    restored.load_state_dict(model.state_dict(), strict=True)
    assert restored.kl_updates == 1
    _, metrics = restored(batch(False))
    assert float(metrics["kld_loss_weighted"]) == pytest.approx(metrics["kld_loss"] / 2)


def test_recall_macro_and_confusion_aggregate_counts_not_batch_means():
    recipe = algorithm("am_act")
    config = recipe.config_class(
        **model_options(discrete_action_dims=[14], discrete_action_values=[[-1, 0, 1]])
    )
    specs = [s for s in recipe.metric_specs(config) if s.name.startswith("classification_")]
    acc = MetricAccumulator(specs)
    # Actual negative: 1/3 correct; actual stop: 2/2 correct; positive absent.
    for truth, prediction, valid in [
        ([0, 1, 2], [0, 1, 0], [True, True, False]),
        ([0, 0, 1], [1, 2, 1], [True, True, True]),
    ]:
        logits = torch.nn.functional.one_hot(torch.tensor([prediction]), 3).float()
        outputs = classification_metrics(logits, torch.tensor([truth]), torch.tensor([valid]), 14)
        acc.add(outputs, {}, {})
    values = acc.result()["metrics"]
    assert values["classification_dim_14_class_0_recall"] == pytest.approx(1 / 3)
    assert values["classification_dim_14_macro_recall"] == pytest.approx(2 / 3)
    assert "classification_dim_14_class_2_recall" not in values
    assert values["classification_confusion_dim_14_0_2"] == 1
    assert values["classification_confusion_dim_14_1_1"] == 2


def test_physical_labels_match_frequency_rule_even_at_midpoints():
    from alohamini.policies.am_act.classification import nearest_class
    from alohamini.policies.am_act.processor import AMACTProcessor

    recipe = algorithm("am_act")
    config = recipe.config_class(
        **model_options(discrete_action_dims=[14], discrete_action_values=[[-0.15, 0, 0.15]])
    )
    stats = {"action": {"mean": [0.01] * 18, "std": [0.02] * 18}}
    stats["observation.state"] = {"mean": [0.0] * 18, "std": [1.0] * 18}
    stats["observation.images.forward"] = {"mean": [[[0.0]]] * 3, "std": [[[1.0]]] * 3}
    processor = AMACTProcessor.from_config(config, stats)
    raw = batch()
    raw["action"][..., 14] = torch.tensor([[-0.075, 0, 0.075], [-0.15, 0.15, 0]])
    original = raw["action"].clone()
    processed = processor(raw)
    expected = nearest_class(original[..., 14], [-0.15, 0, 0.15])
    torch.testing.assert_close(processed["discrete_action_labels"][..., 0], expected)
    torch.testing.assert_close(raw["action"], original)


def test_fixed_speed_classes_survive_temporal_ensemble():
    options = model_options()
    options.update(
        n_action_steps=1,
        temporal_ensemble_coeff=0.01,
        discrete_action_dims=[14],
        discrete_action_values=[[-0.15, 0, 0.15]],
    )
    stats = {"action": {"mean": [0.0] * 18, "std": [1.0] * 18}}
    model = make_policy("am_act", options, stats)
    old = torch.zeros(1, 3, 18)
    old[..., 14] = -0.15
    new = torch.ones(1, 3, 18)
    new[..., 14] = 0.15
    chunks = iter([old, new])
    model.predict_action_chunk = lambda _: next(chunks)
    model.select_action({})
    actual = model.select_action({})
    assert actual[0, 14] == pytest.approx(0.15)
    assert 0 < actual[0, 0] < 1  # continuous joints still use both chunks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_tensor_and_conditional_bfloat16_backward():
    device = torch.device("cuda")
    tensor = torch.arange(9.0, device=device).reshape(3, 3)
    torch.testing.assert_close((tensor @ tensor).cpu(), tensor.cpu() @ tensor.cpu())
    model = make_policy("am_act", conditional_options(latent_kl_warmup_steps=5000)).to(device)
    data = {key: value.to(device) for key, value in batch(False).items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = model(data)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

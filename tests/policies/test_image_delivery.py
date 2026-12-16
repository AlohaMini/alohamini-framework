"""Byte and float RGB inputs for policy-specific image adapters."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tests.policies.test_gr00t_lewm import groot_assets as groot_assets

from alohamini.policies.registry import algorithm


class Tokenizer:
    def __call__(self, tasks, **kwargs):
        assert tasks in (["pick\n", "pick\n"], ["pick", "pick"])
        return {
            "input_ids": torch.tensor([[1, 2], [1, 2]]),
            "attention_mask": torch.tensor([[1, 1], [1, 1]]),
        }

    def tokenize(self, prompt, state):
        assert prompt == "pick" and state.shape == (18,)
        return np.array([1, 2]), np.array([True, True])


def assert_identical(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, SimpleNamespace):
        assert_identical(vars(a), vars(b))
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_identical(a[key], b[key])
    else:
        assert a == b


def make_processor(kind, shape, assets=None):
    features = dict(
        input_features={
            "observation.images.forward": {"type": "VISUAL", "shape": shape},
            "observation.state": {"type": "STATE", "shape": (18,)},
        },
        output_features={"action": {"type": "ACTION", "shape": (18,)}},
    )
    options = features.copy()
    if kind == "gr00t_n17":
        from tests.policies.test_gr00t_lewm import options as native_options

        options = {**native_options(kind, assets), **features}
    if kind == "spirit":
        options.update(
            backbone_path="unused-tokenizer-free-processor", action_representation="recorded"
        )
    config = algorithm(kind).config_class(**options)
    stats = {}
    for key, feature in {**config.input_features, **config.output_features}.items():
        shape = (3, 1, 1) if feature.type == "VISUAL" else (18,)
        stats[key] = {
            name: torch.full(shape, value).tolist()
            for name, value in [("mean", 0.4), ("std", 0.2), ("min", -2.0), ("max", 3.0)]
        }
    if kind == "gr00t_n17":
        from transformers import AutoProcessor

        from alohamini.policies.gr00t_n17.processor_gr00t_n17 import GR00TN17Processor

        processor = GR00TN17Processor(
            config,
            stats,
            AutoProcessor.from_pretrained(assets, use_fast=False),
            "cpu",
            SimpleNamespace(training=False),
        )
    elif kind == "spirit":
        from alohamini.policies.spirit.processor_spirit import SpiritProcessor

        processor = SpiritProcessor(config, {}, "cpu")
    elif kind == "smolvla":
        from alohamini.policies.smolvla.processor_smolvla import SmolVLAProcessor

        processor = SmolVLAProcessor(config, stats, Tokenizer())
    elif kind == "pi05":
        from alohamini.policies.pi05.adapter import PI05BatchProcessor
        from alohamini.policies.pi05.processor_pi05 import PI05Processor

        processor = PI05BatchProcessor.__new__(PI05BatchProcessor)
        processor.config, processor.device = config, "cpu"
        processor.transform = PI05Processor(
            {k: {"q01": [-2.0] * 18, "q99": [3.0] * 18} for k in ("state", "actions")},
            Tokenizer(),
        )
    else:
        raise AssertionError(kind)
    return processor, config


@pytest.mark.parametrize("kind", ["smolvla", "pi05", "spirit", "gr00t_n17"])
def test_policy_image_adapter_accepts_equivalent_byte_and_float_pixels(kind, request):
    key = "observation.images.forward"
    compact = torch.arange(2 * 3 * 24 * 32).reshape(2, 3, 24, 32).to(torch.uint8)
    legacy = compact.float() / 255
    assets = request.getfixturevalue("groot_assets") if kind == "gr00t_n17" else None
    processor, config = make_processor(kind, (3, 24, 32), assets)
    extras = {
        "observation.state": torch.ones(2, 18),
        "action": torch.ones(2, 3, 18),
        "action_is_pad": torch.tensor([[False, False, True]] * 2),
        "task": ["pick", "pick"],
    }
    original_bytes = compact.clone()
    expected = processor({key: legacy, **extras})
    actual = processor({key: compact, **extras})
    assert_identical(actual, expected)
    assert torch.equal(compact, original_bytes)
    if kind == "smolvla":
        from alohamini.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        images, masks = SmolVLAPolicy.prepare_images(SimpleNamespace(config=config), actual)
        assert all(image.min() >= -1 and image.max() <= 1 for image in images)
        assert all(mask.all() for mask in masks)
    if kind == "pi05":
        assert actual["observation"].images["forward"].shape == (2, 3, 224, 224)
        for image in actual["observation"].images.values():
            assert image.min() >= -1 and image.max() <= 1


@pytest.mark.parametrize("kind", ["smolvla", "pi05", "spirit"])
@pytest.mark.parametrize("bad", [float("nan"), -0.1, 1.1])
def test_float_input_validation_is_not_relaxed(kind, bad):
    processor, _ = make_processor(kind, (3, 16, 16))
    batch = {
        "observation.state": torch.zeros(2, 18),
        "task": ["pick", "pick"],
        "observation.images.forward": torch.full((2, 3, 16, 16), bad),
    }
    with pytest.raises(ValueError, match="expected.*RGB"):
        processor(batch)

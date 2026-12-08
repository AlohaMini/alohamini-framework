"""Cross-rank JAM cache and image microbatch parity with an unsharded encoder."""

import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn

from alohamini.learning.sharding import sharding_units
from alohamini.policies.jam._vendor.layers import MLPAggregator, _ValidSyncBatchNorm
from alohamini.policies.jam._vendor.models import (
    JAM,
    DINOv3VisionBackbone,
    InstructionConditioner,
)


def tiny_encoders(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import DINOv3ViTConfig, PreTrainedTokenizerFast, SiglipTextConfig

    DINOv3ViTConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        attention_dropout=0.3,
        num_register_tokens=4,
        image_size=16,
        patch_size=8,
    ).save_pretrained(path / "vision")
    SiglipTextConfig(
        vocab_size=8,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=8,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=1,
    ).save_pretrained(path / "text")
    vocab = {w: i for i, w in enumerate(["[PAD]", "[EOS]", "[UNK]", "red", "blue", "green"])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]"
    ).save_pretrained(path / "text")


class EncoderCalls(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.core = JAM(
            DINOv3VisionBackbone(path / "vision", init_from_config_only=True),
            MLPAggregator(16, 16, max_num_views=1),
            None,
            InstructionConditioner(path / "text", 16, max_length=8, init_from_config_only=True),
        )
        self.core.vision_backbone.vision_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )

    def forward(self, frames, valid, text):
        spatial = self.core.encode_spatial_only(frames, chunk_size=2, valid_mask=valid)
        hidden, mask = self.core.encode_instruction([text], device=frames.device)
        return spatial.clone(), hidden[mask]


def check_sync_batch_norm(mesh, device, rank, world):
    from torch.distributed.fsdp import fully_shard

    torch.manual_seed(124)
    model = nn.Sequential(nn.Linear(4, 8), _ValidSyncBatchNorm(8), nn.Linear(8, 2))
    reference = deepcopy(model).to(device)
    for unit in sharding_units(model):
        fully_shard(unit, mesh=mesh, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, reshard_after_forward=False)
    model.to(device)
    for count in (2, 0 if rank == 0 else 3, 0):
        model.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        inputs = torch.randn(count, 4, device=device, requires_grad=True)
        ref_inputs = inputs.detach().requires_grad_()
        output, expected = model(inputs), reference(ref_inputs)
        torch.testing.assert_close(output, expected)
        output.square().sum().backward()
        expected.square().sum().backward()
        # Native SyncBatchNorm returns None on an empty rank; FSDP must still
        # participate in reductions with zeros for this layer and its input.
        for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
            grad = ref.grad.detach().clone() if ref.grad is not None else torch.zeros_like(ref)
            dist.all_reduce(grad)
            assert param.grad is not None
            torch.testing.assert_close(param.grad.full_tensor(), grad / world)
        assert inputs.grad is not None
        target = ref_inputs.grad if ref_inputs.grad is not None else torch.zeros_like(inputs)
        torch.testing.assert_close(inputs.grad, target)
        for actual, expected in zip(model[1].buffers(), reference[1].buffers(), strict=True):
            torch.testing.assert_close(actual, expected)


def worker(path, device_type):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    rank = int(os.environ["LOCAL_RANK"])
    if device_type == "cuda":
        torch.cuda.set_device(rank)
    device = torch.device(device_type, rank) if device_type == "cuda" else torch.device("cpu")
    dist.init_process_group("nccl" if device_type == "cuda" else "gloo")
    world = dist.get_world_size()
    mesh = init_device_mesh(device_type, (world,))
    torch.manual_seed(17)
    model = EncoderCalls(path)
    reference = deepcopy(model).to(device)
    for unit in sharding_units(model, ("DINOv3ViTLayer",)):
        fully_shard(unit, mesh=mesh, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, reshard_after_forward=False)
    model.to(device)
    vision, text = model.core.vision_backbone.vision_model, model.core.instruction_conditioner
    calls = []
    rng_state = torch.cuda.get_rng_state if device_type == "cuda" else torch.get_rng_state
    vision.register_forward_pre_hook(lambda *_: calls.append("vision"))
    text.encoder.register_forward_pre_hook(lambda *_: calls.append("text"))

    torch.manual_seed(71 + rank)
    frames = torch.rand(1, 4, 1, 3, 16, 16, device=device)
    # Warm both caches, then hit on one rank and miss on its peer. Include
    # zero local frames, globally empty images and no-grad validation.
    for step, (task, valid_count, expected_images, expected_text) in enumerate(
        (
            ("red", 4, 2, 1),
            ("blue" if rank else "red", 4 if rank else 0, 2, 1),
            ("red", 0, 1, 0),
            ("green" if rank else "red", 4 if rank else 1, 2, 1),
        )
    ):
        calls.clear()
        training = step < 3
        model.train(training)
        reference.train(training)
        model.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        valid = torch.arange(4, device=device)[None] < valid_count
        with torch.set_grad_enabled(training):
            seed = 100 + step + rank
            torch.manual_seed(seed)
            before = rng_state()
            actual = model(frames, valid, task)
            rng = rng_state()
            torch.manual_seed(seed)
            expected = reference(frames, valid, task)
            assert torch.equal(rng, rng_state())
            if training and valid_count:
                assert not torch.equal(before, rng)
            for output, target in zip(actual, expected, strict=True):
                torch.testing.assert_close(output, target)
            assert calls.count("vision") == expected_images
            assert calls.count("text") == expected_text
            assert text._frozen_text_cache.keys() == (
                reference.core.instruction_conditioner._frozen_text_cache.keys()
            )
            if training:
                sum(out.square().mean() for out in actual).backward()
                sum(out.square().mean() for out in expected).backward()
                for a, b in (
                    (
                        vision.embeddings.patch_embeddings.weight,
                        reference.core.vision_backbone.vision_model.embeddings.patch_embeddings.weight,
                    ),
                    (
                        text.token_proj[1].weight,
                        reference.core.instruction_conditioner.token_proj[1].weight,
                    ),
                ):
                    target = b.grad.detach().clone()
                    dist.all_reduce(target)
                    torch.testing.assert_close(
                        a.grad.full_tensor(), target / world, rtol=1e-4, atol=2e-5
                    )
    if device_type == "cuda":
        check_sync_batch_norm(mesh, device, rank, world)
    dist.destroy_process_group()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sharded_encoder_calls_and_gradients(tmp_path, device):
    if device == "cuda" and torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA devices")
    tiny_encoders(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "-m",
            "tests.policies.test_jam_distributed",
            str(tmp_path),
            device,
        ],
        text=True,
        capture_output=True,
        timeout=120,
        env={**os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])

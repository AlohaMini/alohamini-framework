"""Real FSDP collectives when action targets or decoding lengths differ across ranks."""

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from alohamini.learning.data import AlohaMiniDataset
from alohamini.learning.loading import collate_samples
from alohamini.learning.sharding import prepare_sharded_model, sharding_units


def shard(model, recipe, mesh):
    from torch.distributed.fsdp import (
        MixedPrecisionPolicy,
        fully_shard,
        register_fsdp_forward_method,
    )

    compute = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    if mesh.device_type == "cuda":
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        prepare_sharded_model(model, optimizer, preferred=recipe.fsdp_classes, mp_policy=compute)
    else:
        # The trainer prepares FSDP on CUDA. Exercise the same branch collectives
        # on a Gloo CPU mesh in environments without two GPUs.
        fp32 = MixedPrecisionPolicy(
            param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False
        )
        for unit in sharding_units(model, recipe.fsdp_classes):
            policy = fp32 if getattr(unit, "_fsdp_keep_fp32", False) else compute
            fully_shard(unit, mesh=mesh, mp_policy=policy)
        fully_shard(model, mesh=mesh, mp_policy=compute, reshard_after_forward=False)
    register_fsdp_forward_method(model, "predict_action_chunk")
    assert model.has_sharded_peers


def fineart(root, recording, mesh, device, patch):
    from alohamini.policies.fineart_vla.adapter import FineARTVLAAlgorithm
    from tests.datasets.test_language_data import annotated_v3
    from tests.policies.test_fineart_vla import tiny_options

    recipe = FineARTVLAAlgorithm()
    options = tiny_options(root / "fineart", patch)
    data = AlohaMiniDataset(
        annotated_v3(recording, root / "annotated"),
        episodes=[0],
        state="recorded",
        allow_unannotated=True,
        image_size=(32, 32),
        **recipe.sample_spec(options),
    )
    options.update(input_features=data.input_features, output_features=data.output_features)
    model = recipe.build(options)
    batch = recipe.processor(model, recipe.statistics(data), device)(collate_samples([data[0]]))
    batch["predict_actions"].fill_(dist.get_rank() == 1)
    shard(model, recipe, mesh)
    with torch.autocast(device.type, torch.bfloat16):
        loss, terms = model(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert (terms["flow_loss"].item() > 0) == (dist.get_rank() == 1)
    grad = model.network.action_out_proj.weight.grad.full_tensor()
    assert torch.isfinite(grad).all() and grad.abs().max() > 0


def pi0_fast(root, mesh, device, patch):
    from alohamini.policies.pi0_fast.adapter import PI0FastAlgorithm
    from tests.policies.test_pi0_fast import tiny_options

    recipe = PI0FastAlgorithm()
    model = recipe.build(
        dict(
            **tiny_options(root / "fast", patch),
            input_features={
                "observation.state": {"type": "STATE", "shape": [18]},
                "observation.images.forward": {"type": "VISUAL", "shape": [3, 224, 224]},
            },
            output_features={"action": {"type": "ACTION", "shape": [18]}},
        )
    ).eval()
    obs = SimpleNamespace(
        images={"forward": torch.rand(1, 3, 224, 224, device=device)},
        image_masks={"forward": torch.ones(1, dtype=torch.bool, device=device)},
        tokenized_prompt=torch.tensor([[1, 4, 5]], device=device),
        tokenized_prompt_mask=torch.ones(1, 3, dtype=torch.bool, device=device),
    )
    shard(model, recipe, mesh)
    # Inspect generated tokens before the codec. A deliberately short sequence
    # has no physical action to decode, but still exercises the real LM head and KV.
    model._decoder = SimpleNamespace(sp=SimpleNamespace(eos_id=lambda: 2), decode=lambda t, **kw: t)
    calls = []

    def select_token(_, args, logits):
        calls.append(True)
        logits.zero_()
        logits[:, 2 if dist.get_rank() == 0 or len(calls) == 3 else 3] = 1
        return logits

    with model.network.paligemma.lm_head.register_forward_hook(select_token):
        with torch.no_grad(), torch.autocast(device.type, torch.bfloat16):
            tokens = model.predict_action_chunk({"observation": obs})
    assert tokens == ([[2]] if not dist.get_rank() else [[3, 3, 2]])
    assert len(calls) == 3


def g05(root, recording, mesh, device, patch):
    from alohamini.policies.g05.tokenizer_g05 import G05_RUNTIME_PREDICT_COT
    from tests.policies.test_g05 import assembled

    recipe, _, data, stats, model = assembled(recording, root / "g05")
    batch = recipe.processor(model, stats, device)(collate_samples([data[0]]))
    batch[G05_RUNTIME_PREDICT_COT] = True
    model.eval()
    eos = model.backend.processor.eos_token_id
    calls = []

    def select_token(logits, *args):
        calls.append(True)
        token = eos if not dist.get_rank() or len(calls) == 3 else 8
        return logits.new_full((len(logits),), token, dtype=torch.long)

    patch.setattr(model.backend, "_sample_next_token", select_token)
    shard(model, recipe, mesh)
    with torch.no_grad(), torch.autocast(device.type, torch.bfloat16):
        actions = model.predict_action_chunk(batch)
    assert actions.isfinite().all() and actions.shape[0] == 1
    assert len(calls) == (3 if dist.get_rank() else 1)


def worker(root, device_type):
    from torch.distributed.device_mesh import init_device_mesh

    from tests.training.test_native_learning import recording

    if device_type == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        # BF16 convolution backward is unavailable on some oneDNN CPU targets.
        torch.backends.mkldnn.enabled = False
    device = torch.device(device_type)
    dist.init_process_group(
        "gloo" if device_type == "cpu" else "nccl", timeout=timedelta(seconds=60)
    )
    try:
        mesh = init_device_mesh(device_type, (dist.get_world_size(),))
        root = root / f"rank-{dist.get_rank()}"
        root.mkdir()
        torch.manual_seed(81)
        data = recording.__wrapped__(root, frames=12)
        with pytest.MonkeyPatch.context() as patch:
            fineart(root, data, mesh, device, patch)
        with pytest.MonkeyPatch.context() as patch:
            pi0_fast(root, mesh, device, patch)
        with pytest.MonkeyPatch.context() as patch:
            g05(root, data, mesh, device, patch)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unequal_action_targets_and_early_stops(tmp_path, device):
    if device == "cuda" and torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA devices")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "-m",
            "tests.policies.test_sharded_branches",
            str(tmp_path),
            device,
        ],
        env={**os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"},
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])

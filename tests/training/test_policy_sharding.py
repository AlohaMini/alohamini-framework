"""FSDP2 on reduced real policies; GPU workers use local assets only."""

import copy
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from alohamini.learning.sharding import sharding_units


def _buffer_worker(rank, rendezvous, backend, device_type):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from alohamini.learning.buffers import synchronize_persistent_buffers
    from alohamini.learning.ema import EMAManager
    from alohamini.learning.execution import Execution

    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2")
    device = torch.device("cpu") if device_type == "cpu" else torch.device(device_type, rank)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group("gloo" if device.type == "cpu" else "nccl",
                            init_method=rendezvous, rank=rank, world_size=2)
    try:
        model = torch.nn.Sequential(
            torch.nn.BatchNorm1d(2), torch.nn.BatchNorm1d(2, track_running_stats=False)
        ).to(device)
        model.register_buffer("codebook", torch.zeros(3, 4, device=device).T)
        origin = torch.arange(3, device=device) + rank
        # The writer's rows differ and cannot fit in the receiver's shared row.
        mixed = origin.expand(5, -1) if rank else torch.arange(15, device=device).reshape(5, 3)
        model.register_buffer("mixed_layout", mixed)
        model.register_buffer("rank_cache", torch.tensor(rank, device=device), persistent=False)
        model.register_buffer("ignored", torch.tensor(rank, device=device))
        model._ddp_params_and_buffers_to_ignore = {"ignored"}
        if backend == "fsdp2":
            from torch.distributed.tensor import DTensor, Replicate, Shard

            mesh = init_device_mesh(device_type, (2,))
            fully_shard(model, mesh=mesh)
            with pytest.raises(ValueError, match="mixed_layout.*different expanded dimensions"):
                synchronize_persistent_buffers(model, device)
            del model.mixed_layout
            model.register_buffer("expanded", origin.expand(4, -1))
            for name, placement in (("replica", Replicate()), ("shard", Shard(0))):
                model.register_buffer(
                    name, DTensor.from_local(torch.tensor([rank], device=device), mesh, [placement])
                )
        else:
            execution = Execution(device_type)
            with pytest.raises(ValueError, match="mixed_layout.*different expanded dimensions"):
                execution.prepare(model, torch.optim.SGD(model.parameters(), lr=0.1))
            del model.mixed_layout
            model.register_buffer("expanded", origin.expand(4, -1))
            wrapped, _ = execution.prepare(model, torch.optim.SGD(model.parameters(), lr=0.1))
            torch.testing.assert_close(origin, torch.arange(3, device=device))
            origin.add_(rank + 2)
            wrapped(torch.ones(3, 2, device=device))
            torch.testing.assert_close(origin, torch.arange(3, device=device) + 2)
            assert model._ddp_params_and_buffers_to_ignore == {"ignored"}
        # This state is intentionally CPU-resident, including in the NCCL test.
        # Preserve the FP64 bit beyond single-precision resolution.
        model.register_buffer("cpu_stat", torch.tensor(1 + 2**-40 + rank, dtype=torch.float64))
        model[0].running_mean.fill_(rank + 3)
        model[0].running_var.fill_(rank + 4)
        model[0].num_batches_tracked.fill_(rank + 5)
        model.codebook.fill_(rank + 6)
        model.expanded[0].fill_(rank + 7)
        ema = EMAManager(model, {"enable": True})
        model[0].running_mean.fill_(rank + 8)
        model.expanded[0].fill_(rank + 9)
        model.rank_cache.fill_(rank + 1)
        if backend == "fsdp2":
            synchronize_persistent_buffers(model, device, ema=ema)
            assert ema.buffers["0.running_mean"].tolist() == [3, 3]
            assert (ema.buffers["expanded"] == 7).all()
            assert model.replica.to_local().item() == 0 and model.shard.to_local().item() == rank
        else:
            execution.synchronize_evaluation_buffers(model)
        assert model[0].running_mean.tolist() == [8, 8]
        assert model[0].running_var.tolist() == [4, 4]
        assert model[0].num_batches_tracked.item() == 5
        assert (model.codebook == 6).all()
        assert model.expanded.stride(0) == 0 and model.expanded.data_ptr() == origin.data_ptr()
        assert (origin == 9).all()
        assert model.cpu_stat.item() == 1 + 2**-40
        assert model.rank_cache.item() == rank + 1 and model.ignored.item() == rank
        with ema.average_parameters(model):
            assert (origin == (7 if backend == "fsdp2" else rank + 7)).all()
        assert (origin == 9).all()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["ddp", "fsdp2"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_distributed_eval_uses_exported_buffers(tmp_path, backend, device):
    if device == "cuda" and torch.cuda.device_count() < 2:
        pytest.skip("NCCL verification requires two visible GPUs")
    torch.multiprocessing.spawn(
        _buffer_worker, args=((tmp_path / "store").as_uri(), backend, device), nprocs=2
    )


def test_sharding_units_preserve_functional_attention_and_shared_weights():
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = torch.nn.MultiheadAttention(8, 2, batch_first=True)
            self.embed = torch.nn.Embedding(16, 8)
            self.head = torch.nn.Linear(8, 16, bias=False)
            self.head.weight = self.embed.weight

    model = Network()
    units = sharding_units(model)
    assert units == [model.attention]
    assert model.attention.out_proj not in units


def test_sharding_units_preserve_declared_mixed_dtype_blocks():
    class CustomNorm(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(width, dtype=torch.float32))

        def forward(self, x):
            return x * self.weight.to(x.dtype)

    class DeclaredBlock(torch.nn.Module):
        def __init__(self, width=8):
            super().__init__()
            self.norm = CustomNorm(width)
            self.proj1 = torch.nn.Linear(width, width, dtype=torch.bfloat16)
            self.proj2 = torch.nn.Linear(width, width, dtype=torch.bfloat16)

        def forward(self, x):
            return self.proj2(self.proj1(self.norm(x)))

    class UndeclaredNormBlock(torch.nn.Module):
        def __init__(self, width=8):
            super().__init__()
            self.norm = torch.nn.LayerNorm(width, dtype=torch.float32)
            self.proj1 = torch.nn.Linear(width, width, dtype=torch.bfloat16)
            self.proj2 = torch.nn.Linear(width, width, dtype=torch.bfloat16)

    class Stacked(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([DeclaredBlock() for _ in range(3)])

    stacked = Stacked()
    units = sharding_units(stacked, preferred=("DeclaredBlock", "CustomNorm"))
    assert [type(u).__name__ for u in units] == ["CustomNorm", "DeclaredBlock"] * 3
    assert all(not isinstance(u, torch.nn.Linear) for u in units)
    stacked.float()
    stacked.blocks[1].norm._fsdp_keep_fp32 = True
    units = sharding_units(stacked, preferred=("DeclaredBlock",))
    assert set(units) == {stacked.blocks[1].norm, *stacked.blocks}
    assert units.index(stacked.blocks[1].norm) < units.index(stacked.blocks[1])

    class StackedImplicit(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([UndeclaredNormBlock() for _ in range(2)])

    units_implicit = sharding_units(StackedImplicit(), preferred=("UndeclaredNormBlock",))
    assert [type(u).__name__ for u in units_implicit] == ["LayerNorm", "UndeclaredNormBlock"] * 2


@pytest.mark.parametrize(
    "version,sync,ranks,accumulation,storage,gather,reduce,rejected",
    [
        ("2.14.0", "step", 2, 2, torch.float32, torch.bfloat16, torch.float32, True),
        ("2.14.0", "step", 2, None, torch.bfloat16, None, torch.float32, True),
        ("2.15.0+cu132", "step", 2, 2, torch.float32, torch.bfloat16, torch.float32, False),
        ("2.14.0", "microbatch", 2, 2, torch.float32, torch.bfloat16, torch.float32, False),
        ("2.14.0", "step", 1, 2, torch.float32, torch.bfloat16, torch.float32, False),
        ("2.14.0", "step", 2, 1, torch.float32, torch.bfloat16, torch.float32, False),
        ("2.14.0", "step", 2, 2, torch.float32, torch.bfloat16, torch.bfloat16, False),
        ("2.14.0", "step", 2, 2, torch.float32, None, torch.float32, False),
        ("2.14.0", "step", 2, 2, torch.float32, None, None, False),
    ],
)
def test_fsdp_grad_sync_checks_torch_version_before_sharding(
    monkeypatch, version, sync, ranks, accumulation, storage, gather, reduce, rejected
):
    from torch.distributed.fsdp import MixedPrecisionPolicy

    from alohamini.learning.execution import Execution

    model = torch.nn.Linear(2, 2, dtype=storage)
    model.name = "act"
    model.frozen = torch.nn.Parameter(torch.ones(2, dtype=torch.float16), requires_grad=False)
    execution = Execution.__new__(Execution)
    execution.sharded = True
    execution.fsdp_grad_sync = sync
    execution.world_size = ranks
    execution.fsdp_precision = MixedPrecisionPolicy(param_dtype=gather, reduce_dtype=reduce)
    execution.fsdp_reshard_after_forward = True
    execution.accelerator = SimpleNamespace(is_main_process=False)
    monkeypatch.setattr(torch, "__version__", version)

    class ReachedSharding(Exception):
        pass

    def reach_sharding(*args, **kwargs):
        raise ReachedSharding

    monkeypatch.setattr("alohamini.learning.sharding.prepare_sharded_model", reach_sharding)
    if rejected:
        with pytest.raises(ValueError, match=r"requires PyTorch 2\.15.*fsdp_grad_sync=microbatch"):
            execution.prepare(model, None, gradient_accumulation_steps=accumulation)
    else:
        with pytest.raises(ReachedSharding):
            execution.prepare(model, None, gradient_accumulation_steps=accumulation)


@pytest.mark.parametrize("scope", [False, "direct", True])
def test_effective_gather_dtypes_include_explicit_fp32_units(scope):
    from alohamini.learning.sharding import gathered_parameter_dtypes

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    model.register_parameter("scale", torch.nn.Parameter(torch.ones(4)))
    model._fsdp_keep_fp32 = scope
    model[1]._fsdp_keep_fp32 = True
    dtypes = dict(gathered_parameter_dtypes(model, torch.bfloat16))
    assert dtypes[model.scale] == (torch.float32 if scope else torch.bfloat16)
    assert dtypes[model[0].weight] == (torch.float32 if scope is True else torch.bfloat16)
    assert dtypes[model[1].weight] == torch.float32


def _device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _device(v, device) for k, v in value.items()}
    if isinstance(value, SimpleNamespace):
        return SimpleNamespace(**_device(vars(value), device))
    return value


def _model(kind, root, patch, *, recipe="flow", mode="full", dtype="float32"):
    from alohamini.policies.registry import algorithm

    if kind in ("cdp", "dit_policy", "multi_task_dit"):
        from tests.training.test_native_learning import recording

        data_root = root / "data"
        data_root.mkdir()
        data = recording.__wrapped__(data_root)
        if kind == "multi_task_dit":
            from tests.policies.test_multi_task_dit import data_and_model, dit_options

            _, _, model, _, batch = data_and_model(data, dit_options(root))
        else:
            from tests.policies.test_cdp_dit_policy import data_and_model

            _, _, model, _, batch = data_and_model(data, kind)
        return model, batch
    if kind == "pi05":
        from tests.policies.test_pi05_ki import batch, tiny_model

        factory = tiny_model.__wrapped__(patch)
        tokenizer = root / "tokenizer.model"
        tokenizer.write_text("unused test asset")
        fast = root / "fast"
        fast.mkdir(exist_ok=True)
        for name in ("tokenizer.json", "processor_config.json"):
            (fast / name).write_text("{}")
        model = factory(
            training_recipe=recipe,
            finetuning_mode=mode,
            num_inference_steps=2,
            tokenizer_path=str(tokenizer),
            fast_tokenizer_path=str(fast),
        )
        if dtype == "bfloat16":
            model.network.paligemma_with_expert.to_bfloat16_for_selected_params(dtype)
            # LoRA adapters and action projections retain their intended FP32 dtype.
            for name, param in model.named_parameters():
                if name.endswith((".lora_A", ".lora_B")):
                    param.data = param.data.float()
        return model, batch()
    if kind == "smolvla":
        from tests.policies.test_smolvla import batch, options, tiny_assets

        assets = root / "smol-assets"
        assets.mkdir(exist_ok=True)
        return algorithm(kind).build(options(tiny_assets.__wrapped__(assets))), batch()
    if kind in ("act", "am_act"):
        from tests.training.test_native_learning import batch, model_options

        return algorithm(kind).build(model_options()), batch()
    from tests.policies.test_diffusion_fastwam import (
        diffusion_options,
        fake_frozen_assets,
        fastwam_options,
    )

    if kind == "diffusion":
        return algorithm(kind).build(diffusion_options()), {
            "observation.images.forward": torch.rand(2, 2, 3, 32, 32),
            "observation.state": torch.rand(2, 2, 18),
            "action": torch.rand(2, 8, 18),
            "action_is_pad": torch.zeros(2, 8, dtype=torch.bool),
        }
    if kind == "fastwam":
        fake_frozen_assets(patch)
        return algorithm(kind).build(fastwam_options()), {
            "video": torch.rand(2, 3, 5, 32, 64),
            "context": torch.rand(2, 4, 16),
            "context_mask": torch.ones(2, 4, dtype=torch.bool),
            "observation.state": torch.rand(2, 18),
            "action": torch.rand(2, 4, 18),
            "action_is_pad": torch.zeros(2, 4, dtype=torch.bool),
        }
    raise AssertionError(kind)


def _worker(root, case):
    from alohamini.learning.ema import EMAManager
    from alohamini.learning.execution import Execution
    from alohamini.policies.registry import algorithm

    kind, recipe, mode, dtype = case.split(":")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    execution = Execution("cuda", backend="fsdp2")
    local = root / f"rank-{execution.rank}"
    local.mkdir(parents=True, exist_ok=True)
    succeeded = False

    def export_and_load(path, state, reference):
        path.mkdir()
        manifest = {
            "format": "alohamini-policy",
            "version": 1,
            "kind": kind,
            "config": asdict(model.config),
        }
        algorithm(kind).save(path, model, manifest, model_state=state)
        (path / "policy.json").write_text(json.dumps(manifest))
        algorithm(kind).load(path, reference)

    try:
        with pytest.MonkeyPatch.context() as patch:
            torch.manual_seed(104)
            model, batch = _model(kind, local, patch, recipe=recipe, mode=mode, dtype=dtype)
            reference = copy.deepcopy(model).to(execution.device)
            optimizer = torch.optim.AdamW(model.get_optim_params(), lr=1e-4)
            ref_optimizer = torch.optim.AdamW(reference.get_optim_params(), lr=1e-4)
            wrapped, optimizer = execution.prepare(model, optimizer)
            assert any(hasattr(p, "placements") for p in model.parameters())
            ema = EMAManager(model, {"enable": True, "decay": 0.9})
            ref_ema = EMAManager(reference, {"enable": True, "decay": 0.9})
            batch = _device(batch, execution.device)
            torch.manual_seed(208)
            ref_loss, _ = reference(batch)
            ref_loss.backward()
            ref_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1)
            ref_optimizer.step()
            ref_ema.update(reference)
            torch.manual_seed(208)
            metrics = execution.update(
                wrapped,
                [batch],
                optimizer,
                1,
                lambda x: x,
                reduction=algorithm(kind).loss_counts,
                ema=ema,
            )
            assert metrics["loss"] == pytest.approx(ref_loss.item(), rel=2e-3, abs=2e-4)
            assert metrics["grad_norm"] == pytest.approx(
                ref_norm.item(),
                rel=0.02 if dtype == "bfloat16" else 2e-3,
            )
            assert all(values["step"].item() == 1 for values in optimizer.state.values())
            tolerance = (
                {"rtol": 0.03, "atol": 3e-4}
                if dtype == "bfloat16"
                else {"rtol": 1e-4, "atol": 1e-6}
            )
            state = execution.accelerator.get_state_dict(wrapped)
            if execution.main:
                for name, expected in reference.state_dict().items():
                    torch.testing.assert_close(state[name], expected.cpu(), **tolerance)
                export_and_load(local / "export", state, reference)
                for name, loaded in reference.state_dict().items():
                    torch.testing.assert_close(loaded.cpu(), state[name], rtol=0, atol=0)
            execution.barrier()
            inference = dict(batch)
            if kind == "fastwam":
                inference["input_image"] = batch["video"][:, :, 0]
            # Exercise registered non-forward methods and invalidate gathered EMA
            # weights before restoring online shards (including the retained root).
            with ema.average_parameters(model), torch.no_grad():
                ema_state = execution.accelerator.get_state_dict(wrapped)
                if execution.main:
                    with ref_ema.average_parameters(reference):
                        for name, expected in reference.state_dict().items():
                            torch.testing.assert_close(
                                ema_state[name],
                                expected.cpu(),
                                rtol=0.03,
                                atol=3e-4,
                            )
                    export_and_load(local / "export-ema", ema_state, reference)
                torch.manual_seed(310)
                predicted = wrapped.predict_action_chunk(inference)
                assert predicted.isfinite().all()
                if execution.main:
                    reference.eval()
                    torch.manual_seed(310)
                    expected = reference.predict_action_chunk(inference)
                    torch.testing.assert_close(predicted, expected, rtol=0.03, atol=3e-4)
            restored = execution.accelerator.get_state_dict(wrapped)
            if execution.main:
                for name in state:
                    torch.testing.assert_close(restored[name], state[name], rtol=0, atol=0)
            execution.distributed_checkpoint(root / "distributed", wrapped, optimizer, ema=ema)
            before = {
                name: value.detach().to_local().clone() for name, value in model.named_parameters()
            }
            ema_before = {name: p.to_local().clone() for name, p in ema.parameters.items()}
            optimizer_before = copy.deepcopy(optimizer.state_dict())
            torch.manual_seed(412)
            execution.update(
                wrapped,
                [batch],
                optimizer,
                1,
                lambda x: x,
                reduction=algorithm(kind).loss_counts,
                ema=ema,
            )
            continued = execution.accelerator.get_state_dict(wrapped)
            ema_continued = {name: p.to_local().clone() for name, p in ema.parameters.items()}
            execution.distributed_checkpoint(
                root / "distributed",
                wrapped,
                optimizer,
                load=True,
                ema=ema,
            )
            assert ema.num_updates == 1
            for name, value in model.named_parameters():
                torch.testing.assert_close(
                    value.to_local(),
                    before[name],
                    rtol=0,
                    atol=0,
                    msg=name,
                )
            for name, expected in ema_before.items():
                torch.testing.assert_close(
                    ema.parameters[name].to_local(),
                    expected,
                    rtol=0,
                    atol=0,
                    msg="EMA " + name,
                )
            for key, values in optimizer.state_dict()["state"].items():
                for name, value in values.items():
                    expected = optimizer_before["state"][key][name]
                    if hasattr(value, "to_local"):
                        value, expected = value.to_local(), expected.to_local()
                    torch.testing.assert_close(
                        value,
                        expected,
                        rtol=0,
                        atol=0,
                        msg=lambda detail, key=key, name=name: f"optimizer {key}.{name}: {detail}",
                    )
            torch.manual_seed(412)
            execution.update(
                wrapped,
                [batch],
                optimizer,
                1,
                lambda x: x,
                reduction=algorithm(kind).loss_counts,
                ema=ema,
            )
            resumed = execution.accelerator.get_state_dict(wrapped)
            assert ema.num_updates == 2
            for name, expected in ema_continued.items():
                torch.testing.assert_close(
                    ema.parameters[name].to_local(),
                    expected,
                    rtol=0,
                    atol=0,
                )
            if execution.main:
                for name in continued:
                    torch.testing.assert_close(resumed[name], continued[name], rtol=0, atol=0)
            if kind == "pi05" and recipe == "ki" and mode == "full":

                def gradient(module):
                    values = [
                        p.grad.to_local().float().abs().sum()
                        for p in module.parameters()
                        if p.grad is not None
                    ]
                    return sum(values).item() if values else 0

                combined = model.network.paligemma_with_expert
                for flow_only in (True, False):
                    model.zero_grad(set_to_none=True)
                    model.config.flow_loss_weight = float(flow_only)
                    model.config.fast_loss_weight = float(not flow_only)
                    loss, _ = wrapped(batch)
                    execution.accelerator.backward(loss)
                    assert (gradient(combined.paligemma) == 0) == flow_only
                    assert (gradient(combined.gemma_expert) > 0) == flow_only
                model.config.flow_loss_weight = model.config.fast_loss_weight = 1.0
                model.zero_grad(set_to_none=True)
            if execution.main:
                (root / "result.json").write_text(
                    json.dumps({"case": case, "passed": True, **metrics})
                )
            execution.barrier()
            succeeded = True
    finally:
        # A failed rank must exit immediately so torchrun can stop its peers;
        # Accelerate.end_training() includes a collective barrier.
        if succeeded:
            execution.close()


@pytest.mark.parametrize(
    "case",
    [
        "act:flow:full:float32",
        "am_act:flow:full:float32",
        "diffusion:flow:full:float32",
        "cdp:flow:full:float32",
        "dit_policy:flow:full:float32",
        "multi_task_dit:flow:full:float32",
        "fastwam:flow:full:float32",
        "smolvla:flow:full:float32",
        "pi05:flow:full:float32",
        "pi05:ki:a:float32",
        "pi05:ki:c:float32",
        "pi05:ki:d:float32",
        "pi05:flow:b:float32",
        "pi05:ki:a:bfloat16",
        "pi05:ki:full:bfloat16",
    ],
)
def test_cuda_fsdp_policy_update(tmp_path, case):
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA devices")
    env = dict(
        os.environ,
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "-m", "tests.training.test_policy_sharding",
            str(tmp_path),
            case,
        ],
        env=env,
        stdout=subprocess.PIPE,
        cwd=Path(__file__).resolve().parents[2],
        stderr=subprocess.STDOUT,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout
    assert json.loads((tmp_path / "result.json").read_text())["passed"]


def _single_gpu_fsdp_options_worker():
    from alohamini.learning.execution import Execution
    from alohamini.learning.sharding import prepare_sharded_model

    class Norm(torch.nn.Module):
        _fsdp_keep_fp32 = True

        def __init__(self, d):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(d, dtype=torch.float32))

        def forward(self, x):
            assert self.weight.dtype == torch.float32
            return x * self.weight.to(x.dtype)

    class Block(torch.nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.norm = Norm(d)
            self.lin1 = torch.nn.Linear(d, d, dtype=torch.bfloat16)
            self.lin2 = torch.nn.Linear(d, d, dtype=torch.bfloat16)

        def forward(self, x):
            return self.lin2(self.lin1(self.norm(x)))

    class TinyStacked(torch.nn.Module):
        name = "tiny_stacked"

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block() for _ in range(3)])

        def forward(self, batch):
            x = batch["x"]
            for block in self.blocks:
                x = block(x)
            loss = x.float().square().mean()
            return loss * batch.get("_w", 1.0), {"loss": loss.detach()}

    execution = Execution(
        "cuda",
        "bfloat16",
        "fsdp2",
        fsdp_gather_dtype="compute",
        fsdp_reduce_dtype="compute",
        fsdp_reshard_after_forward=False,
    )
    try:
        model = TinyStacked()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model = prepare_sharded_model(
            model,
            optimizer,
            preferred=("Block", "Norm"),
            mp_policy=execution.fsdp_precision,
            reshard_after_forward=execution.fsdp_reshard_after_forward,
        )
        norm_precision = model.blocks[0].norm._get_fsdp_state()._mp_policy
        assert norm_precision.param_dtype == torch.float32
        assert norm_precision.reduce_dtype == torch.bfloat16
        wrapped, optimizer = execution.accelerator.prepare(model, optimizer)
        batches = [
            {"x": torch.randn(2, 16, device=execution.device, dtype=torch.bfloat16)},
            {"x": torch.randn(2, 16, device=execution.device, dtype=torch.bfloat16)},
        ]
        result = execution.update(
            wrapped,
            batches,
            optimizer,
            1.0,
            lambda b: dict(b),
            reduction=lambda b: {"_w": len(b["x"])},
        )
        assert result["optimizer_step"] and result["loss"] > 0
        # A non-finite loss must raise without updating the weights.
        before = [p.detach().to_local().clone() for p in model.parameters()]
        nan_batches = [
            {"x": torch.full((2, 16), float("nan"), device=execution.device, dtype=torch.bfloat16)}
        ]
        with pytest.raises(RuntimeError, match="Non-finite loss"):
            execution.update(
                wrapped,
                nan_batches,
                optimizer,
                1.0,
                lambda b: dict(b),
                reduction=lambda b: {"_w": len(b["x"])},
            )
        for after, expected in zip(model.parameters(), before, strict=True):
            torch.testing.assert_close(after.to_local(), expected, rtol=0, atol=0)
    finally:
        execution.close()


def _run_fsdp_options_worker(argument, ranks):
    if torch.cuda.device_count() < ranks:
        pytest.skip(f"Requires {ranks} CUDA device(s)")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={ranks}",
            "-m",
            "tests.training.test_policy_sharding",
            argument,
        ],
        env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"),
        stdout=subprocess.PIPE,
        cwd=Path(__file__).resolve().parents[2],
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout


def test_cuda_single_rank_fsdp_options_and_nested_blocks():
    _run_fsdp_options_worker("--single-gpu-options", ranks=1)


def _mixed_precision_policy_update(kind):
    import math
    import tempfile

    from alohamini.learning.execution import Execution
    from alohamini.learning.loading import collate_samples
    from alohamini.learning.precision import apply_trainable_dtype
    from tests.training.test_native_learning import recording

    execution = Execution("cuda", "bfloat16", "fsdp2")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        dataset = recording.__wrapped__(root, frames=12 if kind == "cosmos3_nano" else 4)
        torch.manual_seed(47)
        if kind == "cosmos3_nano":
            from tests.policies.test_cosmos3 import build_data

            recipe, options, data = build_data(dataset, root / "assets")
        elif kind == "eo1":
            from tests.policies.test_eo1 import build_data

            recipe, options, data = build_data(dataset, root)
        elif kind == "vla_jepa":
            from tests.policies.test_vla_jepa import build_data, groot_assets

            recipe, options, data = build_data(dataset, groot_assets.__wrapped__(root))
        else:
            raise ValueError(kind)
        options["dtype"] = "bfloat16"
        model = apply_trainable_dtype(recipe.build(options), "float32")
        stats = recipe.statistics(data)
        processor = recipe.processor(model, stats, execution.device)
        counter = getattr(recipe, "make_loss_counter", None)
        reduction = counter(model.config, stats) if counter else recipe.loss_counts
        optimizer = torch.optim.AdamW(model.get_optim_params(), lr=1e-4)
        model, optimizer = execution.prepare(model, optimizer, gradient_accumulation_steps=1)
        assert any(hasattr(p, "placements") for p in model.parameters())
        batch = collate_samples([data[execution.rank], data[execution.rank + 1]])
        metrics = execution.update(model, [batch], optimizer, 1, processor, reduction=reduction)
        assert math.isfinite(metrics["loss"]) and 0 < metrics["grad_norm"] < float("inf")
        assert optimizer.state and all(
            state["step"].item() == 1 for state in optimizer.state.values()
        )
    execution.close()


@pytest.mark.parametrize("kind", ["cosmos3_nano", "eo1", "vla_jepa"])
def test_cuda_bfloat16_sharded_update_with_fp32_modules(kind):
    _run_fsdp_options_worker(f"--mixed-precision-{kind}", ranks=2)


def _assert_fsdp_grad_sync_parity(execution, prepare):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = torch.nn.Linear(8, 8)
            self.final_only = torch.nn.Linear(8, 8)

        def forward(self, x, is_final):
            value = self.shared(x)
            if is_final:
                value = value + self.final_only(x)
            return value

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = Block()
            self.first_only = torch.nn.Linear(8, 8)

        def forward(self, batch):
            x, is_final = batch["x"], batch["is_final"]
            value = self.block(x, is_final)
            if not is_final:
                value = value + self.first_only(x)
            loss = value.float().square().mean() * batch["_weight"]
            return loss, {}

    assert execution.world_size == 2
    torch.manual_seed(421)
    initial = TinyModel()
    generator = torch.Generator().manual_seed(998 + execution.rank)
    batches = [
        {
            "x": torch.rand(2 + execution.rank + index, 8, generator=generator).to(
                execution.device, dtype=torch.bfloat16
            ),
            "is_final": index == 1,
        }
        for index in range(2)
    ]

    def update(mode):
        execution.fsdp_grad_sync = mode
        model = copy.deepcopy(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        wrapped, optimizer = prepare(model, optimizer)

        def process(batch):
            if batch["is_final"]:
                # A single-rank test or an inactive step branch could match the
                # reference perfectly without ever deferring gradient sync.
                grad = model.block.shared.weight.grad
                assert (grad is None) == (mode == "step")
            return dict(batch)

        result = execution.update(
            wrapped,
            batches,
            optimizer,
            0.7,
            process,
            reduction=lambda batch: {"_weight": len(batch["x"])},
        )
        assert result["optimizer_step"]
        weights, moments = {}, {}
        for name, parameter in model.named_parameters():
            weights[name] = parameter.to_local().detach().clone()
            state = optimizer.state[parameter]
            assert state["step"].item() == 1
            moments[name] = {
                key: state[key].to_local().detach().clone() for key in ("exp_avg", "exp_avg_sq")
            }
        execution.accelerator.free_memory()
        return result, weights, moments

    reference, reference_weights, reference_moments = update("microbatch")
    result, weights, moments = update("step")
    assert result["loss"] == pytest.approx(reference["loss"], rel=1e-6)
    assert result["grad_norm"] == pytest.approx(reference["grad_norm"], rel=1e-5)
    torch.testing.assert_close(weights, reference_weights, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(moments, reference_moments, rtol=1e-5, atol=1e-7)


def _multi_gpu_fsdp_grad_sync_worker():
    from alohamini.learning.execution import Execution
    from alohamini.learning.sharding import prepare_sharded_model

    execution = Execution("cuda", "bfloat16", "fsdp2", fsdp_gather_dtype="compute")

    def prepare(model, optimizer):
        model = prepare_sharded_model(
            model, optimizer, preferred=("Block",), mp_policy=execution.fsdp_precision
        )
        return execution.accelerator.prepare(model, optimizer)

    _assert_fsdp_grad_sync_parity(execution, prepare)
    execution.close()


def test_cuda_fsdp_deferred_grad_sync_matches_microbatch_sync():
    _run_fsdp_options_worker("--multi-gpu-grad-sync", ranks=2)


if __name__ == "__main__":
    if sys.argv[1:] == ["--single-gpu-options"]:
        _single_gpu_fsdp_options_worker()
    elif sys.argv[1:] == ["--multi-gpu-grad-sync"]:
        _multi_gpu_fsdp_grad_sync_worker()
    elif sys.argv[1].startswith("--mixed-precision-"):
        _mixed_precision_policy_update(sys.argv[1].removeprefix("--mixed-precision-"))
    else:
        _worker(Path(sys.argv[1]), sys.argv[2])

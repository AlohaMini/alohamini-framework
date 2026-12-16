"""Real reduced XR1/LingBot dual-GPU update, export and optimizer restore."""

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch


def worker(root, kind, precision, gather, action_fp32):
    from alohamini.learning.execution import Execution
    from alohamini.policies.registry import algorithm
    from tests.policies.test_xiaomi_lingbot import model_batch, options

    torch.set_num_threads(2)
    execution = Execution("cuda", precision, "fsdp2", fsdp_gather_dtype=gather)
    completed = False
    try:
        torch.manual_seed(42)
        component = algorithm(kind)
        cfg = options(kind, root / f"assets-{execution.rank}")
        cfg["gradient_checkpointing"] = True
        if action_fp32:
            cfg["action_fp32"] = True
        model = component.build(cfg)
        optimizer = torch.optim.AdamW(model.get_optim_params(), lr=1e-4)
        model, optimizer = execution.prepare(model, optimizer)
        forward_dtypes = set()
        fp32_weights = {}
        fp32_outputs = {}
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                if getattr(module, "_fsdp_keep_fp32", False):
                    module.register_forward_pre_hook(
                        lambda layer, _, name=name:
                        fp32_weights.update({name: layer.weight.dtype})
                    )
                    module.register_forward_hook(
                        lambda layer, _, output, name=name:
                        fp32_outputs.update({name: output.dtype})
                    )
                else:
                    module.register_forward_pre_hook(
                        lambda layer, _: forward_dtypes.add(layer.weight.dtype)
                    )
        raw = model_batch(kind)

        def prepare(batch):
            def move(value):
                if isinstance(value, dict):
                    return {k: move(v) for k, v in value.items()}
                return value.to(execution.device) if torch.is_tensor(value) else value

            result = move(batch)
            if kind == "xiaomi_robotics1":
                result.pop("action_is_pad")
            return result

        for _ in range(3):
            result = execution.update(
                model, [raw], optimizer, 1.0, prepare, reduction=component.loss_counts
            )
            assert result["optimizer_step"] and result["grad_norm"] > 0
            assert {p.dtype for p in model.parameters()} == {torch.float32}
            for state in optimizer.state.values():
                assert state["exp_avg"].dtype == torch.float32
                assert state["exp_avg_sq"].dtype == torch.float32
        cast = (precision, gather) == ("bfloat16", "compute")
        assert forward_dtypes == {torch.bfloat16 if cast else torch.float32}
        if kind == "lingbot_vla_v2":
            routers = [name for name in fp32_outputs if name.endswith(".mlp.gate")]
            assert len(routers) == len(cfg["token_moe_layers"])
            assert len(fp32_outputs) == len(routers) + (5 if action_fp32 else 0)
            assert set(fp32_weights.values()) == set(fp32_outputs.values()) == {torch.float32}
        execution.distributed_checkpoint(root / "state", model, optimizer)
        saved = {n: p.to_local().clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            next(model.parameters()).add_(1)
        execution.distributed_checkpoint(root / "state", model, optimizer, load=True)
        for n, p in model.named_parameters():
            torch.testing.assert_close(p.to_local(), saved[n], rtol=0, atol=0)
        model.eval()
        with torch.no_grad(), execution.autocast():
            action = model.predict_action_chunk(prepare(raw))
        assert action.isfinite().all()
        state = execution.accelerator.get_state_dict(model)
        if execution.main:
            portable = root / "portable"
            portable.mkdir()
            manifest = {"config": asdict(model.config)}
            component.save(portable, model, manifest, state)
            restored = component.build(
                component.checkpoint_options(
                    portable, manifest["config"], "cpu", None, "checkpoint"
                )
            )
            component.load(portable, restored)
            for n, v in restored.state_dict().items():
                torch.testing.assert_close(v, state[n], rtol=0, atol=0)
            (root / "result.json").write_text(json.dumps(result))
        execution.barrier()
        completed = True
    finally:
        if completed:
            execution.close()


@pytest.mark.parametrize(
    ("kind", "precision", "gather", "action_fp32", "ranks"),
    [
        ("xiaomi_robotics1", "bfloat16", "compute", False, 2),
        ("xiaomi_robotics1", "none", "compute", False, 2),
        ("lingbot_vla_v2", "bfloat16", "compute", False, 2),
        ("lingbot_vla_v2", "bfloat16", "preserve", False, 2),
        ("lingbot_vla_v2", "bfloat16", "compute", True, 1),
        ("lingbot_vla_v2", "bfloat16", "compute", True, 2),
    ],
)
def test_fsdp_update_export_reload(tmp_path, kind, precision, gather, action_fp32, ranks):
    if torch.cuda.device_count() < ranks:
        pytest.skip(f"Requires {ranks} CUDA GPU(s)")
    with (tmp_path / "worker.log").open("wb") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={ranks}",
                "-m", "tests.policies.test_xiaomi_lingbot_distributed",
                str(tmp_path),
                kind,
                precision,
                gather,
                str(int(action_fp32)),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=Path(__file__).resolve().parents[2],
            start_new_session=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2"},
        )
        (tmp_path / "worker.pid").write_text(str(process.pid))
        try:
            result = process.wait(timeout=180)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=10)
            raise
    assert result == 0, (tmp_path / "worker.log").read_text()


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], bool(int(sys.argv[5])))

import json
from types import SimpleNamespace

import pytest
import torch

from alohamini.learning.training_state import load_training_checkpoint, prune_checkpoints


def completed(root, name):
    path = root / "checkpoints" / name
    (path / "training_state").mkdir(parents=True)
    (path / "training_state/state.pt").touch()
    (path / "pretrained_model").mkdir()
    (path / "pretrained_model/policy.json").write_text("{}")
    return path


def test_retention_preserves_pending_external_and_current_checkpoints(tmp_path):
    old = completed(tmp_path, "000001")
    current = completed(tmp_path, "000002")
    newer = completed(tmp_path, "000003")
    pending = completed(tmp_path, "000004.pending-test")
    partial = tmp_path / "checkpoints/000005"
    partial.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (tmp_path / "checkpoints/000000").symlink_to(external)
    (tmp_path / "checkpoints/last").symlink_to(current)
    prune_checkpoints(tmp_path, 1)
    assert not old.exists()
    for path in (current, newer, pending, partial, external):
        assert path.exists()
    (tmp_path / "checkpoints/last").unlink()
    (tmp_path / "checkpoint").symlink_to(newer / "pretrained_model")
    prune_checkpoints(tmp_path, 1)
    assert not current.exists()
    assert (tmp_path / "checkpoint/policy.json").is_file()


def test_retention_disabled_and_invalid_values_do_not_delete(tmp_path):
    path = completed(tmp_path, "000001")
    prune_checkpoints(tmp_path, None)
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            prune_checkpoints(tmp_path, value)
    assert path.exists()


def test_retention_cli():
    from alohamini.learning.train_config import parse_training_args

    config, _ = parse_training_args(
        ["--dataset.root=/tmp/data", "--output_dir=/tmp/run", "--keep_last_checkpoints=1"]
    )
    assert config["keep_last_checkpoints"] == 1


def test_failed_save_keeps_previous_until_replacement_is_complete(tmp_path, monkeypatch):
    from alohamini.learning import training_state as state

    def save_model(path, *args, **kwargs):
        path.mkdir()
        (path / "policy.json").write_text("{}")

    monkeypatch.setattr(state, "save_checkpoint", save_model)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    cfg = {"steps": 2, "keep_last_checkpoints": 1}
    first = state.save_training_checkpoint(tmp_path, 1, cfg, model, optimizer, {}, None, {})
    original = torch.save

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        state.save_training_checkpoint(tmp_path, 2, cfg, model, optimizer, {}, None, {})
    assert first.is_dir()
    assert (tmp_path / "checkpoints/last").resolve() == first
    monkeypatch.setattr(torch, "save", original)
    second = state.save_training_checkpoint(tmp_path, 2, cfg, model, optimizer, {}, None, {})
    assert not first.exists()
    assert (tmp_path / "checkpoints/last").resolve() == second


def _sharded_asset_retention_worker(rank, root):
    import os
    import shutil
    from pathlib import Path

    import torch.distributed as dist
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from alohamini.learning import training_state as state
    from alohamini.learning.execution import Execution

    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2")
    dist.init_process_group("gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2)
    execution = Execution("cpu")
    execution.sharded = True
    try:
        model = torch.nn.Linear(4, 4)
        model.config = SimpleNamespace(tokenizer_path=str(root / "original-tokenizer"))
        fully_shard(model, mesh=init_device_mesh("cpu", (2,)))
        optimizer = execution.accelerator.prepare_optimizer(torch.optim.AdamW(model.parameters()))
        cfg = {"steps": 2, "keep_last_checkpoints": 1}
        options = StateDictOptions(full_state_dict=True, cpu_offload=True)

        def export(path, *args, model_state, **kwargs):
            assert model_state["weight"].shape == (4, 4)
            path.mkdir()
            shutil.copyfile(model.config.tokenizer_path, path / "tokenizer.json")
            asset = {"storage": "bundled", "path": "tokenizer.json"}
            (path / "policy.json").write_text(json.dumps({"assets": {"tokenizer_path": asset}}))

        def mark_rebind(model, path):
            rebind(model, path)
            (root / f"{path.parent.name}-rank-{rank}-rebound").touch()

        def check_retention(output, keep):
            newest = (output / "checkpoints/last").resolve()
            assert (root / f"{newest.name}-rank-1-rebound").is_file()
            return prune_checkpoints(output, keep)

        rebind = state.rebind_checkpoint_assets
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(state, "save_checkpoint", export)
            patch.setattr(state, "rebind_checkpoint_assets", mark_rebind)
            patch.setattr(state, "prune_checkpoints", check_retention)
            patch.setattr(execution.accelerator, "get_state_dict",
                          lambda model: get_model_state_dict(model, options=options))
            for step in (1, 2):
                previous = Path(model.config.tokenizer_path)
                checkpoint = state.save_training_checkpoint(
                    root, step, cfg, model, optimizer, {}, None, {}, execution=execution,
                )
                rebound = Path(model.config.tokenizer_path)
                assert rebound == checkpoint / "pretrained_model/tokenizer.json"
                assert rebound.read_text() == "bundled tokenizer"
                if step == 2:
                    assert not previous.exists()
    finally:
        execution.close()
        dist.destroy_process_group()


def test_fsdp_rebinds_lazy_assets_on_every_rank_before_pruning(tmp_path):
    (tmp_path / "original-tokenizer").write_text("bundled tokenizer")
    torch.multiprocessing.spawn(_sharded_asset_retention_worker, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize("different_directory", [False, True])
def test_resume_compares_output_directory_identity(tmp_path, different_directory):
    storage = tmp_path / "data"
    storage.mkdir()
    workspace = tmp_path / "workspace"
    workspace.symlink_to(storage, target_is_directory=True)
    run = storage / "runs/task"
    run.mkdir(parents=True)
    # A checkpoint can live on another disk while the run and logs retain their paths.
    checkpoints = tmp_path / "system/checkpoints"
    checkpoint = checkpoints / "000001"
    (checkpoint / "training_state").mkdir(parents=True)
    (checkpoint / "pretrained_model").mkdir()
    (run / "checkpoints").symlink_to(checkpoints, target_is_directory=True)
    saved = dict(
        output_dir=str(workspace / "runs/task"),
        steps=2,
        optimizer={},
        scheduler={"type": "none"},
        world_size=1,
        gradient_accumulation_steps=1,
        distributed_backend="ddp",
    )
    manifest = dict(sample_filter={}, table_sha256="same", training={}, config={})
    (checkpoint / "pretrained_model/train_config.json").write_text(json.dumps(saved))
    (checkpoint / "pretrained_model/policy.json").write_text(json.dumps(manifest))
    torch.save({"step": 1}, checkpoint / "training_state/state.pt")
    current = {**saved, "resume": True, "output_dir": str(run.resolve())}
    samples = SimpleNamespace(sample_filter={}, table_sha256="same")
    if different_directory:
        current["output_dir"] = str(tmp_path / "other-run")
        with pytest.raises(ValueError, match="Resume configuration changed.*output_dir"):
            load_training_checkpoint(checkpoint, current, samples, None)
    else:
        path, _, state = load_training_checkpoint(checkpoint, current, samples, None)
        assert path == checkpoint.resolve()
        assert state["step"] == 1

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

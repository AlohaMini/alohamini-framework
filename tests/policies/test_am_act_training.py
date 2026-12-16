import json
import shutil
import subprocess
from contextlib import closing
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from alohamini.apps.teleoperation import KeyboardTargets
from alohamini.datasets.record import _EpisodeWriter
from alohamini.learning.policy import NativePolicy
from alohamini.learning.statistics import prepare_statistics
from alohamini.learning.train import launch_training, train
from alohamini.learning.train_config import parse_training_args
from tests.datasets.test_dataset import frame, jpeg, metadata
from tests.policies.test_am_act import conditional_options
from tests.training.test_native_learning import recording as recording


def test_keyboard_levels_match_prepared_statistics_and_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "workspace"))
    root = tmp_path / "speeds"
    robot = metadata()
    for motor in robot["motors"].values():
        motor.update(drive_mode=0, range_min=0, range_max=4095)
    with closing(_EpisodeWriter(root, fps=30, task="drive", robot_metadata=robot)) as dataset:
        for keys in (["", "wza", "gwd", "s"], ["twza", ""]):
            keyboard = KeyboardTargets()
            dataset.begin_episode()
            for i, pressed in enumerate(keys):
                value = frame(dataset)
                value["action"][:] = i
                for name, speed in keyboard.base_targets(set(pressed)).items():
                    value["action"][dataset.names.index(name)] = speed
                targets = dict(zip(dataset.names, value["action"].tolist(), strict=True))
                assert dataset.add_frame(value, {"forward": jpeg()}, {"requested_action": targets})
            dataset.save_episode()

    config = dict(
        policy="am_act",
        dataset=str(root),
        state="none",
        device="cpu",
        steps=1,
        output_dir=str(tmp_path / "run"),
        image_size=[32, 32],
        batch_size=2,
        num_workers=0,
        train_episodes=[0],
        val_episodes=[1],
        model=conditional_options(),
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    stats = prepare_statistics(root, tmp_path / "stats.json", config=path)
    centers = [[-0.2, -0.15, 0, 0.15, 0.2], [-0.2, 0, 0.2], [-60, -45, 0, 45, 60]]
    assert json.loads(stats.read_text())["contract"]["model"]["discrete_action_values"] == centers
    train({**config, "stats": str(stats)})
    policy = NativePolicy(tmp_path / "run/checkpoint", offline=True)
    assert policy.config.discrete_action_values == centers
    # Force known class choices so this checks decoding in Host units, independent of loss.
    with torch.no_grad():
        for head, index in zip(policy.model.model.discrete_action_heads, [4, 0, 1], strict=True):
            head.weight.zero_()
            head.bias.zero_()
            head.bias[index] = 1
    chunk = policy.predict({"observation.images.forward": torch.zeros(3, 32, 32)})
    torch.testing.assert_close(chunk[:, 14:17], torch.tensor([[0.20, -0.20, -45.0]]).expand(3, -1))


@pytest.mark.parametrize("unannotated", [False, True])
def test_conditional_training_statistics_validation_and_exact_resume(
    recording, tmp_path, monkeypatch, unannotated
):
    if unannotated:
        from alohamini.datasets.lerobotv3 import export_lerobot

        original = tmp_path / "original-v3"
        export_lerobot(recording, original)
        (original / "meta/alohamini.json").unlink()
        for sidecar in (original / "meta/safety").glob("*.jsonl"):
            sidecar.unlink()
        recording = original
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "workspace"))
    processes = []
    original = subprocess.Popen

    def popen(*args, **kwargs):
        assert kwargs["start_new_session"]
        process = original(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", popen)
    config = dict(
        dataset=str(recording),
        allow_unannotated=unannotated,
        policy="am_act",
        state="none",
        device="cpu",
        train_episodes=[0],
        val_episodes=[1],
        batch_size=3,
        num_workers=0,
        save_freq=1,
        eval_steps=1,
        log_freq=1,
        image_size=[32, 32],
        seed=1000,
        cudnn_deterministic=True,
        deterministic_algorithms=True,
        model=conditional_options(
            kl_weight=1,
            latent_kl_warmup_steps=5000,
            discrete_action_mask_absent_classes=True,
            action_loss_groups={"arms": list(range(14)), "lift": [17]},
        ),
    )

    def run(settings):
        job = launch_training(settings)
        process = processes[-1]
        try:
            assert process.wait(timeout=120) == 0, Path(job["log"]).read_text()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
        assert Path(job["pid_file"]).read_text().strip() == str(process.pid)
        return Path(job["checkpoint"])

    baseline = run({**config, "output_dir": str(tmp_path / "baseline"), "steps": 2})
    partial = run({**config, "output_dir": str(tmp_path / "resumed"), "steps": 1})
    cfg, _ = parse_training_args(
        [
            "--config_path",
            str(partial.resolve() / "train_config.json"),
            "--resume=true",
            "--steps=2",
        ]
    )
    resumed = run(cfg)
    expected, actual = (
        load_file(baseline / "model.safetensors"),
        load_file(resumed / "model.safetensors"),
    )
    assert actual["kl_updates"] == 2
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    manifest = json.loads((resumed / "policy.json").read_text())
    saved = manifest["config"]
    assert saved["discrete_action_dims"] == [14, 15, 16]
    assert saved["discrete_action_values"] == [[-0.15, 0, 0.15], [-0.15, 0, 0.15], [-45, 0, 45]]
    assert saved["discrete_action_class_counts"] == [[0, 1, 3], [0, 1, 3], [0, 4, 0]]
    assert saved["discrete_action_class_weights"][2] == [5, 1, 5]
    assert saved["prior_type"] == "conditional_gaussian"
    assert bool(manifest["source_info"].get("training_only")) == unannotated
    assert (tmp_path / "resumed/offline-evaluation.json").is_file()
    if unannotated:
        with pytest.raises(ValueError, match="offline training only"):
            NativePolicy(resumed)
        # A new dataset can reactivate a previously unseen direction while the
        # three-output classifier tensors are loaded strictly from the checkpoint.
        import pyarrow as pa
        import pyarrow.parquet as pq

        extended = tmp_path / "with-backward"
        shutil.copytree(recording, extended)
        file = next((extended / "data").rglob("*.parquet"))
        table = pq.read_table(file)
        values = table.to_pylist()
        next(r for r in values if r["episode_index"] == 0 and r["frame_index"] == 1)["action"][
            14
        ] = -0.20
        pq.write_table(pa.Table.from_pylist(values, schema=table.schema), file)
        fine = run(
            {
                **config,
                "dataset": str(extended),
                "pretrained_path": str(resumed),
                "output_dir": str(tmp_path / "finetune"),
                "steps": 1,
            }
        )
        fine_manifest = json.loads((fine / "policy.json").read_text())
        assert fine_manifest["config"]["discrete_action_values"] == saved["discrete_action_values"]
        assert saved["discrete_action_active_classes"][0] == [False, True, True]
        assert fine_manifest["config"]["discrete_action_active_classes"][0] == [True] * 3
        assert fine_manifest["config"]["discrete_action_class_counts"][0] == [1, 1, 2]
        assert fine_manifest["stats"] != manifest["stats"]
    rows = [
        json.loads(line)
        for line in (tmp_path / "baseline/validation-metrics.jsonl").read_text().splitlines()
    ]
    assert "classification_dim_14_macro_recall" in rows[-1]["metrics"]

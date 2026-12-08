"""Native SmolVLA contracts with a small real transformer and local assets."""

import pytest
import torch
from tests.training.test_native_learning import recording as _recording

from alohamini.policies.configuration import PolicyFeature
from alohamini.policies.smolvla.configuration_smolvla import SmolVLAConfig


@pytest.fixture
def recording(tmp_path):
    return _recording.__wrapped__(tmp_path)


@pytest.fixture
def pixel_recording(tmp_path, monkeypatch):
    from tests.datasets.test_dataset import jpeg

    # Avoid the ordinary 16x24 fixture's mandatory resize to >=32 pixels;
    # this test must exercise actual uint8 delivery all the way to the model.
    monkeypatch.setattr("tests.training.test_native_learning.jpeg", lambda: jpeg(shape=(32, 32, 3)))
    return _recording.__wrapped__(tmp_path)


@pytest.fixture
def tiny_assets(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        SmolVLMConfig,
        SmolVLMImageProcessor,
        SmolVLMProcessor,
        SmolVLMVideoProcessor,
    )

    config = SmolVLMConfig(
        text_config={
            "model_type": "llama",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 32,
            "pad_token_id": 0,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 16,
            "patch_size": 4,
        },
        image_token_id=31,
        scale_factor=2,
    )
    config.save_pretrained(tmp_path)
    tokenizer = Tokenizer(
        models.WordLevel(
            {
                "[PAD]": 0,
                "<fake_token_around_image>": 1,
                "<global-img>": 2,
                "[UNK]": 3,
                "test": 4,
                **{f"token_{i}": i for i in range(5, 31)},
                "<image>": 31,
            },
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        extra_special_tokens={
            "fake_image_token": "<fake_token_around_image>",
            "global_image_token": "<global-img>",
            "image_token": "<image>",
        },
    )
    SmolVLMProcessor(
        SmolVLMImageProcessor(), tokenizer, SmolVLMVideoProcessor(), image_seq_len=4
    ).save_pretrained(tmp_path)
    return str(tmp_path)


def options(assets):
    return dict(
        vlm_model_name=assets,
        chunk_size=3,
        n_action_steps=2,
        num_steps=2,
        num_vlm_layers=2,
        expert_width_multiplier=1.0,
        resize_imgs_with_padding=(16, 16),
        max_state_dim=8,
        max_action_dim=8,
        input_features={
            "observation.state": PolicyFeature("STATE", (6,)),
            "observation.images.forward": PolicyFeature("VISUAL", (3, 16, 16)),
        },
        output_features={"action": PolicyFeature("ACTION", (6,))},
    )


def batch():
    return {
        "observation.state": torch.rand(1, 6),
        "observation.images.forward": torch.rand(1, 3, 16, 16),
        "observation.language.tokens": torch.tensor([[3, 4, 0]]),
        "observation.language.attention_mask": torch.tensor([[True, True, False]]),
        "action": torch.rand(1, 3, 6),
        "action_is_pad": torch.tensor([[False, False, True]]),
    }


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rtc_real_smolvla_cache_and_vjp(tiny_assets, device):
    from alohamini.policies.rtc import RTCGuidance
    from alohamini.policies.rtc import RTCGuidanceConfig as RTCConfig
    from alohamini.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = SmolVLAPolicy(SmolVLAConfig(**options(tiny_assets))).eval().to(device)
    inputs = {key: value.to(device) for key, value in batch().items()}
    noise = torch.randn(1, 3, 8, device=device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        baseline = model.predict_action_chunk(inputs, noise=noise)
        guided = model.predict_action_chunk(
            inputs, noise=noise, rtc_processor=RTCGuidance(RTCConfig()),
            prev_chunk_left_over=baseline[:, :2] + 0.1, inference_delay=1,
        )
    assert guided.shape == baseline.shape and guided.isfinite().all()
    assert not torch.allclose(baseline, guided)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_transformer_forward_backward_and_queue(tiny_assets, device):
    from alohamini.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    torch.set_num_threads(1)
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(7)
    model = SmolVLAPolicy(SmolVLAConfig(**options(tiny_assets))).to(device)
    inputs = {key: value.to(device) for key, value in batch().items()}
    noise, time = torch.randn(1, 3, 8, device=device), torch.tensor([0.4], device=device)
    loss, _ = model(inputs, noise=noise, time=time)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.model.action_out_proj.weight.grad.isfinite().all()
    assert not any(p.requires_grad for p in model.model.vlm_with_expert.vlm.parameters())
    chunk = model.predict_action_chunk(inputs, noise=noise)
    assert chunk.shape == (1, 3, 6) and chunk.isfinite().all()
    torch.testing.assert_close(model.select_action(inputs, noise=noise), chunk[:, 0])
    torch.testing.assert_close(model.select_action(inputs, noise=noise), chunk[:, 1])
    model.reset()
    torch.testing.assert_close(model.select_action(inputs, noise=noise), chunk[:, 0])

    if device == "cuda":
        from alohamini.learning.train import update_policy

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        weight = model.model.action_out_proj.weight
        weight_before = weight.detach().clone()
        model.zero_grad()
        result = update_policy(model, inputs, optimizer, 10.0, mixed_precision="bfloat16")
        assert result["loss"] >= 0 and result["grad_norm"] > 0
        assert not torch.equal(weight, weight_before)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rtc_config": {}},
        {"adapt_to_pi_aloha": True},
        {"use_cache": False},
        {"n_action_steps": 0},
        {"num_steps": 0},
        {"use_delta_joint_actions_aloha": True},
    ],
)
def test_unsupported_semantics_fail_explicitly(kwargs):
    with pytest.raises((ValueError, NotImplementedError)):
        SmolVLAConfig(**kwargs)


def test_native_and_v3_task_mapping(recording, tmp_path):
    from alohamini.datasets.lerobotv3 import export_lerobot
    from alohamini.learning.data import AlohaMiniDataset

    target = tmp_path / "v3"
    export_lerobot(recording, target)
    for root in (recording, target):
        samples = AlohaMiniDataset(root, episodes=[0], chunk_size=3, include_task=True)
        assert samples[0]["task"] == "test"
        assert samples[0]["action"].shape == (3, 18)
        assert "task" not in samples.input_features


def test_scheduler_rescales_short_runs_and_holds_decay_floor():
    cfg = SmolVLAConfig(
        optimizer_lr=0.012,
        scheduler_warmup_steps=4,
        scheduler_decay_steps=12,
        scheduler_decay_lr=0.002,
    )
    for steps, warmup, decay in ((6, 2, 6), (12, 4, 12), (20, 4, 12)):
        parameter = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.AdamW([parameter], lr=cfg.optimizer_lr)
        scheduler = cfg.build_scheduler(optimizer, steps)
        rates = [optimizer.param_groups[0]["lr"]]
        for _ in range(steps):
            optimizer.step()
            scheduler.step()
            rates.append(optimizer.param_groups[0]["lr"])

        expected = {
            0: 0.012 / (warmup + 1),
            1: 0.024 / (warmup + 1),
            # Cosine decay starts at one third of the schedule in both lengths.
            warmup: 0.0095,
            decay // 2: 0.007,
            decay: 0.002,
            steps: 0.002,
        }
        assert {step: rates[step] for step in expected} == pytest.approx(expected)


@pytest.mark.parametrize("return_uint8", [False, True])
def test_native_checkpoint_processor_roundtrip_and_offline_eval(
    pixel_recording, tiny_assets, tmp_path, return_uint8
):
    from alohamini.learning.data import AlohaMiniDataset
    from alohamini.learning.policy import NativePolicy, make_policy, make_processor, save_checkpoint
    from alohamini.learning.train import offline_evaluate
    from alohamini.policies.smolvla.processor_smolvla import fit_statistics

    recording = pixel_recording
    samples = AlohaMiniDataset(
        recording,
        episodes=[0],
        chunk_size=3,
        image_size=(32, 32),
        include_task=True,
        return_uint8=return_uint8,
    )
    opts = options(tiny_assets)
    opts.update(
        input_features=samples.input_features,
        output_features=samples.output_features,
        max_state_dim=32,
        max_action_dim=32,
    )
    model = make_policy("smolvla", opts)
    stats = fit_statistics(samples)
    processor = make_processor(model, stats, "cpu")
    batch = next(iter(torch.utils.data.DataLoader(samples, batch_size=2)))
    processed = processor(batch)
    expected_images = batch["observation.images.forward"]
    if return_uint8:
        assert expected_images.dtype == torch.uint8
        expected_images = expected_images.float() / 255
    torch.testing.assert_close(
        processed["observation.images.forward"], expected_images, rtol=0, atol=0
    )
    loss, _ = model(processed)
    loss.backward()
    assert loss.isfinite()
    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(checkpoint, model, stats, samples, training={})
    loaded = NativePolicy(checkpoint)
    assert loaded.predict(samples[0]).shape == (3, 18)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, loaded.model.state_dict()[key], rtol=0, atol=0)
    result = offline_evaluate(loaded, samples, batch_size=2)
    assert result["valid_action_steps"] > 0
    assert len(result["mae_by_action"]) == 18
    from alohamini.learning.evaluate import evaluate_checkpoint

    assert evaluate_checkpoint(checkpoint, recording, episodes=[0])["samples"] == len(samples)
    with pytest.raises(ValueError, match="task description"):
        processor({k: v for k, v in batch.items() if k != "task"})


def test_paper_preset_records_user_departures():
    from alohamini.learning.train_config import parse_training_args

    cfg, _ = parse_training_args(
        [
            "--policy.type=smolvla",
            "--dataset.root=/unused",
            "--run_name=test",
            "--batch_size=2",
            "--policy.compile_model=false",
        ]
    )
    assert cfg["steps"] == 200_000
    assert cfg["model"]["chunk_size"] == 50
    assert cfg["model"]["pad_language_to"] == "max_length"
    assert cfg["mixed_precision"] == "bfloat16"
    assert cfg["paper_preset"]["overrides"] == {"batch_size": 2, "model.compile_model": False}


def test_comp_readout_preserves_padded_policy_trajectory_and_prefix(tiny_assets):
    from itertools import pairwise

    from alohamini.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from alohamini.policies.smolvla.uncertainty import SmolVLAFlowObservation

    torch.set_num_threads(1)
    opts = dict(options(tiny_assets), add_image_special_tokens=True)
    policy = SmolVLAPolicy(SmolVLAConfig(**opts)).eval()
    inputs = batch()
    noise = torch.randn(1, 3, 8)
    actual = policy.predict_action_chunk(inputs, noise=noise)
    for augmented in (False, True):
        obs = SmolVLAFlowObservation(policy, inputs, augmented=augmented)
        x = noise.clone()
        for t, end in pairwise(obs.time_grid()):
            velocity, design = obs(x, t)
            repeated, _ = obs(x.expand(3, -1, -1), t)
            torch.testing.assert_close(repeated, velocity.expand_as(repeated))
            head = policy.model.action_out_proj
            torch.testing.assert_close(head(design[..., : head.in_features]), velocity)
            assert design.shape[-1] == head.in_features + (3 * 32 if augmented else 0)
            x = x + (end - t) * velocity
        torch.testing.assert_close(x[:, :, :6], actual)
    masked = {**inputs, "observation.images.forward_padding_mask": torch.tensor([False])}
    masked_obs = SmolVLAFlowObservation(policy, masked, augmented=True)
    assert torch.count_nonzero(masked_obs.pooled[:, :32]) == 0
    # Changing a masked language token cannot change the contextual readout.
    tokens = "observation.language.tokens"
    changed = {**masked, tokens: masked[tokens].clone()}
    changed[tokens][0, -1] = 15
    torch.testing.assert_close(
        SmolVLAFlowObservation(policy, changed, augmented=True).pooled, masked_obs.pooled
    )


def test_comp_native_fit_score_and_training_selection(
    pixel_recording, tiny_assets, tmp_path, capsys
):
    import json

    from alohamini.cli import _main
    from alohamini.learning.data import AlohaMiniDataset
    from alohamini.learning.policy import make_policy, save_checkpoint
    from alohamini.learning.train_config import parse_training_args
    from alohamini.policies.smolvla.processor_smolvla import fit_statistics

    torch.set_num_threads(1)
    samples = AlohaMiniDataset(
        pixel_recording, episodes=[0], chunk_size=3, image_size=(32, 32), include_task=True
    )
    opts = dict(
        options(tiny_assets),
        input_features=samples.input_features,
        output_features=samples.output_features,
        max_state_dim=32,
        max_action_dim=20,
    )
    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(
        checkpoint, make_policy("smolvla", opts), fit_statistics(samples), samples, training={}
    )
    args = [f"--policy.path={checkpoint}", f"--dataset.root={pixel_recording}"]
    posterior = tmp_path / "posterior.safetensors"
    selection = tmp_path / "selection.json"
    assert (
        _main(
            [
                "dataset",
                "select",
                "fit",
                *args,
                "--dataset.episodes=[0]",
                "--frames=4",
                "--batch-size=2",
                f"--output={posterior}",
            ]
        )
        == 0
    )
    assert (
        _main(
            [
                "dataset",
                "select",
                "score",
                *args,
                "--dataset.episodes=[0,1]",
                "--budget=1",
                f"--posterior={posterior}",
                f"--output={selection}",
            ]
        )
        == 0
    )
    report = json.loads(selection.read_text())
    # Episode 0 has four anchors and three-step right-padded windows: 3 + 3 + 2 + 1.
    assert report["fit"]["valid_tokens"] == 9
    assert len(report["scores"]) == 2
    assert all(row["endpoint"] > 0 for row in report["scores"])
    second = tmp_path / "ekf.json"
    assert (
        _main(
            [
                "dataset",
                "select",
                "score",
                *args,
                "--dataset.episodes=[1]",
                "--budget=1",
                "--method=comp_ekf",
                f"--posterior={posterior}",
                f"--output={second}",
            ]
        )
        == 0
    )
    assert json.loads(second.read_text())["scores"][0]["endpoint"] > 0
    train_args = [*args, f"--dataset.selection={selection}", "--run_name=test"]
    cfg, _ = parse_training_args(train_args)
    assert cfg["train_episodes"] == report["episodes"]
    cfg, _ = parse_training_args([*train_args, "--dataset.replay_episodes=[0,1]"])
    assert cfg["train_episodes"] == [0, 1]
    assert cfg["episode_pools"] == [report["episodes"], [0, 1]]
    control = tmp_path / "random.json"
    assert (
        _main(
            [
                "dataset",
                "select",
                "sample",
                f"--scores={selection}",
                "--budget=2",
                "--strategy=uniform",
                "--seed=4",
                f"--output={control}",
            ]
        )
        == 0
    )
    random_report = json.loads(control.read_text())
    assert set(random_report["episodes"]) == {0, 1}
    assert random_report["method"] == "uniform"
    assert random_report["score_seed"] == report["seed"]
    assert random_report["scores"] == report["scores"]
    # Dropping an unselected episode from the final list does not make it held-out.
    with pytest.raises(SystemExit):
        parse_training_args([*train_args, "--dataset.eval_episodes=[1]"])
    assert "Validation episodes" in capsys.readouterr().err
    table = pixel_recording / "episodes/episode_000001/safety.jsonl"
    table.write_bytes(table.read_bytes() + b"\n")
    with pytest.raises(SystemExit):
        parse_training_args(train_args)
    assert "Selection source file changed" in capsys.readouterr().err


def test_detached_native_smolvla_training_saves_resume_state(
    recording, tiny_assets, tmp_path, monkeypatch
):
    import json
    import shutil
    import time
    from dataclasses import asdict
    from pathlib import Path

    from safetensors.torch import save_model

    from alohamini.learning.policy import NativePolicy, make_policy
    from alohamini.learning.train import launch_training

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path / "workspace"))
    opts = options(tiny_assets)
    opts["input_features"]["observation.state"] = PolicyFeature("STATE", (18,))
    opts["input_features"]["observation.images.forward"] = PolicyFeature("VISUAL", (3, 32, 32))
    opts["output_features"]["action"] = PolicyFeature("ACTION", (18,))
    opts.update(max_state_dim=32, max_action_dim=32, compile_model=False)
    model = make_policy("smolvla", opts)
    base = tmp_path / "base"
    base.mkdir()
    save_model(model, base / "model.safetensors")
    (base / "config.json").write_text(json.dumps({"type": "smolvla", **asdict(model.config)}))
    del model
    for key in ("input_features", "output_features"):
        opts.pop(key)
    cfg = dict(
        dataset=str(recording),
        policy="smolvla",
        pretrained_path=str(base),
        run_name="smol_smoke",
        steps=2,
        save_freq=1,
        eval_steps=1,
        log_freq=1,
        device="cpu",
        batch_size=1,
        train_episodes=[0],
        val_episodes=[1],
        image_size=[32, 32],
        model=opts,
        mixed_precision="none",
        num_workers=0,
    )
    job = launch_training(cfg)
    log = Path(job["log"])
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        content = log.read_text()
        if "End of training" in content or "Traceback" in content:
            break
        time.sleep(0.1)
    assert "Traceback" not in content and "End of training" in content, content
    policy = NativePolicy(job["checkpoint"])
    run = Path(job["checkpoint"]).parent
    for filename in ("metrics.jsonl", "validation-metrics.jsonl"):
        for line in (run / filename).read_text().splitlines():
            record = json.loads(line)
            assert record["metrics"]["loss_flow"] == pytest.approx(record["loss"], rel=1e-6)
            assert "losses_after_in_ep_bound" in record["metrics"]
    assert policy.manifest["kind"] == "smolvla"
    assert policy.manifest["training"]["paper_preset"]["overrides"]["steps"] == 2
    # Resume from latest complete checkpoint with the original total-step schedule.
    state = torch.load(
        Path(job["checkpoint"]).resolve().parent / "training_state/state.pt",
        weights_only=True,
    )
    assert state["step"] == 2 and state["scheduler"]["last_epoch"] == 2
    # Simulate interruption after step 1 in this temporary fixture, preserving the
    # uninterrupted step 2 as a reference outside the live checkpoint directory.
    final = Path(job["checkpoint"]).resolve().parent
    reference = tmp_path / "uninterrupted"
    shutil.move(str(final), reference)
    previous = final.parent / "000001"
    resume = json.loads((previous / "pretrained_model/train_config.json").read_text())
    resume.update(resume=True, _checkpoint=str(previous))
    restarted = launch_training(resume)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        content = Path(restarted["log"]).read_text()
        if "End of training" in content or "Traceback" in content:
            break
        time.sleep(0.1)
    assert "Traceback" not in content and "End of training" in content, content
    from safetensors.torch import load_file

    before = load_file(reference / "pretrained_model/model.safetensors")
    after = load_file(final / "pretrained_model/model.safetensors")
    for name in before:
        torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)

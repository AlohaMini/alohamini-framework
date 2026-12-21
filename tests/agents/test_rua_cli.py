import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alohamini.cli import _main


@pytest.fixture
def launch(tmp_path, monkeypatch):
    def invoke(operation, script, *options):
        entry = tmp_path / script
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.touch()
        call = {}

        def run(cmd, *, cwd, env, check):
            call.update(cmd=cmd, cwd=cwd, env=env)
            return SimpleNamespace(returncode=7)

        monkeypatch.setattr(subprocess, "run", run)
        args = [
            "train",
            "fast_rua",
            "--source",
            str(tmp_path),
            "--output_dir",
            str(tmp_path / "run"),
            operation,
            *options,
        ]
        assert _main(args) == 7
        assert call["cwd"] == tmp_path
        return call["cmd"], call["env"]

    return invoke


def test_export_then_index_with_local_processor(tmp_path, monkeypatch):
    monkeypatch.delenv("ALOHAMINI_FAST_RUA_SOURCE", raising=False)
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    scripts = tmp_path / "tools/Fast-RUA/sft/scripts"
    scripts.mkdir(parents=True)
    (scripts.parent / "__init__.py").touch()
    (scripts / "export_episodes_to_sft.py").write_text(
        """import sys
from pathlib import Path
options = sys.argv[1:]
assert options.count("--episodes-dir") == 2
assert options[options.index("--seed") + 1] == '13'
out = Path(options[options.index("--output-dir") + 1])
out.mkdir()
(out / "train.jsonl").write_text("train")
(out / "val.jsonl").write_text("val" if options[options.index("--val-ratio") + 1] == '0.2' else "")
"""
    )
    (scripts.parent / "action_index.py").write_text(
        """import sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--data-dir") + 1])
assert (out / "train.jsonl").read_text() == "train"
assert sys.argv[sys.argv.index("--model") + 1] == str(out.parent / "processor")
assert sys.argv[sys.argv.index("--max-length") + 1] == '2048'
(out / "train.index.jsonl").write_text("index")
"""
    )
    data = tmp_path / "dataset"
    a, b = tmp_path / "a", tmp_path / "b"
    for episode in (a, b):
        episode.mkdir()
        (episode / "transcript.json").write_text("[]")
        (episode / "result.json").write_text(
            json.dumps(
                {
                    "agent": "fast_rua",
                    "bench": "embodichain",
                    "success": True,
                }
            )
        )
    train = ["train", "fast_rua", "--output_dir", str(data)]
    export = [*train, "export", "--episodes-dir", str(a), "--seed", "13", "--episodes-dir"]
    with pytest.raises(ValueError, match="Overlapping"):
        _main([*export, str(tmp_path)])
    with pytest.raises(ValueError, match="Missing Fast-RUA harness"):
        _main([*export, str(b)])
    assert not data.exists()
    for seed, episode in enumerate((a, b)):
        result = episode / "result.json"
        record = json.loads(result.read_text())
        record["action_contract"] = {"gripper_open_rad": 0.9, "home_moves_gripper": True}
        record.update(
            task="reach",
            seed=seed,
            harness_revision="rev",
            prompt_sha256="abc",
            segmentation="sam3",
            cameras={"head": "workspace"},
        )
        result.write_text(json.dumps(record))
        other = episode / "tangram"
        other.mkdir()
        (other / "transcript.json").write_text("[]")
        views = {"head": "workspace", "left_wrist": "left_camera"}
        record.update(task="tangram", cameras=views if seed == 0 else dict(reversed(views.items())))
        (other / "result.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="nonempty"):
        _main([*export, str(b)])
    assert not data.exists()
    assert _main([*export, str(b), "--val-ratio", "0.2"]) == 0
    assert (
        _main([*train, "index", "--model", str(tmp_path / "processor"), "--max-length", "2048"])
        == 0
    )
    with pytest.raises(FileExistsError, match="empty export"):
        _main([*export, str(b)])
    assert (data / "train.index.jsonl").read_text() == "index"


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"bench": "host"}, "benches"),
        ({"seed": 42}, "Duplicate teacher task and seed"),
        ({"metrics": {"layout": {"recipe": "v4"}}}, "Different teacher scene recipes"),
        ({"metrics": {}}, "Different teacher scene recipes"),
        (
            {"cameras": {"head": "workspace", "left_wrist": "left_camera"}},
            "Different teacher cameras",
        ),
        ({"cameras": {"head": "other_camera"}}, "Different teacher cameras"),
        ({"cameras": None}, "cameras mapping"),
        ({"action_contract": {"gripper_open_rad": 0.9001}}, "action_contract"),
        ({}, "action_contract"),
        ({"agent": "ora"}, "ora structured"),
        ({"agent": "neso"}, "neso structured"),
        ({"agent": "program"}, "Platform scripts"),
        ({"program": "example.py"}, "Platform scripts"),
        ({"expert": True}, "Platform scripts"),
        ({"segmentation": "none"}, "Different Fast-RUA harness"),
        ({"prompt_sha256": "def"}, "Different Fast-RUA harness"),
        ({"harness_revision": None}, "Missing Fast-RUA harness"),
    ],
)
def test_export_rejects_incompatible_actions(tmp_path, launch, change, reason):
    original = {
        "agent": "fast_rua",
        "bench": "embodichain",
        "task": "tangram",
        "harness_revision": "rev",
        "prompt_sha256": "abc",
        "segmentation": "sam3",
        "cameras": {"head": "workspace"},
        "metrics": {"layout": {"recipe": "v5"}},
        "seed": 42,
        "success": True,
        "action_contract": {"gripper_open_rad": 0.9},
    }
    other = {**original, "seed": 43, **change}
    if not change:
        del other["action_contract"]
    sources = []
    for index, row in enumerate((original, other)):
        source = tmp_path / f"run-{index}"
        episode = source / "nested"
        episode.mkdir(parents=True)
        (episode / "transcript.json").write_text("[]")
        (episode / "result.json").write_text(json.dumps(row))
        sources.extend(["--episodes-dir", str(source)])
    with pytest.raises(ValueError, match=reason):
        launch("export", "sft/scripts/export_episodes_to_sft.py", *sources)
    assert not (tmp_path / "run").exists()


def test_teacher_scene_check_reads_flat_and_nested_reports(tmp_path):
    from alohamini.agents.fast_rua.training.sft import _check_episodes

    record = dict(
        agent="fast_rua",
        bench="embodichain",
        task="color-sort",
        success=True,
        harness_revision="rev",
        prompt_sha256="prompt",
        segmentation="sam3",
        action_contract={"model_point": "pad_midpoint"},
        cameras={"head": "workspace"},
    )

    def write(seed, metrics):
        folder = tmp_path / str(seed)
        folder.mkdir(exist_ok=True)
        (folder / "transcript.json").write_text("[]")
        (folder / "result.json").write_text(json.dumps(dict(record, seed=seed, metrics=metrics)))

    scene = {"recipe": "v3", "environment": {"name": "studio", "version": "1"}}
    write(0, scene)
    write(1, {**scene, "recipe": "v4"})
    with pytest.raises(ValueError, match="Different teacher scene recipes"):
        _check_episodes([tmp_path])
    write(1, {"layout": {**scene, "environment": {"name": "studio", "version": "2"}}})
    with pytest.raises(ValueError, match="Different teacher scene environments"):
        _check_episodes([tmp_path])
    write(1, {**scene, "layout": {"recipe": "v4"}})
    with pytest.raises(ValueError, match="Conflicting teacher scene recipe"):
        _check_episodes([tmp_path])
    write(1, {"layout": scene})
    _check_episodes([tmp_path])


def test_lora_dispatch(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ALOHAMINI_FAST_RUA_SOURCE", raising=False)
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    calls = []

    def train(args):
        calls.append(args)
        return {"steps": args.steps}

    monkeypatch.setattr("alohamini.agents.fast_rua.training.lora.train_lora", train)
    output = tmp_path / "run"
    args = ["train", "fast_rua", "--output_dir", str(output)]
    options = ["lora", "--dataset", "data", "--steps", "2", "--grad-accum", "3"]
    assert _main([*args, *options]) == 0
    assert json.loads(capsys.readouterr().out) == {"steps": 2}
    (config,) = calls
    assert config.model == tmp_path / "pretrained" / "Fast-RUA-4B-SFT"
    assert config.output_dir == output and config.dataset == Path("data")
    assert config.grad_accum == 3 and config.device == "cuda"
    assert config.rank == 16 and config.alpha == 32 and config.max_length == 16384
    assert config.lr == 1e-4 and config.eval_steps == 0

    def run(cmd, **kwargs):
        assert cmd[:3] == ["/env/bin/python", "-m", "alohamini.agents.fast_rua.cli"]
        assert cmd[3:] == [*args[2:], "--python", "/env/bin/python", *options]
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(subprocess, "run", run)
    assert _main([*args, "--python", "/env/bin/python", *options]) == 7
    assert len(calls) == 1


@pytest.mark.parametrize("size", ["4B", "9B", "27B"])
def test_sft_dispatch(size, tmp_path, launch):
    script = "run_sft_qwen27b.sh" if size == "27B" else "run_sft_qwen35.sh"
    options = [] if size == "27B" else ["--size", size]
    processor = str(tmp_path / "processor")
    cmd, env = launch(
        "sft",
        f"sft/scripts/{script}",
        *options,
        "--model",
        str(tmp_path / "model"),
        "--reference-processor",
        processor,
        "--dataset",
        str(tmp_path / "data"),
        "--teacher",
        str(tmp_path / "vqa"),
        "--config",
        str(tmp_path / "recipe.yaml"),
        "--check-data",
    )
    assert Path(cmd[1]).name == script
    assert env["DATA_DIR"] == str(tmp_path / "data")
    assert env["TEACHER_DATA"] == str(tmp_path / "vqa")
    assert env["CONFIG"] == str(tmp_path / "recipe.yaml")
    if size == "27B":
        assert cmd[2:] == ["--reference-processor", processor, "--check-data"]
    else:
        assert cmd[2:] == [size, "--check-data"]
        assert env["REFERENCE_PROCESSOR"] == processor


def test_grpo_dispatch(tmp_path, launch):
    cmd, env = launch(
        "grpo",
        "rl/scripts/run_rl_libero.sh",
        "--model",
        str(tmp_path / "model"),
        "--work-dir",
        str(tmp_path / "work"),
    )
    assert Path(cmd[1]) == tmp_path / "rl/scripts/run_rl_libero.sh"
    assert env["WORK_DIR"] == str(tmp_path / "work")
    assert env["RUA_HARNESS_BENCH"] == "libero"


def test_upstream_grpo_yaml_and_dry_run_guard(tmp_path, launch, monkeypatch):
    monkeypatch.setenv("RUA_HARNESS_BENCH", "libero")
    config = str(tmp_path / "robotiq.yaml")
    args = [
        "grpo",
        "rl/scripts/run_rl_libero.sh",
        "--model",
        "model",
        "--work-dir",
        "work",
        "--config",
        config,
        "--gpu",
        "h100",
        "--dry-run",
    ]
    guard = tmp_path / "rl/scripts/_launch_grpo.sh"
    guard.parent.mkdir(parents=True)
    guard.touch()
    with pytest.raises(ValueError, match="DRY_RUN"):
        launch(*args)
    guard.write_text('if [ "${DRY_RUN:-0}" = 1 ]; then exit 0; fi')
    _, env = launch(*args)
    assert env["CONFIG"] == config and "RUA_HARNESS_BENCH" not in env
    assert env["GPU"] == "h100" and env["DRY_RUN"] == "1"


@pytest.mark.parametrize(
    "tasks",
    [None, ["reach", "color-sort", "tangram", "color-sort-handover"]],
    ids=["default", "selected"],
)
def test_embodichain_grpo_uses_live_task_products(tmp_path, launch, monkeypatch, tasks):
    monkeypatch.setenv("N", "4")
    monkeypatch.setitem(sys.modules, "alohamini_embodichain", None)
    script = "rl/scripts/_launch_grpo.sh"
    args = [
        "grpo",
        script,
        "--model",
        "model",
        "--work-dir",
        "work",
        "--bench",
        "embodichain",
        *(["--tasks", *tasks] if tasks else []),
        "--train-seeds",
        "0-2,9",
    ]
    with pytest.raises(SystemExit):
        launch(*args)
    args += [
        "--sim-python",
        sys.executable,
        "--sim-gpu",
        "3",
        "--sam3-url",
        "http://127.0.0.1:18300",
    ]
    with pytest.raises(ValueError, match="disjoint"):
        launch(*args, "--val-seeds", "2-5")
    with pytest.raises(ValueError, match="server-n"):
        launch(*args, "--server-n", "3")
    cmd, env = launch(*args, "--val-seeds", "3-5")
    assert cmd[:2] == ["bash", str(tmp_path / script)]
    assert "actor_rollout_ref.rollout.agent.default_agent_loop=rua_harness_native" in cmd
    assert "++data.apply_chat_template_kwargs.enable_thinking=false" in cmd
    assert env["EXTRA_MODULES"] == "fast_rua.envs.rua_harness.tool_parser"
    tool = json.loads(Path(env["TOOL_CONFIG"]).read_text())["tools"][0]
    assert tool["class_name"] == "fast_rua.envs.rua_harness.tool.RuaHarnessTool"
    config = tool["config"]
    assert config["native_xml"] and config["server_n"] == 4
    assert config["sam3_url"] == "http://127.0.0.1:18300"
    assert config["env_class"] == "alohamini.agents.fast_rua.training.embodichain.EmbodiChainEnv"
    assert config["sim_python"] == sys.executable and config["sim_gpu"] == "3"
    assert config["harness_root"] == str(tmp_path / "harness")
    for key, seeds in (("EPISODES", "0-2,9"), ("VAL_EPISODES", "3-5")):
        data = json.loads(Path(env[key]).read_text())
        assert data["data_source"] == "task" and data["env_class"] == config["env_class"]
        assert data["env"] == {"task": tasks or ["reach", "push", "color-sort"], "seed": seeds}
    with pytest.raises(ValueError, match="configuration changed"):
        launch(*args, "--val-seeds", "6-7")


@pytest.mark.parametrize(
    "bench,task,verdict,status,code",
    [
        ("libero", "libero_goal_t0", {"success": False}, 0, 2),
        ("robotwin", "adjust_bottle", {"success": True}, 0, 0),
        ("robolab", "BananaInBowlTask", {"success": True, "infrastructure_valid": False}, 0, 2),
        ("robocasa", "CloseFridge", {"success": True}, 0, 0),
        ("libero", "libero_goal_t0", {"success": True}, 7, 7),
    ],
)
def test_episode_verdict(bench, task, verdict, status, code, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ALOHAMINI_FAST_RUA_SOURCE", raising=False)
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    entry = tmp_path / "tools/Fast-RUA/harness/src/rua_harness/benches/run.py"
    entry.parent.mkdir(parents=True)
    entry.write_text(
        """import json, os, sys
from pathlib import Path

out = Path(sys.argv[sys.argv.index("--out") + 1])
print("progress")
print(json.dumps({"record": str(out), "args": sys.argv[1:]}))
assert os.environ["OPENAI_API_KEY"] == "example"
sys.exit(int(os.environ["TEST_RUNNER_STATUS"]))
"""
    )
    monkeypatch.setenv("FAST_RUA_API_KEY", "example")
    monkeypatch.setenv("TEST_RUNNER_STATUS", str(status))
    (tmp_path / "result.json").write_text(json.dumps(verdict))
    args = [
        "evaluate",
        "fast_rua",
        "--output_dir",
        str(tmp_path),
        "--bench",
        bench,
        "--task",
        task,
        "--sim-python",
        sys.executable,
        "--api-base",
        "http://localhost:48710/v1",
        "--sam3-url",
        "http://localhost:18300",
        "--model",
        "fast-rua",
    ]
    if bench == "libero":
        args += ["--profile", "libero_robotiq"]
    assert _main(args) == code
    progress, summary = capsys.readouterr().out.splitlines()
    assert progress == "progress"
    cmd = json.loads(summary)["args"]
    assert cmd[cmd.index("--task") + 1] == task
    assert "api_base=http://localhost:48710/v1" in cmd and "reasoning_effort=" in cmd
    if bench == "libero":
        assert cmd[cmd.index("--profile") + 1] == "libero_robotiq"
        assert {"max_turns=60", "budget_s=1800"} <= set(cmd)
    elif bench == "robotwin":
        assert {"max_turns=40", "budget_s=7200", "depth=false"} <= set(cmd)
    elif bench == "robocasa":
        assert "depth=true" in cmd and not any(x.startswith("max_turns=") for x in cmd)

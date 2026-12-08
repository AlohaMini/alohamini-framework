import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alohamini.cli import _main


@pytest.mark.parametrize("stage", ["evaluate", "sft", "grpo"])
def test_simulation_and_training_dispatch(stage, tmp_path, monkeypatch):
    scripts = {
        "evaluate": "harness/src/rua_harness/benches/run.py",
        "sft": "sft/scripts/run_sft_qwen27b.sh",
        "grpo": "rl/scripts/run_rl_libero.sh",
    }
    entry = tmp_path / scripts[stage]
    entry.parent.mkdir(parents=True)
    entry.touch()
    called = {}

    def run(cmd, *, cwd, env, check):
        called.update(cmd=cmd, cwd=cwd, env=env)
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(subprocess, "run", run)
    opts = ["--source", str(tmp_path), "--output_dir", str(tmp_path / "run")]
    if stage == "evaluate":
        args = [
            "evaluate",
            "fast_rua",
            *opts,
            "--bench",
            "libero",
            "--task",
            "libero_goal:0",
            "--sim-python",
            sys.executable,
            "--api-base",
            "http://localhost:48710/v1",
            "--sam3-url",
            "http://localhost:18300",
            "--model",
            "fast-rua",
        ]
    elif stage == "sft":
        args = [
            "train",
            "fast_rua",
            *opts,
            stage,
            "--model",
            str(tmp_path / "model"),
            "--dataset",
            str(tmp_path / "data"),
            "--check-data",
        ]
    else:
        args = [
            "train",
            "fast_rua",
            *opts,
            stage,
            "--model",
            str(tmp_path / "model"),
            "--work-dir",
            str(tmp_path / "work"),
        ]
    assert _main(args) == 7
    assert called["cwd"] == tmp_path
    if stage == "evaluate":
        assert (
            "rua_harness.benches.run" in called["cmd"]
            and "api_base=http://localhost:48710/v1" in called["cmd"]
        )
    elif stage == "sft":
        assert called["cmd"][-1] == "--check-data" and called["env"]["DATA_DIR"] == str(
            tmp_path / "data"
        )
    else:
        assert Path(called["cmd"][1]) == entry and called["env"]["WORK_DIR"] == str(
            tmp_path / "work"
        )

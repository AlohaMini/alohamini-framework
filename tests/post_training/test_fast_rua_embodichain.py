"""Native Fast-RUA requests against the isolated Python worker, without a GPU."""

import json
import os
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from alohamini.agents.types import CameraView

pytestmark = pytest.mark.skipif(
    not os.getenv("ALOHAMINI_FAST_RUA_SOURCE"), reason="requires a Fast-RUA source checkout"
)


@pytest.fixture
def environment(tmp_path, monkeypatch):
    root = Path(os.environ["ALOHAMINI_FAST_RUA_SOURCE"])
    monkeypatch.syspath_prepend(str(root / "src"))
    monkeypatch.syspath_prepend(str(root / "harness" / "src"))
    from alohamini.rl.fast_rua.embodichain import EmbodiChainEnv

    for key, value in {
        "RUA_HARNESS_ROOT": root / "harness",
        "RUA_HARNESS_RECORDS": tmp_path,
        "RUA_HARNESS_RL_MAX_TURNS": 1,
        "RUA_HARNESS_RL_BUDGET_S": 30,
    }.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.setitem(
        sys.modules, "alohamini_embodichain", SimpleNamespace(TASKS={"reach": "Reach"})
    )
    monkeypatch.setitem(sys.modules, "alohamini_embodichain.agent", SimpleNamespace(Backend=_Robot))
    return EmbodiChainEnv


class _Robot:
    def __init__(self, task, seed, asset_dir):
        self.step = 5

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def action_contract(self):
        return {"frame": "world"}

    def describe(self):
        return "Test robot"

    def cameras(self):
        image = np.full((12, 12, 3), self.step, np.uint8)
        return {"head": CameraView(image, np.eye(3), np.eye(4))}

    def state(self):
        return {"step": self.step}

    def wait(self, n):
        self.step += n
        return self.state()

    def verdict(self):
        return {"success": self.step == 8, "metrics": {"private_target": 8}}


def _cell(code):
    return {"reply_number": 1, "action": {"name": "python", "arguments": {"code": code}}}


def test_group_capacity_and_child_gpu_isolation(environment, tmp_path, monkeypatch):
    from fast_rua.sim.schemas import ServerContext

    config = dict(
        native_xml=True,
        server_n=2,
        max_turns=1,
        budget_s=10,
        sim_python=sys.executable,
        harness_root=os.environ["RUA_HARNESS_ROOT"],
        sim_gpu=None,
    )
    assert environment.session_cap(config) == environment.server_n(config, {"embodichain": 2}) == 2
    with pytest.raises(ValueError, match="Ray"):
        environment.server_n(config, {"embodichain": 1})
    context = ServerContext(config, tmp_path, [], print)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("ALOHAMINI_EMBODICHAIN_GPU", raising=False)
    with pytest.raises(ValueError, match="sim-gpu"):
        environment.setup_env(context)
    monkeypatch.setenv("ALOHAMINI_EMBODICHAIN_GPU", "3")
    (process,), capacity = environment.setup_env(context)
    assert capacity == 1 and process.variables["CUDA_VISIBLE_DEVICES"] == "3"
    config["sim_gpu"] = "0"
    (process,), _ = environment.setup_env(context)
    assert process.variables["CUDA_VISIBLE_DEVICES"] == "0"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_native_calls_share_one_reply_and_require_a_physical_verdict(environment):
    from fast_rua.agent_loop.episode import Episode
    from fast_rua.agent_loop.protocol import InvalidAction

    episode = Episode({"task": "reach", "seed": 42})
    with closing(environment(**episode.env_args)) as env:
        opened = env.open()
        assert opened["native_tools"] and opened["reply_limit"] == 1
        assert opened["images"][0].getpixel((0, 0)) == (5, 5, 5)
        assert "private_target" not in str(opened)
        first = env.step(_cell("robot.look('head')\nrobot.wait(1)\namount=2"))
        episode.update(first)
        assert not episode.done and first["rewards"] == [] and "private_target" not in str(first)
        assert "before_action" in first["content"][1]["text"]
        assert "after_action" in first["content"][3]["text"]
        assert first["images"][-1].getpixel((0, 0)) == (6, 6, 6)
        last = env.step(_cell("robot.wait(amount)"))
        episode.update(last)
        assert episode.success and episode.chunk_rewards == [0.0, 1.0]
        assert episode.actions == [{"control_step": i} for i in range(1, 4)]
        assert last["content"] is None and "private_target" not in str(last)
    report = json.loads((Path(opened["record_dir"]) / "result.json").read_text())
    assert report["success"] and report["turns"] == 1 and report["cells"] == 2
    assert (
        report["metrics"]["private_target"] == 8 and report["action_contract"]["frame"] == "world"
    )
    assert env.backend.closed
    with closing(environment(**episode.env_args)) as other:
        assert other.open()["record_dir"] != opened["record_dir"]
        with pytest.raises(InvalidAction):
            other.step({"name": "finish", "arguments": {"status": "success", "summary": "done"}})
        result = other.step({"name": "finish", "arguments": {"status": "stuck", "summary": "done"}})
        assert result["done"] and result["rewards"] == [0.0]


def test_episode_loss_excludes_incomplete_records(environment):
    from fast_rua.sim.env import EpisodeLost

    env = environment("reach", 42)
    opened = env.open()
    env.cells.worker.kill()
    env.cells.worker.wait()
    with pytest.raises(EpisodeLost):
        env.step(_cell("robot.wait(3)"))
    env.close()
    report = json.loads((Path(opened["record_dir"]) / "result.json").read_text())
    assert env.backend.closed and not report["infrastructure_valid"] and report["success"] is None


@pytest.mark.parametrize("cause", ["turn_limit", "time_limit"])
def test_budget_stops_before_motion(environment, cause):
    with closing(environment("reach", 42)) as env:
        opened = env.open()
        action = _cell("robot.wait(3)")
        if cause == "time_limit":
            env.deadline = 0
        else:
            action["reply_number"] = 2
        result = env.step(action)
        assert result["done"] and result["rewards"] == [0.0] and env.backend.step == 5
    record = json.loads((Path(opened["record_dir"]) / "result.json").read_text())
    assert record["end"] == cause and record["infrastructure_valid"]

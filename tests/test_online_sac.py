import json

import numpy as np
import pytest
import torch

from alohamini.cli import _main
from alohamini.learning.stages import read_stage_weights
from alohamini.policies.gaussian_actor.model import GaussianActor
from alohamini.rl.online import ContinuousEnvironment, TransitionReplay
from alohamini.rl.sac.algorithm import SoftActorCritic


def test_squashed_density_and_terminal_backup():
    actor = GaussianActor(2, 1, 8)
    for param in actor.parameters():
        torch.nn.init.zeros_(param)
    state = torch.zeros(2, 2)
    torch.manual_seed(10)
    actions, logp = actor.sample(state)
    density = torch.distributions.TransformedDistribution(
        torch.distributions.Normal(torch.zeros(2, 1), torch.ones(2, 1)),
        [torch.distributions.TanhTransform()],
    )
    torch.testing.assert_close(logp, density.log_prob(actions).sum(-1))
    algo = SoftActorCritic(
        actor, 2, 1, hidden=8, lr=0.0003, gamma=0.9, tau=0.005, target_entropy=None
    )
    for index, q in enumerate(algo.targets):
        for param in q.parameters():
            torch.nn.init.zeros_(param)
        torch.nn.init.constant_(q[-1].bias, 3 + index)
    batch = dict(
        next_state=state,
        reward=torch.ones(2),
        terminated=torch.tensor([True, False]),
        truncated=torch.tensor([False, True]),
    )
    torch.manual_seed(10)
    torch.testing.assert_close(
        algo.backup(batch), torch.tensor([1.0, 1.0 + 0.9 * (3 - logp[1].item())])
    )
    batch.update(state=state, action=actions.detach())
    before = [p.clone() for p in actor.parameters()]
    metrics = algo.update(batch)
    assert all(np.isfinite(v) for v in metrics.values())
    assert any(
        not torch.equal(old, new) for old, new in zip(before, actor.parameters(), strict=True)
    )
    assert all(p.grad is None for p in algo.targets.parameters())


def test_replay_ring_and_rng_resume():
    replay = TransitionReplay(3, 17)
    row = np.zeros(2, dtype=np.float32)
    for i in range(6):
        row[:] = i
        replay.add({"state": row})
    row[:] = 100
    saved = replay.state_dict()
    restored = TransitionReplay(3, 88)
    restored.load_state_dict(saved)
    expected = replay.sample(32)["state"]
    assert set(expected[:, 0].tolist()) == {3, 4, 5}
    torch.testing.assert_close(restored.sample(32)["state"], expected)
    restored.add({"state": row})
    assert restored.columns["state"][0, 0] == 100


def test_intervention_and_action_bounds():
    gym = pytest.importorskip("gymnasium")

    class Override:
        observation_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        action_space = gym.spaces.Box(2, 6, (1,), dtype=np.float32)
        info = {"is_intervention": True, "executed_action": [2.0]}

        def step(self, action):
            np.testing.assert_equal(action, [5.0])
            return np.zeros(2), 1.0, False, True, self.info

    env = Override()
    wrapped = ContinuousEnvironment(env)
    transition = wrapped.step(np.array([0.5], dtype=np.float32))
    np.testing.assert_equal(transition["action"], [-1.0])
    assert transition["intervention"]
    assert transition["truncated"] and not transition["terminated"]
    del env.info["executed_action"]
    with pytest.raises(ValueError, match="executed_action"):
        wrapped.step(np.array([0.5], dtype=np.float32))


def test_online_cli_checkpoint_resume_and_evaluate(tmp_path, capsys):
    pytest.importorskip("gymnasium")
    args = [
        "train",
        "sac",
        "--env",
        "Pendulum-v1",
        "--batch_size",
        "4",
        "--capacity",
        "16",
        "--hidden",
        "8",
        "--warmup",
        "4",
        "--output_dir",
        str(tmp_path),
    ]
    assert _main(args + ["--steps", "12"]) == 0
    with pytest.raises(FileExistsError):
        _main(args + ["--steps", "16"])
    before, _ = read_stage_weights(tmp_path / "checkpoint")
    assert _main(args + ["--steps", "24", "--resume"]) == 0
    after, _ = read_stage_weights(tmp_path / "checkpoint")
    assert any(not torch.equal(v, after["actor"][k]) for k, v in before["actor"].items())
    state = torch.load(tmp_path / "checkpoints/last/training_state/state.pt", weights_only=True)
    assert state["step"] == state["replay"]["count"] == 24
    assert len(state["replay"]["columns"]["state"]) == 16
    assert (
        _main(["evaluate", "sac", "--policy.path", str(tmp_path / "checkpoint"), "--episodes", "1"])
        == 0
    )
    assert np.isfinite(json.loads(capsys.readouterr().out.splitlines()[-1])["mean_return"])
    with pytest.raises(ValueError, match="learning settings"):
        _main(args + ["--lr", "0.01", "--steps", "28", "--resume"])

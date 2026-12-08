import torch

from alohamini.rl.dreamerv3.algorithm import returns
from alohamini.rl.dreamerv3.replay import SequenceReplay


def test_dreamer_sequence_ring_and_episode_boundaries():
    replay = SequenceReplay(5, 3, 2)
    for i in range(10):
        replay.add(dict(index=i, terminated=i == 3, truncated=i == 6))
    data = replay.sample(8)
    torch.testing.assert_close(data["index"], torch.tensor([[7, 8, 9]]).repeat(8, 1))
    restored = SequenceReplay(5, 3, 0)
    restored.load_state_dict(replay.state_dict())
    restored.new_episode()
    restored.add(dict(index=20, terminated=False, truncated=False))
    assert restored.sample(1)["index"].tolist() == [[7, 8, 9]]
    # A time limit can bootstrap the final state's value; termination cannot.
    target = returns(torch.ones(2, 1), torch.tensor([[0.0], [0.9]]), torch.full((2, 1), 2.0), 0.95)
    torch.testing.assert_close(target, torch.tensor([[1.0], [2.8]]))

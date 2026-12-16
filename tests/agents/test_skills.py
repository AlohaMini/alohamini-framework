import json
from unittest.mock import Mock

import pytest
import torch

from alohamini.agents.skills import PolicySkills
from alohamini.agents.tools import RobotTools
from alohamini.agents.vision import Vision
from alohamini.learning.policy import make_policy, save_checkpoint
from tests.training.test_native_learning import model_options, samples
from tests.training.test_native_learning import recording as recording


def test_named_skill_uses_native_checkpoint_and_limits(recording, tmp_path):
    data = samples(recording, episodes=[0])
    model = make_policy("act", model_options(state=False))
    checkpoint = tmp_path / "demo"
    save_checkpoint(checkpoint, model, data.statistics(), data, training={})
    config = tmp_path / "skills.json"
    config.write_text(json.dumps({"reach": {"path": "demo", "duration_s": 2, "task": "Reach"}}))
    backend = Mock()

    def evaluate(policy, *, fps, duration_s):
        assert (fps, duration_s, policy.task, policy.calibration_mode) == (30, 2, "Reach", "strict")
        policy.reset()
        predicted = policy.model.select_action(
            {"observation.images.forward": torch.zeros(1, 3, 32, 32)}
        )
        assert predicted.shape == (1, 18) and torch.isfinite(predicted).all()
        return {"submitted": 1}

    backend.run_policy.side_effect = evaluate
    skills = PolicySkills(config, backend, robot_model="alohamini2pro", device="cpu")
    tools = RobotTools(backend, Vision(), "Example", skills=skills)
    try:
        assert str(tmp_path) not in skills.describe()
        with pytest.raises(ValueError, match="configured"):
            tools.dispatch("run_policy", ["../demo"], {})
        receipt = tools.dispatch("run_policy", ["reach"], {})
        assert receipt["submitted"] == 1 and len(receipt["manifest_sha256"]) == 64
        with pytest.raises(ValueError, match="remaining"):
            tools.dispatch("run_policy", ["reach"], {})
        backend.run_policy.assert_called_once()
    finally:
        skills.close()

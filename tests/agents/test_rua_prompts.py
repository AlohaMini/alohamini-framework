"""Read the packaged prompts with RuaHarness and build cards from observed state only."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from alohamini.agents.fast_rua.card import PROMPT_DIR
from alohamini.agents.tools import RobotTools
from alohamini.perception.projection import CameraView


def _view(width, *, calibrated=True, depth=False):
    rgb = np.zeros((24, width, 3), np.uint8)
    k = np.eye(3) if calibrated else None
    pose = np.eye(4) if calibrated else None
    return CameraView(rgb, k, pose, np.ones(rgb.shape[:2]) if depth else None)


@pytest.fixture
def card():
    pytest.importorskip("rua_harness")
    from rua_harness.runtime.card import system_prompt

    from alohamini.agents.fast_rua.adapter import AlohaMiniSession
    from alohamini.agents.fast_rua.motion import Motion

    def read(backend, views, *, host=False, sam=False):
        metadata = dict(bench="host" if host else "embodichain", seed=2, task="example")
        session = AlohaMiniSession(backend, metadata)
        backend.cameras = lambda: views
        session.robot = RobotTools(backend, None, "Inspect the scene.")
        session.robot.refresh()
        session.motion = Motion(session.robot)
        prompt = system_prompt(session.prompt_folder(), session.prompt_variant())
        message, details = session.card(SimpleNamespace(sam3_url="sam3" if sam else None))
        return prompt, message, details

    return read


def _arms():
    return {
        side: dict(xyz=[0.4, y, 0.8], rotation=np.eye(3), opening=0.25, joints=[0] * 6)
        for side, y in [("left", 0.2), ("right", -0.2)]
    }


def test_dual_arm_sections_and_measured_start_card(card):
    backend = SimpleNamespace(
        table=0.726,
        gap_limits_m=(0.005, 0.067),
        grasp_offset=lambda arm, opening: [0.01, 0, 0],
        state=_arms,
        world=SimpleNamespace(
            space=SimpleNamespace(
                joints={"left_pan": SimpleNamespace(position_limits=(-np.pi / 2, np.pi / 4))}
            )
        ),
        action_contract=lambda: dict(
            robot_model="alohamini2pro",
            control_fps=25,
            gripper_closed_rad=0.3,
            gripper_open_rad=-0.8,
        ),
    )
    views = {"head": _view(48, depth=True), "right_wrist": _view(32)}
    prompt, message, details = card(backend, views)
    assert Path(PROMPT_DIR).is_absolute()
    assert [line.split()[1] for line in prompt.splitlines() if line.startswith("# ")] == [
        f"{n}." for n in range(1, 7)
    ]
    assert "RoboTwin" not in prompt and "ARX X5" not in prompt
    assert "robot.goto" in prompt and "robot.measure" in prompt
    assert "Inspect the scene." in message and "Inspect the scene." not in prompt
    assert "left: grasp point (-0.2000, 0.4100, 0.8000)" in message
    assert "pan [-90.00, 45.00]" in message
    assert "5.0 mm closed to 67.0 mm open" in message
    assert "0.04 s (25 Hz)" in message and "z = 0.7260" in message
    assert "head (48 x 24 pixels, RGB-D, calibrated)" in message
    assert "right_wrist (32 x 24 pixels, RGB only, calibrated)" in message
    assert "left_wrist" not in message
    assert "robot.find and robot.measure are unavailable" in message
    assert details["cameras"] == list(views) and details["depth"] and not details["sam3"]
    _, with_sam, _ = card(backend, views, sam=True)
    assert "robot.measure with calibrated RGB-D views" in with_sam


def test_host_observation_without_calibration(card):
    backend = SimpleNamespace(state=dict, action_contract=dict, _motion=False)
    prompt, message, details = card(backend, {"head": _view(12, calibrated=False)}, host=True)
    assert "finish(status='done'" in prompt and "operator judges success" in prompt
    assert "2 s watchdog" in prompt and "Do not attempt a blind recovery" not in prompt
    assert "ends by itself" not in prompt and "simulator reports success" not in message
    assert "Read-only" in message and "No arm poses, IK or motion" in message
    assert "robot.camera, robot.to_world and robot.to_pixel are unavailable" in message
    assert "Table height unknown" in message
    assert details["read_only"] and not details["depth"]


def test_host_motion_without_calibration_or_table(card):
    backend = SimpleNamespace(
        _motion=True,
        state=_arms,
        action_contract=dict,
        control_fps=30,
        spec=SimpleNamespace(joints={"left_pan": SimpleNamespace(command_limits=(-np.pi, 0))}),
    )
    prompt, message, details = card(backend, {"head": _view(48, calibrated=False)}, host=True)
    assert not details["read_only"] and details["table_z"] is None
    assert "Physical arm motion enabled" in message
    assert "One-time operator authorization" in message
    assert "Table height unknown" in message and "by=..." in message
    assert "World TCP limits" not in message
    assert "No calibrated views" in message and "by=(dx, dy, dz)" in prompt


def test_host_limits_use_the_model_frame_and_rgb_only_requires_a_plane(card):
    backend = SimpleNamespace(
        _motion=True,
        table=0.4,
        state=_arms,
        action_contract=dict,
        control_fps=30,
        spec=SimpleNamespace(joints={"right_pan": SimpleNamespace(command_limits=(-np.pi, 0))}),
    )
    _, message, details = card(backend, {"head": _view(48)}, host=True, sam=True)
    assert not details["read_only"] and "Physical arm motion enabled" in message
    assert "Table top: z = 0.4000 m." in message
    assert "World TCP limits" not in message
    assert "right: TCP (0.2000, 0.4000, 0.8000)" in message
    assert "pan [-180.00, 0.00]" in message
    assert "30 Hz" in message and "robot.measure is unavailable" in message
    assert "a known height z=" in message and "pair=" not in message

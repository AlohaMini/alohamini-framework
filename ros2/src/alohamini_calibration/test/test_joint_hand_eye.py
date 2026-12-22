"""Offline checks for the separate joint calibration workflow."""

import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from moveit_msgs.msg import MotionPlanResponse, MoveItErrorCodes
from trajectory_msgs.msg import JointTrajectoryPoint

from alohamini.model import get_robot_model
from alohamini.runtime.joint_trajectory import TerminalState, TrajectorySample
from alohamini.simulation.description import Description

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))

from camera_board import load_board  # noqa: E402
from joint_calibration.capture import MOTORS, Feedback  # noqa: E402
from joint_calibration.motion import (  # noqa: E402
    Plan,
    checked_plan,
    execute_confirmed,
    request_plan,
)
from joint_calibration.simulation import simulate, synthetic  # noqa: E402
from joint_calibration.solver import ARM, solve  # noqa: E402
from joint_calibration.vision import board_center  # noqa: E402


@pytest.fixture(scope="module")
def rig():
    board = load_board(PACKAGE / "config/cameras/boards/charuco_9x7_26mm_18p7_ids300_330.yaml")
    return Description(get_robot_model("alohamini2pro")), board


def test_recovers_known_offsets_from_noisy_projected_corners(rig):
    result = simulate(*rig, 0.1)
    assert (result["fit_count"], result["validation_count"]) == (36, 12)
    assert result["max_bias_error_deg"] < 0.2
    assert result["camera_position_error_mm"] < 0.5
    assert result["camera_angle_error_deg"] < 0.1
    assert result["joint_fit"]["center_rms_mm"] < result["baseline"]["center_rms_mm"]
    assert "coupled_candidate" not in result


def test_rejects_unseen_mount_change_and_insufficient_excitation(rig):
    model, board = rig
    samples, _, _ = synthetic(*rig, 0.0)
    center = board_center(board)
    samples[-1].camera_board[0, 3] += 0.045
    result = solve(model, samples, center)
    assert result["status"] == "rejected"
    assert result["joint_fit"]["center_max_mm"] == pytest.approx(45, abs=1e-4)
    assert "coupled_candidate" not in result
    with pytest.raises(ValueError, match="Insufficient travel"):
        solve(model, [replace(s, joints=samples[0].joints) for s in samples], center)
    with pytest.raises(ValueError, match="independent"):
        solve(model, [s for s in samples if not s.validation], center)
    with pytest.raises(ValueError, match="Repeated measured pose"):
        solve(model, [*samples[:-1], replace(samples[0], validation=True)], center)


def test_capture_needs_stationary_feedback_bracketing_same_session_image():
    feedback = Feedback()
    frame = SimpleNamespace(
        host_session_id="a", capture_monotonic_s=1.49, sequence=5, capture_unix_ns=1
    )
    positions = dict.fromkeys((*ARM, "vertical_move"), 0.0)

    def add(t, delta=0.0):
        payload = {
            "_host_timing": {"clock_id": "a"},
            "_safety": dict(
                host_session_id="a",
                sampled_at_monotonic_s=t,
                feedback_valid=True,
                lift_reference_valid=True,
                fault=None,
                joint_holds={},
                phase="ready",
            ),
            "_robot_metadata": {},
            "_motor_feedback": {
                "motors": {
                    n: dict(position_raw=1259, sample_started_s=t, sample_finished_s=t)
                    for n in MOTORS
                }
            },
            "x.vel": 0,
            "y.vel": 0,
            "theta.vel": 0,
            "lift_axis.height_mm": 0,
        }
        feedback.add(payload, {**positions, ARM[1]: delta})

    for k in range(25):
        add(1 + k / 50)
    assert feedback.aligned(frame, 1) is None
    add(1.5)
    assert feedback.aligned(frame, 1)["ticks"][MOTORS[0]] == 1259
    assert feedback.aligned(frame, 1.3) is None
    add(1.52, 0.02)
    assert feedback.aligned(frame, 1) is None
    frame.host_session_id = "b"
    with pytest.raises(ValueError, match="sessions"):
        feedback.aligned(frame, 1)


def test_review_only_accepts_slow_right_arm_paths_to_the_requested_pose(rig):
    model, _ = rig
    start = dict(zip(ARM, [0.0, -1.5, 1.5, 0.0, 0.0, 0.0], strict=True))
    target = [0.07, -1.5, 1.5, 0.0, 0.0, 0.0]
    response = MotionPlanResponse(group_name="right_arm")
    response.error_code.val = MoveItErrorCodes.SUCCESS
    path = response.trajectory.joint_trajectory
    path.joint_names = list(ARM)
    path.points = [
        JointTrajectoryPoint(positions=list(start.values())),
        JointTrajectoryPoint(positions=target),
    ]
    path.points[1].time_from_start.sec = 1
    assert checked_plan(response, start, target, model).points[-1].positions[ARM[0]] == 0.07
    with pytest.raises(ValueError, match="target"):
        checked_plan(response, start, list(start.values()), model)
    path.points[1].time_from_start.sec = 0
    path.points[1].time_from_start.nanosec = 100_000_000
    with pytest.raises(ValueError, match="fast"):
        checked_plan(response, start, target, model)
    path.joint_names[0] = "left_shoulder_pan"
    with pytest.raises(ValueError, match="right-arm"):
        checked_plan(response, start, target, model)


@pytest.mark.parametrize("outcome", ["success", "cancel", "fault", "drift", "expired"])
def test_authorization_lifetime(outcome):
    commands = Mock()
    commands.enable.return_value = True, ""
    commands.diagnostics.return_value = {"command_fault": ""}
    commands.status.return_value = False, False, ""
    commands.goal_status.return_value = (SimpleNamespace(state=TerminalState.SUCCEEDED), {}, {})
    start = dict.fromkeys(ARM, 0.0)
    plan = Plan(
        start,
        (TrajectorySample(0.2, start),),
        time.monotonic() + (-1 if outcome == "expired" else 10),
    )
    poll = Mock(
        side_effect=[
            start,
            {**start, ARM[0]: 0.1} if outcome == "drift" else start,
            {"cancel": KeyboardInterrupt(), "fault": RuntimeError("Lost feedback")}.get(
                outcome, start
            ),
        ]
    )
    if outcome == "success":
        execute_confirmed(commands, plan, poll)
    else:
        with pytest.raises(
            {"cancel": KeyboardInterrupt, "fault": RuntimeError}.get(outcome, ValueError)
        ):
            execute_confirmed(commands, plan, poll)
    assert commands.enable.call_count == commands.disable.call_count == int(outcome != "expired")
    assert commands.start_goal.call_count == int(outcome not in ("expired", "drift"))


def test_solve_tolerates_one_tick_homed_lift_jitter_and_rejects_large_overrun(rig):
    model, board = rig
    samples, _, _ = synthetic(*rig, 0.0)
    center = board_center(board)
    one_tick = [
        replace(s, joints={**s.joints, "vertical_move": -0.131 / 4096}) for s in samples
    ]
    result = solve(model, one_tick, center)
    assert result["status"] == "candidate_requires_independent_check"

    overrun = [replace(s, joints={**s.joints, "vertical_move": -0.005}) for s in samples]
    with pytest.raises(ValueError, match="vertical_move"):
        solve(model, overrun, center)


def test_request_plan_projects_one_tick_homed_lift_and_rejects_overrun(rig):
    import math

    from alohamini.model.joint_spec import ModelJointSpecification

    model, _ = rig
    spec = ModelJointSpecification.from_model(model.robot_model)
    over_arm = spec.joints[ARM[0]].upper + math.radians(1.5)
    start = {
        **dict(zip(ARM, [over_arm, -1.5, 1.5, 0.0, 0.0, 0.0], strict=True)),
        "vertical_move": -0.131 / 4096,
    }
    target = [spec.joints[ARM[0]].upper - 0.05, -1.5, 1.5, 0.0, 0.0, 0.0]
    req = request_plan(start, target, model=model)
    joint_state = req.motion_plan_request.start_state.joint_state
    positions = dict(zip(joint_state.name, joint_state.position, strict=True))
    assert positions["vertical_move"] == 0.0
    assert positions[ARM[0]] == pytest.approx(spec.joints[ARM[0]].upper)

    # checked_plan checks values[0] against projected start while preserving raw Plan.start.
    response = MotionPlanResponse(group_name="right_arm")
    response.error_code.val = MoveItErrorCodes.SUCCESS
    path = response.trajectory.joint_trajectory
    path.joint_names = list(ARM)
    path.points = [
        JointTrajectoryPoint(positions=[positions[n] for n in ARM]),
        JointTrajectoryPoint(positions=target),
    ]
    path.points[1].time_from_start.sec = 1
    plan = checked_plan(response, start, target, model)
    assert plan.start[ARM[0]] == pytest.approx(over_arm)
    assert plan.start["vertical_move"] == pytest.approx(-0.131 / 4096)

    overrun = {**start, "vertical_move": -0.005}
    with pytest.raises(ValueError, match="vertical_move"):
        request_plan(overrun, target, model=model)


def test_joint_hand_eye_bridges_standard_extrinsics_candidate_schema(rig, tmp_path):
    import numpy as np
    import yaml
    from joint_calibration.solver import export_coupled_extrinsic

    from alohamini.calibration.camera_extrinsics import load_extrinsic, parent_camera_matrix

    model, board = rig
    samples, _, _ = synthetic(*rig, 0.0)
    center = board_center(board)
    result = solve(model, samples, center)
    assert "coupled_candidate" in result and "extrinsic_candidate" in result
    candidate = result["extrinsic_candidate"]
    assert candidate["camera_name"] == "forward_d435i"
    assert candidate["parent_frame"] == "base_link"
    assert candidate["mount_link"] == "base_link"
    assert candidate["optical_frame"] == "forward_d435i_camera_optical"
    assert candidate["calibration_type"] == "eye_to_hand"
    assert candidate["status"] == "candidate_joint_hand_eye"
    assert candidate["requires_coupled_joint_offsets"] is True

    exported = export_coupled_extrinsic(result, realsense_serial="998877")
    assert exported["realsense_serial"] == "998877"
    assert exported["status"] == "candidate_joint_hand_eye"
    path = tmp_path / "joint_extrinsic.yaml"
    path.write_text(yaml.safe_dump(exported))

    # Candidate must stay blocked from standalone installation unless allow_candidate=True.
    with pytest.raises(ValueError, match="non-accepted"):
        load_extrinsic(path)
    parent, child, xyz, quat = load_extrinsic(path, allow_candidate=True)
    assert (parent, child) == ("base_link", "forward_d435i_camera_optical")
    matrix = parent_camera_matrix(exported, "base_link", "forward_d435i_camera_optical")
    np.testing.assert_allclose(
        matrix, result["coupled_candidate"]["base_link_from_optical"], atol=1e-6
    )
    np.testing.assert_allclose(xyz, matrix[:3, 3], atol=1e-6)
    assert len(quat) == 4

    # Rejected reports cannot produce an extrinsic candidate.
    samples[-1].camera_board[0, 3] += 0.05
    rejected = solve(model, samples, center)
    assert "extrinsic_candidate" not in rejected
    with pytest.raises(ValueError, match="rejected"):
        export_coupled_extrinsic(rejected)

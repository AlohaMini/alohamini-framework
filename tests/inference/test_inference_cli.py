"""Inference mode selection through local and remote public entry points."""

import argparse
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from alohamini.cli import main
from alohamini.learning.trajectory_execution import TrajectoryExecutor
from alohamini.remote.cli import main as remote_main
from alohamini.trajectory.execution import (
    ExecutionConfig,
    PlanCapabilities,
    add_inference_arguments,
    pop_inference_options,
)


def parse(arguments, *, remote=False):
    parser = argparse.ArgumentParser()
    add_inference_arguments(parser, default="async" if remote else "sync")
    return pop_inference_options(vars(parser.parse_args(arguments)), remote=remote)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--inference.prediction_lead_s=0.1"],
        ["--inference.type=sync", "--inference.continuity=none"],
        ["--inference.type=rtc", "--inference.continuity=none"],
        ["--inference.type=async", "--inference.replan_interval_s=0"],
        ["--inference.type=rtc", "--inference.max_prediction_age_s=nan"],
    ],
)
def test_conflicting_modes_and_invalid_budgets_fail_before_inference(arguments):
    with pytest.raises(ValueError):
        parse(arguments)


@pytest.mark.parametrize(
    "mode,capabilities,expected",
    [
        ("sync", PlanCapabilities(), None),
        ("async", PlanCapabilities(), "none"),
        ("rtc", PlanCapabilities(continuity_methods=("none", "rtc")), "rtc"),
        (
            "async",
            PlanCapabilities(
                kinds=("bspline",),
                continuity_methods=("none", "phase"),
                default_continuity="phase",
            ),
            "phase",
        ),
    ],
)
def test_local_entry_point_selects_executor_and_strategy_defaults(
    tmp_path, monkeypatch, mode, capabilities, expected
):
    checkpoint = tmp_path / "policy"
    checkpoint.mkdir()
    (checkpoint / "policy.json").write_text("{}")
    native = SimpleNamespace(
        names=["q"],
        fps=30 if mode == "sync" else 10,
        plan_capabilities=capabilities,
        reset=Mock(),
    )
    monkeypatch.setattr("alohamini.learning.policy.NativePolicy", Mock(return_value=native))
    selected = []

    def evaluate(**options):
        policy = options["policy_factory"]()
        if mode == "sync":
            assert policy is native
        else:
            assert isinstance(policy, TrajectoryExecutor)
            assert policy.fps == 30 and policy.policy.fps == 10
            assert policy.execution["continuity"] == expected
            policy.close()
        selected.append(policy)

    monkeypatch.setattr("alohamini.apps.evaluation.evaluate", evaluate)
    assert (
        main(
            [
                "evaluate",
                "--host=127.0.0.1",
                "--robot_model=alohamini2pro",
                f"--policy.path={checkpoint}",
                "--device=cpu",
                f"--inference.type={mode}",
            ]
        )
        == 0
    )
    assert len(selected) == 1


def test_local_sync_is_default_and_async_flags_are_fully_consumed():
    assert parse([]) == ExecutionConfig()
    options = dict(inference_type="async", inference_replan_interval_s=0.3, task="pick")
    config = pop_inference_options(options)
    assert config.enabled and config.replan_interval_s == 0.3
    assert options == {"task": "pick"}


def test_async_can_disable_bsp_phase_and_rtc_never_falls_back():
    capabilities = PlanCapabilities(
        kinds=("bspline",), continuity_methods=("none", "phase"), default_continuity="phase"
    )
    explicit = parse(["--inference.type=async", "--inference.continuity=none"])
    assert capabilities.resolve(explicit).continuity == "none"
    with pytest.raises(ValueError, match="does not support 'rtc'"):
        capabilities.resolve(parse(["--inference.type=rtc"]))


def test_remote_sync_selection_is_passed_to_the_checkpoint_capability_check(monkeypatch):
    backend = SimpleNamespace()
    policy, serve = Mock(return_value=backend), Mock()
    monkeypatch.setattr("alohamini.remote.server.NativePlanPolicy", policy)
    monkeypatch.setattr("alohamini.remote.server.serve", serve)
    assert remote_main(["serve", "--policy.path=/model", "--inference.type=sync"]) == 0
    assert policy.call_args.kwargs["execution"] == ExecutionConfig()
    assert policy.call_args.kwargs["fixed_current"] is None
    assert serve.call_args.args[1] is backend


@pytest.mark.parametrize("continuity", ["none", "phase"])
def test_remote_resolves_strategy_defaults_before_advertising_execution(monkeypatch, continuity):
    from alohamini.policies.registry import algorithm
    from alohamini.remote.server import NativePlanPolicy

    algorithm("bspline")  # Resolve lazy adapter imports before replacing checkpoint reads.
    capabilities = PlanCapabilities(
        kinds=("bspline",),
        continuity_methods=("none", "phase"),
        default_continuity=continuity,
    )
    policy = SimpleNamespace(
        names=["q"],
        fps=30,
        manifest={"cameras": []},
        fixed_current=[],
        fixed_dimensions=None,
        fixed_deployment={},
        plan_capabilities=capabilities,
    )
    monkeypatch.setattr(
        "alohamini.learning.checkpoint.read_checkpoint", lambda _: (None, {"kind": "bspline"})
    )
    monkeypatch.setattr("alohamini.learning.policy.NativePolicy", Mock(return_value=policy))
    backend = NativePlanPolicy("/model", execution=parse([], remote=True))
    assert backend.execution["enabled"]
    assert backend.execution["continuity"] == continuity


@pytest.mark.parametrize("mode", [None, "sync", "async"])
def test_local_tcp_checkpoint_automatically_uses_protection_in_every_mode(
    tmp_path, monkeypatch, mode
):
    checkpoint = tmp_path / "policy"
    checkpoint.mkdir()
    (checkpoint / "policy.json").write_text("{}")
    native = SimpleNamespace(
        names=["q"],
        fps=10,
        task="pick",
        tcp_reference_actions=True,
        plan_capabilities=PlanCapabilities(kinds=("tcp",), default_replan_interval_s=0.25),
    )
    monkeypatch.setattr("alohamini.learning.policy.NativePolicy", Mock(return_value=native))
    selected = []

    def evaluate(**options):
        executor = options["policy_factory"]()
        assert isinstance(executor, TrajectoryExecutor)
        assert executor.fps == 30
        assert executor.settings.enabled == (mode == "async")
        assert executor.settings.tcp_tracking["max_tcp_linear_velocity"] == 0.2
        assert executor.settings.replan_interval_s == (0.25 if mode == "async" else None)
        executor.close()
        selected.append(executor)

    monkeypatch.setattr("alohamini.apps.evaluation.evaluate", evaluate)
    args = [
        "evaluate",
        "--host=127.0.0.1",
        "--robot_model=alohamini2pro",
        f"--policy.path={checkpoint}",
        "--device=cpu",
    ]
    if mode is not None:
        args.append(f"--inference.type={mode}")
    assert main(args) == 0
    assert len(selected) == 1


def test_sync_accepts_tcp_limits_but_rejects_them_for_a_joint_checkpoint():
    from alohamini.learning.trajectory_execution import prepare_execution

    config = parse(['--inference.tcp_tracking={"max_tcp_linear_velocity":0.05}'])
    assert not config.enabled
    assert config.tcp_tracking["max_tcp_linear_velocity"] == 0.05
    with pytest.raises(ValueError, match="require a TCP action checkpoint"):
        prepare_execution(SimpleNamespace(tcp_reference_actions=False, fps=30), config)


@pytest.mark.parametrize("blend", [False, True])
def test_sync_first_prediction_and_age_limits_reach_evaluation(blend):
    from alohamini.learning.trajectory_execution import prepare_execution

    args = ["--inference.startup_timeout_s=8", "--inference.max_prediction_age_s=0.75"]
    if blend:
        args.append("--inference.continuity=blend")
    policy = SimpleNamespace(
        fps=30, plan_capabilities=PlanCapabilities(), validate_blend=lambda: 7, reset=Mock()
    )
    live = prepare_execution(policy, parse(args), blend_steps=3 if blend else None)
    assert live.execution["startup_timeout_s"] == 8
    assert live.execution["max_prediction_age_s"] == 0.75


def test_tcp_input_alone_does_not_enable_tcp_execution():
    from tests.datasets.test_kinematic_fields import descriptor

    from alohamini.datasets.field_transforms import FieldTransforms
    from alohamini.learning.data_fields import FieldProcessor
    from alohamini.learning.policy import NativePolicy
    from alohamini.learning.trajectory_execution import prepare_execution

    policy = NativePolicy.__new__(NativePolicy)
    fields = FieldTransforms(
        dict(
            version=1,
            state_representation="tcp",
            action_representation="recorded",
            kinematic_fields=descriptor(),
        )
    )
    policy.processor = FieldProcessor(SimpleNamespace(), fields, "cpu")
    policy.fps = 30
    assert not policy.tcp_reference_actions
    assert prepare_execution(policy, control_fps=30) is policy


@pytest.mark.parametrize("tcp", [False, True])
def test_remote_sync_validates_checkpoint_and_preserves_execution_window(monkeypatch, tcp):
    from tests.inference.test_tcp_execution import plan_for

    from alohamini.policies.registry import algorithm
    from alohamini.remote.server import NativePlanPolicy

    algorithm("act")  # Do not let lazy adapters retain the mocked checkpoint reader.
    plan = plan_for(count=10)
    policy = SimpleNamespace(
        names=plan.names,
        fps=30,
        manifest={"cameras": []},
        fixed_current=[],
        fixed_dimensions=None,
        fixed_deployment={},
        config=SimpleNamespace(n_action_steps=2, chunk_size=10),
        predict_plan=Mock(return_value=plan),
        plan_capabilities=PlanCapabilities(kinds=("tcp",) if tcp else ("dense",)),
    )
    monkeypatch.setattr(
        "alohamini.learning.checkpoint.read_checkpoint", lambda _: (None, {"kind": "act"})
    )
    monkeypatch.setattr("alohamini.learning.policy.NativePolicy", Mock(return_value=policy))
    if not tcp:
        with pytest.raises(ValueError, match="Remote sync.*TCP action checkpoint"):
            NativePlanPolicy("/model", execution=parse(["--inference.type=sync"], remote=True))
        return
    backend = NativePlanPolicy("/model", execution=parse(["--inference.type=sync"], remote=True))
    assert not backend.execution["enabled"]
    assert backend.execution["tcp_tracking"]["max_joint_velocity"] == 1.5
    backend._initialized = True
    result = backend.predict_plan(None)
    assert result.kind == "tcp" and len(result.actions) == 2


def test_evaluator_auto_protects_tcp_factories_and_closes_before_leaving_the_hardware_boundary(
    monkeypatch,
):
    from alohamini.apps.evaluation import evaluate
    from alohamini.learning.trajectory_execution import prepare_execution

    native = SimpleNamespace(
        tcp_reference_actions=True,
        fps=30,
        names=["q"],
        robot_metadata={},
        plan_capabilities=PlanCapabilities(kinds=("tcp",)),
    )
    selected = []

    def prepare(*args, **kwargs):
        value = prepare_execution(*args, **kwargs)
        selected.append(value)
        return value

    monkeypatch.setattr("alohamini.learning.trajectory_execution.prepare_execution", prepare)
    client = Mock(side_effect=RuntimeError("hardware boundary"))
    monkeypatch.setattr("alohamini.apps.evaluation.HostClient", client)
    with pytest.raises(RuntimeError, match="hardware boundary"):
        evaluate("pi", "alohamini2pro", policy_factory=lambda: native)
    assert len(selected) == 1 and isinstance(selected[0], TrajectoryExecutor)
    assert not selected[0].settings.enabled and selected[0].closed


def test_missing_tcp_dependencies_fail_before_opening_a_host_for_the_default_sync_mode(monkeypatch):
    from alohamini.apps.evaluation import evaluate

    native = SimpleNamespace(
        tcp_reference_actions=True,
        fps=30,
        names=["q"],
        robot_metadata={},
        plan_capabilities=PlanCapabilities(kinds=("tcp",)),
    )
    monkeypatch.setattr(
        "alohamini.trajectory.tcp_execution.warmup_backend",
        Mock(side_effect=ImportError("TCP kinematics dependencies missing")),
    )
    client = Mock()
    monkeypatch.setattr("alohamini.apps.evaluation.HostClient", client)
    with pytest.raises(ImportError, match="TCP kinematics dependencies missing"):
        evaluate("pi", "alohamini2pro", policy_factory=lambda: native)
    client.assert_not_called()


def test_custom_policy_example_preserves_tcp_capabilities_and_current_robot_binding(monkeypatch):
    import importlib.util
    from pathlib import Path

    from alohamini.learning.trajectory_execution import prepare_execution

    path = Path(__file__).resolve().parents[2] / "examples/learning/custom_policy.py"
    spec = importlib.util.spec_from_file_location("custom_policy_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    native = SimpleNamespace(
        tcp_reference_actions=True,
        fps=30,
        names=["q"],
        robot_metadata={"binding": "old"},
        plan_capabilities=PlanCapabilities(kinds=("tcp",)),
    )
    monkeypatch.setattr(example, "NativePolicy", Mock(return_value=native))
    policy = example.RecedingHorizonPolicy("/model", device="cpu")
    executor = prepare_execution(policy, control_fps=30)
    try:
        assert isinstance(executor, TrajectoryExecutor) and not executor.settings.enabled
        native.robot_metadata = {"binding": "new"}
        assert executor.robot_metadata == {"binding": "new"}
    finally:
        executor.close()


def test_pi_command_forwards_bounded_runtime_options(capsys):
    with patch("alohamini.remote.agent.run") as run:
        run.return_value = dict(sent=4, acknowledged_sequence=3)
        assert (
            main(
                [
                    "inference",
                    "run",
                    "--server",
                    "tcp://127.0.0.1:5560",
                    "--robot_model",
                    "alohamini2pro",
                    "--episode_time",
                    "2",
                    "--rpc-timeout-s",
                    "3",
                    "--max-prediction-age-s",
                    "0.7",
                    "--fixed-current",
                    "arm_right",
                    "lift_axis",
                ]
            )
            == 0
        )
    run.assert_called_once_with(
        "tcp://127.0.0.1:5560",
        host="127.0.0.1",
        robot_model="alohamini2pro",
        fps=30,
        duration_s=2.0,
        rpc_timeout_s=3.0,
        max_prediction_age_s=0.7,
        ack_timeout_s=0.5,
        fixed_current=["arm_right", "lift_axis"],
    )
    assert "last Host acknowledgement=3" in capsys.readouterr().out


def test_cloud_command_keeps_model_options_on_cloud():
    backend = Mock()
    with (
        patch("alohamini.remote.server.NativePlanPolicy", return_value=backend) as policy,
        patch("alohamini.remote.server.serve") as serve,
    ):
        assert (
            remote_main(
                [
                    "serve",
                    "--policy.path",
                    "/model",
                    "--task",
                    "place block",
                    "--chunk-size",
                    "32",
                    "--calibration-mode",
                    "normalized",
                    "--robot_model",
                    "alohamini2pro",
                    "--fixed-current",
                    "arm_right",
                    "lift_axis",
                ]
            )
            == 0
        )
    policy.assert_called_once_with(
        "/model",
        device="cuda",
        chunk_size=32,
        overrides=dict(
            calibration_mode="normalized", task="place block", robot_model="alohamini2pro"
        ),
        fixed_current=("arm_right", "lift_axis"),
        execution=ExecutionConfig(enabled=True, continuity="auto"),
    )
    assert serve.call_args.args[:2] == ("tcp://127.0.0.1:5560", backend)
    assert serve.call_args.kwargs == dict(request_timeout_s=15.0)


def test_runtime_failure_is_reported_without_traceback(capsys):
    with patch("alohamini.remote.agent.run", side_effect=RuntimeError("expired action")):
        assert (
            remote_main(
                [
                    "run",
                    "--server",
                    "tcp://127.0.0.1:5560",
                    "--robot_model",
                    "alohamini2pro",
                ]
            )
            == 1
        )
    assert capsys.readouterr().err == "alohamini: expired action\n"


def test_sync_blend_cli_decodes_chunks_before_fusion_and_resets(monkeypatch, tmp_path):
    import torch

    from tests.inference.test_remote_server import native_policy_stub

    (tmp_path / "policy.json").write_text("{}")
    policy, batch = native_policy_stub()
    policy.processor = Mock(side_effect=lambda raw: raw, action=policy.processor.action)
    policy.task = "pick"
    policy.model.reset = Mock()
    policy.config.n_action_steps = 7
    policy.algorithm.action_horizon = lambda cfg: 7
    policy.model.predict_action_chunk.side_effect = [
        torch.full((1, 7, 2), v) for v in (0.0, 5.0, 10.0, 15.0)
    ]
    runner = Mock(return_value=policy)
    monkeypatch.setattr("alohamini.learning.policy.NativePolicy", runner)

    def evaluate(**options):
        live = options["policy_factory"]()
        assert live.execution["continuity"] == "blend"
        assert live.execution["n_action_steps"] == 3
        for _ in range(3):
            assert live.select_action(None) == {"joint.pos": 20, "fixed.pos": 7}
        batch["_action_context"] = torch.tensor([[15.0, 20.0]])
        # New target 40, previous 20. Use 20%, 40%, 60% of the new physical prediction.
        for expected in (24, 28, 32):
            assert live.select_action(None) == {"joint.pos": expected, "fixed.pos": 7}
        assert live.model.predict_action_chunk.call_count == 2
        assert live.processor.call_count == 2
        assert live._observation_batch.call_count == 6
        # Next overlap starts at the previously blended tail, not the raw second chunk.
        assert live.select_action(None)["joint.pos"] == pytest.approx(38.8)
        live.reset()
        assert live.select_action(None)["joint.pos"] == 60

    monkeypatch.setattr("alohamini.apps.evaluation.evaluate", evaluate)
    assert main([
        "evaluate", "--host=127.0.0.1", "--robot_model=alohamini2pro",
        f"--policy.path={tmp_path}", "--device=cpu", "--policy.n_action_steps=3",
        "--inference.continuity=blend",
    ]) == 0
    assert "n_action_steps" not in runner.call_args.kwargs
    assert policy.model.predict_action_chunk.call_count == 4
    assert main([
        "evaluate", "--host=127.0.0.1", "--robot_model=alohamini2pro",
        f"--policy.path={tmp_path}", "--policy.n_action_steps=3",
        "--inference.type=async", "--inference.continuity=blend",
    ]) != 0
    assert runner.call_count == 1


def test_blend_rejects_nonoverlapping_intervals_and_act_ensemble():
    from alohamini.learning.trajectory_execution import prepare_execution
    from alohamini.policies.act.adapter import ACTAlgorithm
    from tests.inference.test_remote_server import native_policy_stub

    policy, _ = native_policy_stub()
    policy.algorithm = ACTAlgorithm()
    policy.config.chunk_size = policy.config.n_action_steps = 7
    policy.config.temporal_ensemble_coeff = 0.01
    config = parse(["--inference.continuity=blend"])
    with pytest.raises(ValueError, match="temporal ensembling"):
        prepare_execution(policy, config, blend_steps=1)
    policy.config.temporal_ensemble_coeff = None
    for steps in (None, 0, 7, 8):
        with pytest.raises(ValueError, match="shorter"):
            prepare_execution(policy, config, blend_steps=steps)
    with pytest.raises(ValueError, match="RTC"):
        parse(["--inference.type=rtc", "--inference.continuity=blend"])
    with pytest.raises(ValueError, match="time budgets"):
        parse(["--inference.continuity=blend", "--inference.replan_interval_s=0.1"])
    policy.config.chunk_size = 1
    with pytest.raises(ValueError, match="multi-step"):
        prepare_execution(policy, ExecutionConfig(enabled=True, continuity="blend"))


def test_blend_maps_discrete_outputs_through_compact_action_fields():
    from alohamini.learning.action_fields import ActionFields
    from tests.inference.test_remote_server import native_policy_stub

    policy, _ = native_policy_stub()
    policy.names = ["joint.pos", "fixed.pos", "x.vel"]
    policy.action_fields = ActionFields(tuple(policy.names), {"fixed.pos": 7}, "compact")
    policy.config.discrete_action_dims = [1]
    assert policy.blend_direct == ("fixed.pos", "x.vel")

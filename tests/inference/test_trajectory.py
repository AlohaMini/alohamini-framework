"""Physical-time plan fidelity and execution, independent of a robot or GPU."""

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.interpolate import BSpline

from alohamini.learning.trajectory_execution import TrajectoryExecutor
from alohamini.trajectory import (
    BSplineActionPlan,
    DenseActionPlan,
    committed_prefix,
    plan_from_dict,
)
from alohamini.trajectory_execution import ExecutionConfig, PlanCapabilities


def test_bspline_matches_scipy_with_nonuniform_repeated_knots_and_two_arms():
    knots = [0, 0, 0, 0, 0.2, 0.9, 1, 1, 1, 1]
    points = np.random.default_rng(7).normal(size=(6, 14))
    plan = BSplineActionPlan(tuple(f"joint{i}" for i in range(14)), knots, points)
    query = np.linspace(0, 1, 101, endpoint=False)
    np.testing.assert_allclose(
        [plan.action_at(float(t)) for t in query], BSpline(knots, points, 3)(query), atol=1e-12
    )
    assert plan_from_dict(plan.to_dict()).to_dict() == plan.to_dict()


def test_dense_sample_hold_does_not_interpolate_or_repeat_expired_actions():
    plan = DenseActionPlan(("q", "gripper"), [[0, 1], [5, -1]], 0.1)
    assert plan.action_at(0.099) == (0, 1)
    assert plan.action_at(0.1) == (5, -1)
    with pytest.raises(ValueError, match="outside"):
        plan.action_at(0.2)
    with pytest.raises(ValueError, match="layout"):
        plan_from_dict(plan.to_dict(), names=["gripper", "q"])


class Worker:
    def __init__(self):
        self.jobs = []

    def submit(self, fn, *args):
        future = Future()
        self.jobs.append((future, fn, args))
        return future

    def complete(self):
        future, fn, args = self.jobs[-1]
        try:
            future.set_result(fn(*args))
        except Exception as exc:
            future.set_exception(exc)

    def shutdown(self, **kwargs):
        pass


def continuity_policy(strategy, *, names=("q",), fps=10):
    """Exercise the real continuity adapters with deterministic generated plans."""
    import torch

    from alohamini.policies.bspline.codec import align_phase
    from alohamini.policies.continuity import dense_flow_arguments

    if strategy == "rtc":
        plan = DenseActionPlan(names, [[i] * len(names) for i in range(fps)], 1 / fps)
    else:
        plan = BSplineActionPlan(names, [0] * 4 + [1] * 4, [[i] * len(names) for i in range(4)])
    policy = SimpleNamespace(
        names=list(names),
        fps=fps,
        task="pick",
        reset=Mock(),
        config=SimpleNamespace(),
        model=SimpleNamespace(parameters=lambda: iter([torch.zeros(1)])),
        processor=SimpleNamespace(action_prefix=lambda values, context: values),
        plan_capabilities=PlanCapabilities(
            kinds=(plan.to_dict()["kind"],),
            continuity_methods=("none", strategy),
            default_continuity=strategy,
        ),
    )

    def predict(snapshot, *, prefix=None, continuity="none"):
        assert continuity == strategy
        if strategy == "rtc":
            dense_flow_arguments(policy, {}, prefix, continuity)
            return plan
        return align_phase(plan, prefix) if prefix is not None else plan

    policy.predict_plan = Mock(side_effect=predict)
    return policy


@pytest.mark.parametrize("strategy", ["rtc", "phase"])
@pytest.mark.parametrize("control_fps", [10, 30])
@pytest.mark.parametrize("observation_age_s", [0.0, 0.25])
def test_default_continuity_replans_with_a_usable_prefix(
    strategy, control_fps, observation_age_s
):
    clock = SimpleNamespace(now=100.0)
    worker = Worker()
    policy = continuity_policy(strategy, fps=10)
    executor = TrajectoryExecutor(
        policy,
        ExecutionConfig(enabled=True, continuity="rtc" if strategy == "rtc" else "auto"),
        clock=lambda: clock.now,
        executor=worker,
        control_fps=control_fps,
    )
    try:
        assert executor.select_action(SimpleNamespace(request_started_s=100.0)) is None
        clock.now = 100.1
        worker.complete()
        assert executor.select_action(SimpleNamespace(request_started_s=clock.now)) is not None
        for tick in range(1, control_fps):
            clock.now = 100.1 + tick / control_fps + 1e-6
            executor.select_action(
                SimpleNamespace(request_started_s=clock.now - observation_age_s)
            )
            if len(worker.jobs) == 2:
                break
        assert len(worker.jobs) == 2
        prefix = worker.jobs[-1][2][1]
        assert prefix.inference_delay_s >= observation_age_s + 1 / control_fps - 1e-9
        assert prefix.times_s[-1] >= prefix.inference_delay_s
        second_sampled_s = executor.pending[1]
        clock.now += 0.1
        worker.complete()  # Calls dense_flow_arguments or align_phase, including strict checks.
        assert executor.select_action(
            SimpleNamespace(request_started_s=clock.now - observation_age_s)
        ) is not None
        assert executor.plan_sampled_s == second_sampled_s
        assert policy.predict_plan.call_count == 2
    finally:
        executor.close()


def setup_executor():
    clock = SimpleNamespace(now=100.0)
    worker = Worker()
    plan = DenseActionPlan(("q",), [[i] for i in range(10)], 0.1)
    policy = SimpleNamespace(
        names=["q"],
        fps=10,
        task="pick",
        reset=Mock(),
        plan_capabilities=PlanCapabilities(kinds=("dense", "bspline")),
        predict_plan=Mock(return_value=plan),
    )
    executor = TrajectoryExecutor(
        policy,
        ExecutionConfig(enabled=True, replan_interval_s=0.5),
        clock=lambda: clock.now,
        executor=worker,
    )
    return executor, policy, clock, worker


def test_delayed_predictions_are_queried_at_execution_time_and_prefixes_are_actions():
    executor, policy, clock, worker = setup_executor()

    def snapshot():
        return SimpleNamespace(request_started_s=clock.now)

    assert executor.select_action(snapshot()) is None
    clock.now = 100.2
    worker.complete()
    assert executor.select_action(snapshot()) == {"q": 2}
    clock.now = 100.5
    executor.select_action(snapshot())
    assert len(worker.jobs) == 2
    prefix = worker.jobs[-1][2][1]
    assert prefix.actions[0] == (2.0,)  # Launched early to cover measured latency.
    assert prefix.times_s[0] == 0
    worker.complete()
    assert policy.reset.call_count == 1  # Preserve multi-observation model history.
    executor.close()


def test_reset_discards_inflight_plan_and_resets_model_in_worker_only():
    executor, policy, clock, worker = setup_executor()
    snapshot = SimpleNamespace(request_started_s=100.0)
    executor.select_action(snapshot)
    executor.reset()
    policy.reset.assert_not_called()
    clock.now = 100.1
    worker.complete()
    assert executor.select_action(SimpleNamespace(request_started_s=100.1)) is None
    assert executor.plan is None and len(worker.jobs) == 2
    worker.complete()
    assert policy.reset.call_count == 2
    executor.close()


@pytest.mark.parametrize("timeout", [False, True])
def test_expired_startup_spline_needs_new_observation_before_deadline(timeout, caplog):
    clock = SimpleNamespace(now=100.0)
    worker = Worker()
    executor = TrajectoryExecutor(
        continuity_policy("phase"),
        ExecutionConfig(enabled=True, continuity="phase", startup_timeout_s=2.0),
        clock=lambda: clock.now,
        executor=worker,
    )
    first = SimpleNamespace(request_started_s=100.0)
    assert executor.select_action(first) is None
    clock.now = 101.1
    worker.complete()
    assert executor.select_action(first) is None
    assert executor.plan is None and len(worker.jobs) == 1
    assert "worker_s=1.1000" in caplog.text
    fresh = SimpleNamespace(request_started_s=clock.now)
    assert executor.select_action(fresh) is None
    assert len(worker.jobs) == 2
    clock.now = 102.2 if timeout else 101.2
    worker.complete()
    if timeout:
        with pytest.raises(RuntimeError, match="startup timed out.*plan_end_s=1.0000"):
            executor.select_action(fresh)
        assert executor.plan is None
    else:
        assert executor.select_action(fresh) is not None
        assert executor.plan_sampled_s == fresh.request_started_s


def test_expired_plan_and_unsupported_continuity_are_rejected():
    executor, policy, clock, worker = setup_executor()
    executor.select_action(SimpleNamespace(request_started_s=100.0))
    clock.now = 101.1
    worker.complete()
    # Cold-start expiry retries a new input, keeping the original startup timeout.
    assert executor.select_action(SimpleNamespace(request_started_s=101.1)) is None
    assert len(worker.jobs) == 2
    clock.now = 101.2
    worker.complete()
    assert executor.select_action(SimpleNamespace(request_started_s=101.2)) == {"q": 1}
    clock.now = 101.6
    executor.select_action(SimpleNamespace(request_started_s=101.6))
    clock.now = 102.7
    worker.complete()
    with pytest.raises(RuntimeError, match="expired"):
        executor.select_action(SimpleNamespace(request_started_s=102.7))
    with pytest.raises(ValueError, match="does not support"):
        TrajectoryExecutor(policy, ExecutionConfig(enabled=True, continuity="rtc"))
    executor.close()


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
def test_bsp_encoding_and_execution_keep_nonuniform_time_and_physical_units(degree):
    from alohamini.policies.bspline.codec import encode_sample, fit_episode, parameter_plan

    time = np.arange(50.0)
    actions = np.column_stack([np.sin(time / 10), time * 0.02] * 7)
    chunks = fit_episode(actions, degree=degree, parameter_rows=16, max_error=0.005)
    parameters = encode_sample(chunks, 0, degree)
    plan = parameter_plan(parameters, [f"q{i}" for i in range(14)], degree=degree, fps=10)
    assert plan.start_s == 0 and plan.end_s > 0
    query = np.arange(0, min(4.9, plan.end_s), 0.1)
    np.testing.assert_allclose(
        [plan.action_at(float(t)) for t in query],
        actions[(query * 10).round().astype(int)],
        atol=0.0051,
    )


def test_future_plan_keeps_executing_old_commands_until_its_domain_starts():
    executor, policy, clock, worker = setup_executor()

    def snapshot():
        return SimpleNamespace(request_started_s=clock.now)

    executor.select_action(snapshot())
    clock.now = 100.1
    worker.complete()
    assert executor.select_action(snapshot()) == {"q": 1}
    clock.now = 100.5
    executor.select_action(snapshot())
    policy.predict_plan.return_value = DenseActionPlan(("q",), [[20], [21]], 0.1, start_s=0.4)
    clock.now = 100.55
    worker.complete()
    assert executor.select_action(snapshot()) is None  # Same control tick, no repeated command.
    clock.now = 100.65
    assert executor.select_action(snapshot()) == {"q": 6}
    clock.now = 100.91
    assert executor.select_action(snapshot()) == {"q": 20}
    executor.close()


def test_phase_alignment_matches_decoded_command_at_the_handover_time():
    from alohamini.policies.bspline.codec import align_phase
    from alohamini.trajectory import ActionPrefix

    plan = BSplineActionPlan(("q",), [0, 0, 0, 0, 1, 1, 1, 1], [[0], [1], [2], [3]])
    prefix = ActionPrefix(("q",), (0.0, 0.1, 0.2, 0.3), [[0.6]] * 4, 0.2)
    aligned = align_phase(plan, prefix)
    assert aligned.action_at(0.2)[0] == pytest.approx(0.6, abs=1e-5)


def test_spline_handover_between_last_control_tick_and_end():
    clock = SimpleNamespace(now=100.0)
    worker = Worker()
    policy = continuity_policy("phase", fps=30)
    old = BSplineActionPlan(("q",), [0] * 4 + [0.28] * 4, [[0], [0.1], [0.2], [0.3]])
    predict = policy.predict_plan

    def first_short_plan(snapshot, *, prefix, continuity):
        if prefix is None:
            return old
        return predict(snapshot, prefix=prefix, continuity=continuity)

    policy.predict_plan = first_short_plan
    executor = TrajectoryExecutor(
        policy,
        ExecutionConfig(enabled=True, continuity="phase"),
        clock=lambda: clock.now,
        executor=worker,
    )
    try:
        executor.select_action(SimpleNamespace(request_started_s=clock.now))
        clock.now = 100.1092
        worker.complete()
        # 150 ms remain. A 30 Hz grid ends at 133 ms, before the 142.5 ms handover.
        clock.now = 100.1347
        executor.select_action(SimpleNamespace(request_started_s=100.13))
        assert executor.execution_timing["plan_end_s"] == old.end_s
        delay = 0.1092 + 1 / 30
        clock.now = 100.13 + delay
        worker.complete()
        action = executor.select_action(SimpleNamespace(request_started_s=clock.now))
        assert executor.plan_sampled_s == 100.13
        assert action["q"] == pytest.approx(old.action_at(0.13 + delay)[0], abs=1e-5)
    finally:
        executor.close()


def test_spline_handover_cannot_use_an_expired_endpoint():
    plan = BSplineActionPlan(("q",), [0] * 4 + [0.25] * 4, [[0], [1], [2], [3]])
    with pytest.raises(ValueError, match=r"delay_s=0\.125000.*remaining_s=0\.125000"):
        committed_prefix(plan, offset_s=0.125, fps=30, delay_s=0.125)


def test_dense_blend_only_changes_shared_unexpired_rows_and_keeps_discrete_values():
    names = ("joint", "speed", "fixed")
    old = DenseActionPlan(names, [[i, -1, 0.3] for i in range(7)], 0.1)
    new = DenseActionPlan(names, [[i + 13, 1, 0.3] for i in range(7)], 0.1)
    result = new.blend_from(old, previous_age_s=0.3, age_s=0, direct=("speed",))
    assert [r[0] for r in result.actions] == pytest.approx([5, 8, 11, 14, 17, 18, 19])
    assert all(r[1:] == (1, 0.3) for r in result.actions)
    assert old.actions[3] == (3, -1, 0.3) and new.actions[0][0] == 13
    # At receipt row 0 is past. Only row 1 fits before the old age limit.
    late = new.blend_from(old, previous_age_s=0.41, age_s=0.11, max_age_s=0.5)
    assert late.actions[1][0] == pytest.approx(9)
    assert late.actions[2:] == new.actions[2:]
    assert new.blend_from(old, previous_age_s=0.71, age_s=0) is new
    with pytest.raises(ValueError, match="layout"):
        new.blend_from(DenseActionPlan(("other",), [[1]], 0.1), previous_age_s=0, age_s=0)


def test_async_blend_retries_cold_start_and_uses_actual_delivery_time():
    clock = SimpleNamespace(now=10.0)
    worker = Worker()
    policy = SimpleNamespace(
        names=["q"], fps=10, reset=Mock(), validate_blend=Mock(), blend_generation=1,
        blend_direct=(), plan_capabilities=PlanCapabilities(),
        predict_plan=Mock(side_effect=[
            DenseActionPlan(("q",), [[v]] * 7, 0.1) for v in [99, 0, 10, 20]
        ]),
    )
    executor = TrajectoryExecutor(
        policy, ExecutionConfig(enabled=True, continuity="blend", replan_interval_s=0.5),
        clock=lambda: clock.now, executor=worker,
    )

    def step(now, sampled=None):
        clock.now = now
        return executor.select_action(SimpleNamespace(request_started_s=sampled or now))

    assert step(10) is None
    clock.now = 10.81
    worker.complete()
    assert step(10.81, 10) is None and len(worker.jobs) == 1
    assert step(10.82) is None
    worker.complete()
    assert step(10.93) == {"q": 0}
    step(11.13)
    assert len(worker.jobs) == 3
    worker.complete()
    # Two rows have elapsed on the incoming plan. One complete overlap row remains.
    assert step(11.34)["q"] == pytest.approx(5)
    assert policy.predict_plan.call_args.kwargs == {"prefix": None, "continuity": "none"}
    policy.blend_generation += 1
    step(11.45)
    worker.complete()
    assert step(11.56) == {"q": 20}
    executor.close()


@pytest.mark.parametrize("kind", ["tcp", "bspline"])
def test_blend_rejects_non_dense_plans(kind):
    with pytest.raises(ValueError, match="dense"):
        PlanCapabilities(kinds=(kind,)).resolve(ExecutionConfig(enabled=True, continuity="blend"))

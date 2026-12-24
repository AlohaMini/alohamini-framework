"""Local chunk scheduling and single-worker execution of physical-time plans."""

import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from alohamini.trajectory import (
    BSplineActionPlan,
    DenseActionPlan,
    committed_prefix,
    plan_from_dict,
)
from alohamini.trajectory.execution import prediction_timing


def prepare_execution(policy, config=None, *, control_fps=None, blend_steps=None):
    """Select protection from checkpoint action semantics, scheduling separately."""
    from alohamini.trajectory.execution import ExecutionConfig

    if isinstance(policy, TrajectoryExecutor):
        return policy
    config = ExecutionConfig() if config is None else config
    tcp = getattr(policy, "tcp_reference_actions", False) is True
    if config.continuity == "blend" and not config.enabled:
        policy.plan_capabilities.validate(config)
        horizon = policy.validate_blend()
        if control_fps is not None and policy.fps != control_fps:
            raise ValueError("Evaluation FPS must match the checkpoint")
        if blend_steps is None:
            blend_steps = getattr(policy.config, "n_action_steps", None)
        if type(blend_steps) is not int or blend_steps < 1 or (
            horizon is not None and blend_steps >= horizon
        ):
            raise ValueError(
                "Blending needs positive --policy.n_action_steps shorter than the predicted chunk"
            )
        policy.blend_steps = blend_steps
        policy.execution = dict(config.to_dict(), n_action_steps=blend_steps)
        policy.reset()
        return policy
    if config.enabled or tcp:
        return TrajectoryExecutor(policy, config, control_fps=control_fps)
    if config != ExecutionConfig(
        max_prediction_age_s=config.max_prediction_age_s,
        startup_timeout_s=config.startup_timeout_s,
    ):
        raise ValueError("Synchronous tracking options require a TCP action checkpoint")
    if control_fps is not None and policy.fps != control_fps:
        raise ValueError("Evaluation FPS must match the checkpoint")
    if config != ExecutionConfig():
        policy.execution = config.to_dict()
    return policy


class TrajectoryExecutor:
    # select_action never blocks the control loop, including sync scheduling.
    asynchronous = True

    def __init__(self, policy, config, *, clock=time.monotonic, executor=None, control_fps=None):
        if not config.enabled and policy.plan_capabilities.kinds != ("tcp",):
            raise ValueError("Synchronous trajectory tracking requires a TCP action checkpoint")
        config = policy.plan_capabilities.resolve(config)
        if config.continuity == "blend":
            policy.validate_blend()
        self.policy, self.settings, self.clock = policy, config, clock
        self.fps = policy.fps if control_fps is None else control_fps
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Trajectory control FPS must be finite and positive")
        self.executor, self.future = executor, None
        self.generation, self.closed = 0, False
        self.worker_generation = None
        self.execution = config.to_dict()
        self.reset()

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def reset(self):
        self.generation += 1
        self.origin = self.clock()
        self.plan = self.plan_sampled_s = None
        self.plan_generation = None
        self.plan_started_s = self.sync_wait_since = None
        self.staged = None
        self.expired_start_sample_s = None
        self.last_expiry = None
        self.last_tick = -1
        self.latency_s = 0.0
        self.execution_timing = None
        self.tcp_tracker = None
        if self.policy.plan_capabilities.kinds == ("tcp",):
            from alohamini.trajectory.tcp_execution import TCPTracker

            self.tcp_tracker = TCPTracker(fps=self.fps, settings=self.settings.tcp_tracking)
        self.task_at_reset = getattr(self.policy, "task", None)

    def close(self):
        self.closed = True
        self.reset()
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)

    def _predict(self, snapshot, prefix, generation):
        if self.worker_generation != generation:
            self.policy.reset()
            self.worker_generation = generation
        plan = self.policy.predict_plan(
            snapshot, prefix=prefix, continuity=self.settings.model_continuity
        )
        return plan, self.clock()

    def _activate(self, plan, sampled_s, now):
        if self.settings.continuity == "blend":
            generation = self.policy.blend_generation
            if self.plan is not None and generation == self.plan_generation:
                plan = plan.blend_from(
                    self.plan, previous_age_s=now - self.plan_sampled_s, age_s=now - sampled_s,
                    direct=self.policy.blend_direct, max_age_s=self.settings.max_prediction_age_s,
                )
            self.plan_generation = generation
        self.plan, self.plan_sampled_s = plan, sampled_s
        self.expired_start_sample_s = self.last_expiry = None
        self.plan_started_s = sampled_s if self.settings.enabled else now
        self.sync_wait_since = None

    def select_action(self, snapshot):
        if self.closed:
            raise RuntimeError("Trajectory executor is closed")
        if getattr(self.policy, "task", None) != self.task_at_reset:
            self.reset()
        now = self.clock()
        if self.plan is None and now - self.origin > self.settings.startup_timeout_s:
            detail = f" (last expiry: {self.last_expiry})" if self.last_expiry else ""
            raise RuntimeError(f"Trajectory prediction startup timed out{detail}")
        tick = max(0, math.floor((now - self.origin) * self.fps))
        if self.future is not None and self.future.done():
            future, self.future = self.future, None
            generation, sampled_s, submitted_s = self.pending
            if generation == self.generation:
                plan, finished_s = future.result()
                # Serialization validation also ensures a worker-owned, immutable CPU plan.
                plan = plan_from_dict(plan.to_dict(), names=self.names)
                if plan.to_dict()["kind"] not in self.policy.plan_capabilities.kinds:
                    raise ValueError("Policy returned an undeclared trajectory type")
                if self.settings.continuity == "blend" and (
                    plan.start_s != 0 or len(plan.actions) < 2
                ):
                    raise ValueError("Blending requires a multi-step action chunk starting at zero")
                if not self.settings.enabled:
                    from dataclasses import replace

                    steps = getattr(getattr(self.policy, "config", None), "n_action_steps", None)
                    if steps is not None:
                        plan = replace(plan, actions=plan.actions[:steps])
                self.latency_s = max(0, finished_s - sampled_s)
                age = now - sampled_s
                expired = (
                    age < 0
                    or age >= self.settings.max_prediction_age_s
                    or (self.settings.enabled and age >= plan.end_s)
                )
                if expired and getattr(plan, "kind", None) != "tcp":
                    detail = (
                        f"age_s={age:.4f}, worker_s={finished_s - submitted_s:.4f}, "
                        f"plan_end_s={plan.end_s:.4f}, "
                        f"max_age_s={self.settings.max_prediction_age_s:.4f}"
                    )
                    retry = isinstance(plan, (BSplineActionPlan, DenseActionPlan))
                    if self.plan is not None or age < 0 or not retry:
                        raise RuntimeError(
                            f"Trajectory prediction expired before execution ({detail})"
                        )
                    # A cold first call can outlast the plan. Never rebase an expired plan.
                    if self.expired_start_sample_s is None:
                        logging.getLogger(__name__).warning(
                            "Discarding expired startup %s (%s). Waiting for new input.",
                            "spline" if isinstance(plan, BSplineActionPlan) else "chunk",
                            detail,
                        )
                    self.expired_start_sample_s = sampled_s
                    self.last_expiry = detail
                if expired:
                    if self.tcp_tracker is not None:
                        self.tcp_tracker.needs_replan = True
                elif self.settings.enabled and age < plan.start_s:
                    self.staged = (plan, sampled_s)
                else:
                    self._activate(plan, sampled_s, now)

        if self.staged is not None:
            candidate, sampled_s = self.staged
            if now >= sampled_s + candidate.start_s:
                self._activate(candidate, sampled_s, now)
                self.staged = None

        sampled_s = snapshot.request_started_s
        if not math.isfinite(sampled_s) or sampled_s > now:
            raise ValueError("Observation has an invalid local monotonic timestamp")
        delay, lead = prediction_timing(
            self.settings,
            self.plan,
            fps=self.fps,
            latency_s=self.latency_s,
            observation_age_s=now - sampled_s,
        )
        due = self.plan is None
        if self.plan is not None and self.settings.enabled:
            deadline = min(self.plan.end_s, self.settings.max_prediction_age_s)
            if self.settings.replan_interval_s is not None:
                deadline = min(deadline, self.settings.replan_interval_s)
            due = now - self.plan_sampled_s >= deadline - lead
        if self.tcp_tracker is not None:
            if self.settings.enabled:
                due = due or self.tcp_tracker.needs_replan
            elif self.plan is not None:
                completed = (
                    self.tcp_tracker.completed(self.plan)
                    or now - self.plan_sampled_s >= self.settings.max_prediction_age_s
                ) and self.tcp_tracker.failed_plan is not self.plan
                if completed and self.sync_wait_since is None:
                    self.sync_wait_since = now
                due = (
                    completed
                    or self.tcp_tracker.status == "holding"
                    or now - self.plan_sampled_s >= self.settings.max_prediction_age_s
                ) and self.tcp_tracker.stationary
                if (
                    self.sync_wait_since is not None
                    and now - self.sync_wait_since > self.settings.startup_timeout_s
                ):
                    raise RuntimeError("Synchronous TCP prediction wait timed out")
        newer = self.plan_sampled_s is None or sampled_s > self.plan_sampled_s
        if self.expired_start_sample_s is not None:
            newer = sampled_s > self.expired_start_sample_s
        if self.future is None and self.staged is None and due and newer:
            prefix = None
            spline = isinstance(self.plan, BSplineActionPlan)
            if (
                self.plan is not None
                and self.settings.continuity != "blend"
                and getattr(self.plan, "kind", None) != "tcp"
                and (not spline or self.settings.continuity == "phase")
            ):
                prefix = committed_prefix(
                    self.plan, sampled_s - self.plan_sampled_s, self.fps, delay
                )
            if self.executor is None:
                self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trajectory")
            self.pending = (self.generation, sampled_s, now)
            self.future = self.executor.submit(
                self._predict, deepcopy(snapshot), prefix, self.generation
            )

        if tick <= self.last_tick:
            return None
        if self.plan is None:
            return None
        age = now - self.plan_sampled_s
        elapsed = now - self.plan_started_s
        if now < self.plan_started_s + self.plan.start_s:
            return None
        tcp = getattr(self.plan, "kind", None) == "tcp"
        if elapsed >= min(self.plan.end_s, self.settings.max_prediction_age_s) and not tcp:
            raise RuntimeError("Trajectory plan exhausted or expired")
        # Subtracting a large clock origin can round just below a valid start.
        if tcp:
            from alohamini.trajectory.tcp_execution import TCPTracker

            if self.tcp_tracker is None:
                self.tcp_tracker = TCPTracker(fps=self.fps, settings=self.settings.tcp_tracking)
            values = self.tcp_tracker.step(
                self.plan,
                snapshot,
                elapsed,
                now,
                expired=age >= self.settings.max_prediction_age_s,
                holding=(
                    not self.settings.enabled
                    and (
                        self.tcp_tracker.completed(self.plan)
                        or age >= self.settings.max_prediction_age_s
                    )
                ),
            )
        else:
            values = self.plan.action_at(max(self.plan.start_s, elapsed))
        self.last_tick = tick
        self.execution_timing = dict(
            observation_request_started_s=self.plan_sampled_s,
            execution_elapsed_s=elapsed,
            prediction_age_s=age,
            inference_delay_s=self.latency_s,
        )
        if isinstance(self.plan, BSplineActionPlan):
            self.execution_timing["plan_end_s"] = self.plan.end_s
        if tcp:
            governor = self.tcp_tracker.reference_governor
            self.execution_timing.update(
                tcp_reference_elapsed_s=governor.elapsed_s,
                tcp_reference_rate=governor.rate,
            )
        return dict(zip(self.names, values, strict=True))

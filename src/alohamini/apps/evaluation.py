# Copyright 2024-2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from examples/alohamini/evaluate_bi.py and evaluation_safety.py.
"""Synchronous policy episodes using Host snapshots, commands and local recording."""

import importlib
import json
import logging
import math
import statistics
import time
from collections.abc import Mapping
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from alohamini._validation import finite_number
from alohamini.apps._terminal_panel import (
    ANSI_BOLD,
    ANSI_CYAN,
    ANSI_DIM,
    ANSI_GREEN,
    ANSI_YELLOW,
    LivePanel,
    style_text,
    suppress_terminal_echo,
)
from alohamini.apps.replay import TargetRanges, check_calibration
from alohamini.apps.teleop_monitor import hold_status_text, lift_height_text, peak_current_text
from alohamini.apps.teleoperation import ready_units, stop_owned_robot
from alohamini.client import (
    CameraReadiness,
    HostClient,
    control_feedback_valid,
    format_missing_cameras,
)
from alohamini.datasets.record import (
    HOST_REQUEST_SEMANTICS,
    LocalDataset,
    motor_feedback_frame,
    preserve_dataset,
    state_names,
)
from alohamini.errors import ResponseTimeoutError
from alohamini.paths import WorkspacePaths
from alohamini.protocol import IDLE_LEASE
from alohamini.trajectory.execution import ExecutionConfig

_CAMERA_WARMUP_S = 1.0
_IDLE_ACK_TIMEOUT_S = 1.0


def _options(fps, duration_s):
    finite_number(duration_s, "evaluation duration")
    if type(fps) is not int or not 1 <= fps <= 30 or duration_s <= 0:
        raise ValueError("Evaluation requires fps in [1, 30] and a positive duration")


def _action(value, names, snapshot, *, ranges=None):
    """Validate policy requests; Host mapping owns normalized saturation."""
    if not isinstance(value, Mapping) or set(value) != set(names):
        raise ValueError("Policy must return every named absolute Host target, without extra keys")
    for name in names:
        finite_number(value[name], name)
    action = {name: float(value[name]) for name in names}
    if ranges is None:
        ranges = TargetRanges(names, snapshot)
    ranges.check_policy_action(action)
    return action


def _recordable(snapshot, cameras, previous):
    """RecordingGate.frame_ready semantics; never gate policy execution on capture cadence."""
    if previous is not None and snapshot.request_started_s <= previous.request_started_s:
        return False
    if not cameras:
        return True
    timing = snapshot.payload.get("_host_timing", {})
    stamps = timing.get("camera_capture_monotonic_s", {})
    if not all(name in snapshot.images and name in stamps for name in cameras):
        return False
    values = [stamps[name] for name in cameras]
    if not all(math.isfinite(v) for v in values) or max(values) - min(values) > 0.05:
        return False
    if previous is not None:
        old = previous.payload["_host_timing"]["camera_capture_monotonic_s"]
        if any(stamps[name] <= old[name] for name in cameras):
            return False
    state_time = timing.get("state_sample_finished_monotonic_s")
    return state_time is not None and abs(statistics.median(values) - state_time) <= 0.1


class EvaluationGuard:
    """Check feedback/session health without pausing on contact reports."""

    def __init__(self, client, robot_model):
        self.client, self.robot_model = client, robot_model
        self.context = None
        self.ready = False
        self.reason = None
        self._hold_events = 0
        self._held_joints = ()
        self._last_hold_warning = -math.inf

    def check(self, snapshot):
        safety = snapshot.payload["_safety"]
        if self.context is not None and safety["host_session_id"] != self.context[0]:
            raise RuntimeError("Host restarted; evaluation stopped.")
        if safety.get("control_owner") not in (None, self.client.client_id):
            raise RuntimeError("Another client holds control ownership; evaluation stopped.")
        events = safety.get("joint_hold_events")
        if type(events) is not int or events < 0:
            raise ValueError("Host is missing a valid joint protection counter")
        self.context = (safety["host_session_id"],)
        holds = tuple(sorted(safety.get("joint_holds", {})))
        now = time.monotonic()
        if holds and (
            holds != self._held_joints
            or events != self._hold_events
            or now - self._last_hold_warning >= 5.0
        ):
            logging.warning(
                "Host reported joint hold: %s; evaluation continues submitting targets. "
                "Current Host should not latch regular joints; check the Host version.",
                ", ".join(holds),
            )
            self._last_hold_warning = now
        elif not holds and (self._held_joints or events != self._hold_events):
            logging.info(
                "Host joint hold report cleared (%d total); evaluation continues.", events
            )
        self._held_joints, self._hold_events = holds, events
        self.ready = ready_units(
            snapshot, self.robot_model, self.client.client_id
        ) is not None and control_feedback_valid(snapshot)
        self.reason = None
        if not self.ready:
            if not control_feedback_valid(snapshot):
                self.reason = "Host feedback interrupted or stale"
            else:
                self.reason = "Host has not yet provided controllable full-robot feedback"


def _bind_calibration(policy, snapshot):
    if getattr(policy, "calibration_mode", None) not in (
        "strict",
        "normalized",
        "legacy_normalized",
    ):
        return
    report = policy.bind_robot(snapshot)
    if report is None:
        return
    directory = WorkspacePaths().logs / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"calibration-transfer-{time.time_ns()}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    if report.get("mode") == "model_coordinates":
        logging.info(
            "Verified matching model coordinates; bound current device calibration: %s", path
        )
    elif report.get("mode") == "legacy_normalized":
        logging.warning(
            "Legacy normalized deployment: using current Host calibration with declared "
            "action units; original calibration remains unknown. Deployment record: %s",
            path,
        )
    else:
        logging.warning(
            "Cross-robot normalized mode: using target robot joint ranges; original "
            "end-effector/camera poses are not guaranteed. Calibration diff: %s",
            path,
        )


def _capture_current_targets(policy, snapshot, client_id):
    selected = getattr(policy, "fixed_current", None)
    if isinstance(selected, (list, tuple)) and selected:
        policy.bind_fixed_current(snapshot, client_id)


def _log_fixed_targets(policy, fixed_config):
    if not fixed_config:
        return
    log_dir = WorkspacePaths().logs / "evaluation"
    log_dir.mkdir(parents=True, exist_ok=True)
    report = log_dir / f"fixed-{time.time_ns()}.json"
    details = getattr(policy, "fixed_deployment", None)
    report.write_text(
        json.dumps(
            details if isinstance(details, Mapping) else {"fixed_dimensions": fixed_config},
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(f"Fixed deployment configuration: {report}", flush=True)


def _idle_after_preparation(client, prepared, read, guard):
    """Stop the preparation motion and confirm this owner's idle command before inference."""
    deadline = time.monotonic() + _IDLE_ACK_TIMEOUT_S
    idle = None
    while time.monotonic() < deadline:
        snapshot = read(fresh=True)
        if snapshot is not None and guard.ready:
            status = snapshot.payload["_safety"]
            if status["control_epoch"] != prepared.control_epoch:
                raise RuntimeError("Host control epoch changed before idle confirmation")
            if status["control_owner"] == client.client_id:
                if idle is None:
                    idle = client.send_command({IDLE_LEASE: 1}, based_on=snapshot)
                elif (
                    status["command"] == asdict(idle)
                    and status["phase"] == "ready"
                    and status.get("target_source") == "idle"
                ):
                    return
        time.sleep(0.02)
    raise TimeoutError("Host did not confirm idle after fixed-target preparation")


def _confirm_first_action(observation, current, fixed_targets, metadata):
    """Check the pose and control lease without rebasing the prediction on newer feedback."""
    from alohamini.fixed import limits

    status = current.payload["_safety"]
    if (
        status["phase"] != "ready"
        or status["control_epoch"] != observation.payload["_safety"]["control_epoch"]
    ):
        return False
    for name, target in fixed_targets.items():
        if abs(current.payload[name] - target) > limits(name, metadata)[1]:
            raise RuntimeError(f"Fixed target no longer held: {name}")
    return True


_DAGGER_KEYS_HINT = "Space pause/resume | Tab takeover | Esc quit"


def _format_mmss(remaining_s: float) -> str:
    total = max(0, math.ceil(remaining_s))
    minutes, seconds = divmod(total, 60)
    return f"{minutes:02d}:{seconds:02d}"


def format_evaluation_panel(
    *,
    mode: str,
    remaining_s: float,
    fps: int,
    eval_hz: float | None = None,
    sent_hz: float | None = None,
    changed: int | None = None,
    commands: int | None = None,
    episode_number: int | None = None,
    total_episodes: int | None = None,
    payload: dict | None = None,
    fresh: bool = False,
    show_dagger_keys: bool = False,
    color: bool = False,
) -> list[str]:
    """Build a compact fixed status panel for policy evaluation and reset on TTYs."""
    sep = style_text("  |  ", ANSI_DIM, enabled=color)
    title = style_text("AlohaMini Evaluate", ANSI_BOLD, enabled=color)
    mode_key = mode.lower()
    if mode_key == "eval":
        badge = style_text("[EVAL]", ANSI_GREEN, enabled=color)
    elif mode_key == "human":
        badge = style_text("[HUMAN]", ANSI_CYAN, enabled=color)
    else:
        badge = style_text(f"[{mode_key.upper()}]", ANSI_YELLOW, enabled=color)

    header_parts: list[str] = []
    if episode_number is not None:
        ep_text = (
            f"Ep {episode_number}/{total_episodes}"
            if total_episodes is not None
            else f"Ep {episode_number}"
        )
        header_parts.append(ep_text)
    header_parts.append(f"{_format_mmss(remaining_s)} left")
    if commands is not None and mode_key != "reset":
        header_parts.append(f"{commands} cmds")
    header = f"{title}  {badge}  {sep.join(header_parts)}"

    lines = [header]
    if mode_key != "reset":
        eval_text = (
            f"eval {eval_hz:5.1f}/{fps} Hz"
            if eval_hz is not None
            else f"eval {'--':>5}/{fps} Hz"
        )
        sent_text = f"sent {sent_hz:5.1f} Hz" if sent_hz is not None else f"sent {'--':>5} Hz"
        rate_label = style_text(f"{'Rate':<6}", ANSI_CYAN, enabled=color)
        rate_line = f"  {rate_label} {eval_text:<16}{sep}{sent_text}"
        if changed is not None:
            rate_line += f"{sep}changed {changed}"
        lines.append(rate_line)

    lift = (
        lift_height_text(payload, spaced=True)
        if (payload is not None and fresh)
        else f"{'n/a':>8}"
    )
    hold_text = hold_status_text(payload, fresh=fresh)
    peak = peak_current_text(payload, compact=True) if (payload is not None and fresh) else "n/a"
    body_label = style_text(f"{'Body':<6}", ANSI_CYAN, enabled=color)
    lines.append(f"  {body_label} {f'lift {lift}':<16}{sep}hold {hold_text:<7}{sep}peak {peak}")
    if show_dagger_keys and mode_key != "reset":
        lines.append(style_text(f"  {'Keys':<6} {_DAGGER_KEYS_HINT}", ANSI_DIM, enabled=color))
    return lines


def run_evaluation(
    client,
    policy,
    robot_model,
    *,
    fps=30,
    duration_s=60,
    dataset=None,
    intervention=None,
    stop_event=None,
    on_episode_start=None,
    on_episode_end=None,
    episode_number=None,
    total_episodes=None,
):
    """Run one episode. The caller owns the client, policy and optional open dataset.

    policy.robot_metadata must describe its trained absolute command coordinates;
    reset() clears temporal/chunk state and select_action(snapshot) returns named
    Host targets. No framework, vector order or end-effector transform is inferred.
    Gripper holds are enforced by Host; joint stall reports do not pause the policy.
    Prolonged feedback loss pauses the episode without input.
    Host restart, calibration changes or another controller end it.
    A synchronous policy cannot be interrupted here;
    the independent Host watchdog remains active while it computes.
    """
    _options(fps, duration_s)
    from alohamini.fixed import FixedGuard, restore, validate

    execution = getattr(policy, "execution", None)
    if not isinstance(execution, Mapping):
        execution = {}
    budgets = ExecutionConfig(
        startup_timeout_s=execution.get("startup_timeout_s", ExecutionConfig.startup_timeout_s),
        max_prediction_age_s=execution.get(
            "max_prediction_age_s", ExecutionConfig.max_prediction_age_s
        ),
    )

    fixed_config = getattr(policy, "fixed_dimensions", None)
    if not isinstance(fixed_config, Mapping):
        fixed_config = None
    fixed_targets = validate(fixed_config, robot_model)
    metadata = deepcopy(policy.robot_metadata)
    fixed_guard = FixedGuard(fixed_config, metadata)
    guard = EvaluationGuard(client, robot_model)
    names = state_names(robot_model)
    identity = None
    commands = 0
    live_metadata = reference = None
    last_snapshot = last_recorded = None
    last_saturation_warning = -math.inf
    last_camera_warning = -math.inf
    last_timeout_warning = -math.inf
    wait_reason = None

    def report_wait(reason):
        nonlocal wait_reason
        if reason != wait_reason:
            if reason is None:
                logging.info("Evaluation resumed sending actions.")
            else:
                logging.warning("%s; pausing action transmission until recovery.", reason)
            wait_reason = reason

    def checked_read(*, images=False, fresh=False):
        nonlocal last_snapshot, last_timeout_warning
        try:
            read = client.refresh if fresh else client.read
            snapshot = read(include_images=images)
        except ResponseTimeoutError:
            if not fresh and control_feedback_valid(last_snapshot):
                if images and not last_snapshot.images:
                    return None  # A state-only handshake cannot supply the first policy image.
                if time.monotonic() - last_timeout_warning >= 5.0:
                    logging.warning(
                        "Host response timed out; continuing evaluation with last valid feedback."
                    )
                    last_timeout_warning = time.monotonic()
                # Keep the original timestamps; cached reads never renew blind control.
                return last_snapshot
            return None
        guard.check(snapshot)
        if live_metadata is not None and snapshot.payload["_robot_metadata"] != live_metadata:
            raise RuntimeError(
                "Host model/calibration/camera configuration changed; evaluation stopped"
            )
        if (
            reference is not None
            and snapshot.payload.get("lift_axis.reference_sequence") != reference
        ):
            raise RuntimeError("Host lift reference changed; evaluation stopped")
        last_snapshot = snapshot
        return snapshot

    try:
        # A successful connection handshake does not guarantee the next reply
        # arrives within one 200 ms poll. Use the same bounded startup allowance.
        startup_deadline = time.monotonic() + 5.0
        initial = checked_read()
        while initial is None and time.monotonic() < startup_deadline:
            time.sleep(min(0.02, max(0, startup_deadline - time.monotonic())))
            initial = checked_read()
        if initial is None:
            raise ResponseTimeoutError("No initial Host feedback for evaluation")
        _bind_calibration(policy, initial)
        metadata = deepcopy(policy.robot_metadata)
        check_calibration(metadata, initial)
        _capture_current_targets(policy, initial, client.client_id)
        fixed_config = getattr(policy, "fixed_dimensions", None)
        if not isinstance(fixed_config, Mapping):
            fixed_config = None
        fixed_targets = validate(fixed_config, robot_model)
        fixed_guard = FixedGuard(fixed_config, metadata)
        target_ranges = TargetRanges(names, initial)
        live_metadata = deepcopy(initial.payload["_robot_metadata"])
        reference = initial.payload.get("lift_axis.reference_sequence")
        if type(reference) is not int or reference < 0:
            raise ValueError("Evaluation requires the Host lift reference sequence")
        cameras = tuple(live_metadata.get("cameras", ()))
        if dataset is not None and (dataset.robot_metadata != live_metadata or dataset.fps != fps):
            raise ValueError("Evaluation dataset must match the live Host metadata and FPS")
        idle_epoch = None
        if fixed_targets:
            identity = restore(
                client,
                robot_model,
                fixed_config,
                cancelled=(stop_event.is_set if stop_event is not None else None),
                expected_metadata=live_metadata,
                expected_snapshot=initial,
            )
            if initial.payload["_safety"].get("supports_idle_lease") is True:
                _idle_after_preparation(client, identity, checked_read, guard)
                # No active command to stop if the first prediction fails.
                idle_epoch = identity.control_epoch
                identity = None
        policy.reset()
        started = time.monotonic()
        if on_episode_start is not None:
            on_episode_start(started)
        deadline = started + duration_s
        first_action_deadline = started + budgets.startup_timeout_s

        def episode_ended():
            if stop_event is not None and stop_event.is_set():
                return True
            now = time.monotonic()
            if now >= deadline:
                return True
            if not commands and now >= first_action_deadline:
                raise TimeoutError("Timed out waiting for the first action")
            return False

        manifest = getattr(policy, "manifest", None)
        policy_cameras = tuple(manifest["cameras"]) if isinstance(manifest, Mapping) else cameras

        def confirm_start(observation):
            # One fresh status for the transition to motion. Only a sleeping encoder
            # needs additional polls, and those cannot renew the original input.
            waiting = None
            until = time.monotonic() + _CAMERA_WARMUP_S
            while not episode_ended():
                current = checked_read(images=bool(policy_cameras), fresh=True)
                if current is None or not guard.ready:
                    return False
                if not _confirm_first_action(observation, current, fixed_targets, metadata):
                    return False
                if waiting is None and all(name in current.images for name in policy_cameras):
                    return True
                if waiting is None:
                    waiting = CameraReadiness(policy_cameras, fps=fps)
                missing = waiting.pending(current)
                if not missing:
                    return True
                if time.monotonic() + waiting.retry_period_s >= until:
                    raise ValueError(
                        "Missing policy camera: " + format_missing_cameras(current, missing)
                    )
                time.sleep(waiting.retry_period_s)
            return False

        camera_startup_deadline = min(deadline, started + _CAMERA_WARMUP_S)
        camera_startup = CameraReadiness(policy_cameras, fps=fps)
        panel = LivePanel()
        use_panel = panel.is_interactive()
        echo_stack = ExitStack()
        if use_panel and intervention is not None:
            echo_stack.enter_context(suppress_terminal_echo())
        if not use_panel:
            print("Starting evaluation", flush=True)
        restart_pending = False
        report_started = started
        selected = submitted_count = changed = 0
        last_action = None
        last_eval_hz = last_sent_hz = last_changed = None
        watchdog_events = initial.payload["_safety"].get("watchdog_events", 0)

        def _render_eval_panel(now_t: float) -> None:
            if not use_panel:
                return
            phase = getattr(intervention, "phase", None) if intervention is not None else None
            if wait_reason is not None:
                mode = "waiting"
            elif phase in ("human", "paused", "aligning", "ready"):
                mode = phase
            else:
                mode = "eval"
            snap_payload = last_snapshot.payload if last_snapshot is not None else None
            fresh = (
                last_snapshot is not None
                and wait_reason is None
                and guard.ready
                and snap_payload.get("_safety", {}).get("feedback_valid") is True
            )
            panel.render(
                format_evaluation_panel(
                    mode=mode,
                    remaining_s=max(0.0, deadline - now_t),
                    fps=fps,
                    eval_hz=last_eval_hz,
                    sent_hz=last_sent_hz,
                    changed=last_changed,
                    commands=commands,
                    episode_number=episode_number,
                    total_episodes=total_episodes,
                    payload=snap_payload,
                    fresh=fresh,
                    show_dagger_keys=intervention is not None,
                    color=panel.supports_color(),
                )
            )

        _render_eval_panel(started)
        while not episode_ended():
            loop_started = time.monotonic()
            report_window_s = 1.0 if use_panel else 2.0
            if loop_started - report_started >= report_window_s:
                elapsed = loop_started - report_started
                last_eval_hz = selected / elapsed
                last_sent_hz = submitted_count / elapsed
                last_changed = changed
                if use_panel:
                    _render_eval_panel(loop_started)
                else:
                    print(
                        f"[EVAL] select_hz={last_eval_hz:.1f} "
                        f"sent_hz={last_sent_hz:.1f} target_changes={changed}",
                        flush=True,
                    )
                report_started = loop_started
                selected = submitted_count = changed = 0
            previous_context = guard.context
            observation = checked_read(images=bool(cameras))
            if episode_ended():
                break
            if observation is None or not guard.ready:
                report_wait(guard.reason or "Host feedback interrupted or stale")
                if intervention is not None and not restart_pending:
                    intervention.feedback_lost(last_snapshot, policy, dataset)
                if intervention is not None:
                    intervention.poll_disconnected()
                    if intervention.stopped:
                        break
                restart_pending = True
                time.sleep(min(1 / fps, max(0, deadline - time.monotonic())))
                continue
            if fixed_targets:
                fixed_guard.check(observation)
            if not commands and idle_epoch is not None:
                epoch = observation.payload["_safety"]["control_epoch"]
                if epoch != idle_epoch:
                    # An unused idle lease can expire while an async worker is running.
                    idle_epoch = epoch
                    restart_pending = True
            if restart_pending or guard.context != previous_context:
                policy.reset()
                # A gap in image requests can put the Host JPEG encoders to sleep.
                # Re-arm once on recovery, keeping the deadline bounded across retries.
                if policy_cameras and camera_startup is None:
                    camera_startup = CameraReadiness(policy_cameras, fps=fps)
                    camera_startup_deadline = min(deadline, time.monotonic() + _CAMERA_WARMUP_S)
                restart_pending = False
            if intervention is not None:
                current_watchdog = observation.payload["_safety"].get("watchdog_events", 0)
                if current_watchdog != watchdog_events:
                    intervention.feedback_lost(observation, policy, dataset)
                    watchdog_events = current_watchdog
                intervention.handle_events(observation, policy, dataset, now=time.monotonic())
                if intervention.stopped:
                    break
                manual_action = intervention.action(observation, now=time.monotonic())
            else:
                manual_action = None
            if policy_cameras and manual_action is None:
                if camera_startup is not None:
                    missing = camera_startup.pending(observation)
                    next_tick = loop_started + camera_startup.retry_period_s
                    now = time.monotonic()
                    if missing and max(now, next_tick) < camera_startup_deadline:
                        time.sleep(max(0, next_tick - now))
                        continue
                    camera_startup = None
                else:
                    missing = [name for name in policy_cameras if name not in observation.images]
                if missing:
                    raise ValueError(
                        "Missing policy camera: " + format_missing_cameras(observation, missing)
                    )
                timing = observation.payload.get("_host_timing", {})
                stamps = timing.get("camera_capture_monotonic_s", {})
                # Camera/state skew is a diagnostic, not a policy queue reset.
                # The source evaluator consumes the available image on every tick.
                state_end = timing.get("state_sample_finished_monotonic_s")
                delayed = {
                    name: round(abs(state_end - stamps[name]), 3)
                    for name in policy_cameras
                    if state_end is not None
                    and name in stamps
                    and abs(state_end - stamps[name]) > 0.25
                }
                if delayed and time.monotonic() - last_camera_warning >= 5.0:
                    logging.warning(
                        "Policy camera/state time difference (s): %s; "
                        "continuing with available images. Check camera capture if persistent.",
                        delayed,
                    )
                    last_camera_warning = time.monotonic()
            if dataset is not None:
                dataset.check_writer()
            inference_started = time.monotonic()
            # Preserve the exact input for recording even if a policy mutates its argument.
            value = (policy.select_action(deepcopy(observation))
                     if manual_action is None else manual_action)
            if intervention is not None and manual_action is None:
                # A pause requested during synchronous inference invalidates its
                # result before it can reach the Host.
                intervention.handle_events(
                    observation, policy, dataset, now=time.monotonic(), refresh=checked_read
                )
                if intervention.stopped:
                    break
                if intervention.phase != "policy":
                    continue
            if value is None and getattr(policy, "asynchronous", False) is True:
                time.sleep(max(0, min(loop_started + 1 / fps, deadline) - time.monotonic()))
                continue
            selected += int(manual_action is None)
            inference_finished = time.monotonic()
            if episode_ended():
                break
            if not commands and idle_epoch is not None and control_feedback_valid(observation):
                confirmed = confirm_start(observation)
                if episode_ended():
                    break
                if not confirmed:
                    report_wait(
                        "Need to reconfirm full-robot feedback and control ownership "
                        "before first action"
                    )
                    restart_pending = True
                    continue
            age = time.monotonic() - observation.request_started_s
            if not control_feedback_valid(observation) or age >= budgets.max_prediction_age_s:
                report_wait(
                    "Observation expired before action generation finished; discarded action "
                    f"(inference {inference_finished - inference_started:.3f}s, "
                    f"observation age {age:.3f}s)"
                )
                if intervention is not None and not restart_pending:
                    intervention.feedback_lost(observation, policy, dataset)
                restart_pending = True
                time.sleep(min(1 / fps, max(0, deadline - time.monotonic())))
                continue
            requested = {**value, **fixed_targets} if fixed_targets else value
            action = _action(requested, names, observation, ranges=target_ranges)
            outside = target_ranges.saturation_requests(action)
            if outside and time.monotonic() - last_saturation_warning >= 1.0:
                logging.warning(
                    "Policy requests exceed saturating ranges; submitting unchanged for "
                    "Host-side saturation (not execution acknowledgement): %s",
                    outside,
                )
                last_saturation_warning = time.monotonic()
            submitted = client.send_command(action, based_on=observation)
            if submitted is None:
                # Like the source send_action() path, a dropped send consumes this
                # tick but does not rewind the policy to the start of its chunk.
                report_wait("Action not queued (send backpressure or stale feedback)")
                time.sleep(max(0, min(1 / fps, deadline - time.monotonic())))
                continue
            report_wait(None)
            identity = submitted
            sent_at = time.monotonic()
            commands += 1
            submitted_count += 1
            if last_action is not None and any(
                abs(action[name] - last_action[name]) > 1e-6 for name in names
            ):
                changed += 1
            last_action = action
            # Submission is not execution acknowledgement. Later feedback carries
            # accepted targets; a slow/missing ACK must not stretch every action.
            record_tick = intervention is None or intervention.recording
            if dataset is not None and record_tick and _recordable(
                observation, cameras, last_recorded
            ):
                payload = observation.payload
                feedback = deepcopy(payload.get("_motor_feedback", {}))
                frame = {
                    "observation.state": [payload[name] for name in names],
                    "action": [action[name] for name in names],
                    **motor_feedback_frame(dataset.features, feedback),
                }
                timing = deepcopy(payload.get("_host_timing", {}))
                start = timing.get("state_sample_started_monotonic_s")
                end = timing.get("state_sample_finished_monotonic_s")
                if start is not None and end is not None:
                    timing["state_sample_monotonic_s"] = (start + end) / 2
                saved = dataset.add_frame(
                    frame,
                    {name: observation.images[name] for name in cameras},
                    {
                        "safety": payload["_safety"],
                        "motor_feedback": feedback,
                        "robot_metadata": live_metadata,
                        "requested_action": action,
                        "action_semantics": HOST_REQUEST_SEMANTICS,
                        **({"fixed_dimensions": fixed_config} if fixed_targets else {}),
                        **({"policy_action": {name: float(value[name]) for name in names}}
                           if intervention is None else intervention.frame_metadata()),
                        **(
                            {"execution_timing": deepcopy(policy.execution_timing)}
                            if isinstance(getattr(policy, "execution_timing", None), dict) else {}
                        ),
                        "issued_command": asdict(identity),
                        "host_timing": timing,
                        "client_timing": {
                            "observation_received_monotonic_s": observation.received_s,
                            "action_sample_started_monotonic_s": inference_started,
                            "action_sample_finished_monotonic_s": inference_finished,
                            "command_sent_monotonic_s": sent_at,
                        },
                    },
                )
                if saved:
                    last_recorded = observation
                if not saved and dataset.queue_overflows == 1:
                    logging.warning(
                        "Dataset writer queue full; evaluation continues, capture gaps are counted"
                    )
            # No catch-up burst and no repeated velocity target while inference blocks.
            if intervention is not None:
                intervention.finish_save(dataset)
            time.sleep(max(0, min(loop_started + 1 / fps, deadline) - time.monotonic()))
        if on_episode_end is not None:
            on_episode_end(time.monotonic())
        if use_panel:
            _render_eval_panel(min(time.monotonic(), deadline))
        return commands
    finally:
        if "echo_stack" in locals():
            echo_stack.close()
        if "panel" in locals():
            panel.finish()
        try:
            stop_owned_robot(client, robot_model, identity)
        finally:
            if intervention is not None:
                intervention.close()
            if getattr(policy, "asynchronous", False) is True:
                policy.reset()


def evaluate(
    host,
    robot_model,
    *,
    policy_factory,
    fps=30,
    episode_time_s=60,
    num_episodes=1,
    reset_time_s=10,
    dataset_name=None,
    task="robot task",
    dagger=None,
):
    """Load a developer-supplied policy factory before opening any robot connection."""
    _options(fps, episode_time_s)
    if dagger is not None:
        from alohamini.apps.collection.dagger import DAggerConfig

        if not isinstance(dagger, DAggerConfig):
            raise TypeError("dagger must be a DAggerConfig")
    finite_number(reset_time_s, "reset duration")
    if type(num_episodes) is not int or num_episodes <= 0 or reset_time_s < 0:
        raise ValueError("Invalid episode count or reset duration")
    factory = policy_factory
    if not callable(factory):
        module, separator, name = policy_factory.partition(":")
        if not separator or not module or not name.isidentifier():
            raise ValueError("--policy must be an importable module:factory")
        factory = getattr(importlib.import_module(module), name, None)
    if not callable(factory):
        raise ValueError("Policy factory is not callable")
    policy = factory()
    if getattr(policy, "tcp_reference_actions", False) is True:
        from alohamini.learning.trajectory_execution import prepare_execution

        policy = prepare_execution(policy, control_fps=fps)
    if not all(callable(getattr(policy, name, None)) for name in ("reset", "select_action")):
        raise ValueError("Policy must provide reset() and select_action(snapshot)")
    if not isinstance(getattr(policy, "robot_metadata", None), Mapping):
        raise ValueError("Policy must declare its trained robot_metadata")
    path = WorkspacePaths().dataset(dataset_name) if dataset_name is not None else None
    if path is not None and Path(path).exists():
        raise FileExistsError(f"Evaluation dataset already exists: {path}")
    if path is not None:
        from alohamini.analysis.provenance import capture_policy, write_evaluation

        evaluation_context = capture_policy(policy)
    fixed_config = getattr(policy, "fixed_dimensions", None)
    if not isinstance(fixed_config, Mapping):
        fixed_config = None
    with ExitStack() as cleanup:
        if getattr(policy, "asynchronous", False) is True:
            cleanup.callback(policy.close)
        keyboard = None
        if dagger is not None:
            from alohamini.apps.collection.dagger import DAggerKeyboard

            keyboard = cleanup.enter_context(DAggerKeyboard())
        client = cleanup.enter_context(
            HostClient(
                host,
                expected_model=robot_model,
                timeout_s=0.2,
                request_window=3,
                prefetch_before_decode=True,
            )
        )
        initial = client.connect_control()
        EvaluationGuard(client, robot_model).check(initial)
        _bind_calibration(policy, initial)
        check_calibration(policy.robot_metadata, initial)
        _capture_current_targets(policy, initial, client.client_id)
        fixed_config = getattr(policy, "fixed_dimensions", None)
        if not isinstance(fixed_config, Mapping):
            fixed_config = None
        _log_fixed_targets(policy, fixed_config)
        leader = None
        if dagger is not None:
            from alohamini.fixed import validate
            from alohamini.hardware.leader import BimanualLeader

            if any(name.startswith("arm_") for name in validate(fixed_config, robot_model)):
                raise ValueError("DAgger currently requires unfixed arm dimensions")
            leader = cleanup.enter_context(BimanualLeader(robot_model, **dagger.leader_options()))
            units = ready_units(initial, robot_model, client.client_id)
            if dagger.handover_mode == "aligned":
                leader.read_handover(units)  # Torque holds require strict full feedback.
            else:
                leader.read(units)
        dataset = None
        if path is not None:
            dataset = LocalDataset(
                path,
                fps=fps,
                task=task,
                robot_metadata=initial.payload["_robot_metadata"],
                **({"fixed_dimensions": fixed_config} if fixed_config else {}),
            )
            cleanup.enter_context(preserve_dataset(dataset))
            write_evaluation(
                path, policy, evaluation_context, fps=fps, task=task, num_episodes=num_episodes
            )
        for episode in range(num_episodes):
            intervention = None
            if dagger is not None:
                from alohamini.apps.collection.dagger import ManualHandover

                intervention = ManualHandover(leader, keyboard, dagger)
                transition = (
                    "align/takeover" if dagger.handover_mode == "aligned" else "relative takeover"
                )
                print(
                    f"DAgger: Space pause/resume; Tab {transition}/end correction; Esc quit.",
                    flush=True,
                )
            if dataset is not None and intervention is None:
                dataset.begin_episode()
            print(f"Eval episode {episode + 1} of {num_episodes}", flush=True)
            count = run_evaluation(
                client,
                policy,
                robot_model,
                fps=fps,
                duration_s=episode_time_s,
                dataset=dataset,
                episode_number=episode + 1,
                total_episodes=num_episodes,
                **({"intervention": intervention} if intervention is not None else {}),
            )
            if dataset is not None:
                dataset.save_episode()
            print(f"Evaluation episode ended: {count} submitted actions", flush=True)
            if intervention is not None and intervention.stopped:
                break
            if episode + 1 < num_episodes:
                deadline = time.monotonic() + reset_time_s
                reset_panel = LivePanel()
                last_reset_s = None
                read_reset = client.refresh if hasattr(client, "refresh") else client.read
                try:
                    while True:
                        remaining_now = deadline - time.monotonic()
                        if remaining_now <= 0:
                            break
                        remaining_int = math.ceil(remaining_now)
                        if remaining_int != last_reset_s:
                            if reset_panel.is_interactive():
                                reset_snap = None
                                try:
                                    reset_snap = read_reset()
                                except ResponseTimeoutError:
                                    pass
                                remaining_after = deadline - time.monotonic()
                                if remaining_after <= 0:
                                    break
                                fresh_reset = (
                                    reset_snap is not None
                                    and reset_snap.payload.get("_safety", {}).get(
                                        "feedback_valid"
                                    )
                                    is True
                                )
                                reset_panel.render(
                                    format_evaluation_panel(
                                        mode="reset",
                                        remaining_s=remaining_after,
                                        fps=fps,
                                        episode_number=episode + 1,
                                        total_episodes=num_episodes,
                                        payload=reset_snap.payload if reset_snap else None,
                                        fresh=fresh_reset,
                                        color=reset_panel.supports_color(),
                                    )
                                )
                                last_reset_s = math.ceil(remaining_after)
                            else:
                                print(
                                    f"\r\033[2K[RESET] {remaining_int}s",
                                    end="",
                                    flush=True,
                                )
                                last_reset_s = remaining_int
                        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
                finally:
                    if reset_panel.is_interactive():
                        reset_panel.finish()
                    else:
                        print(flush=True)

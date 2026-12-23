# Copyright 2024-2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Bimanual leader and keyboard teleoperation loop with low-rate terminal monitor.
"""Leader/keyboard teleoperation in Host command units."""

import logging
import math
import os
import sys
import threading
import time
from contextlib import ExitStack

from alohamini._validation import finite_number
from alohamini.apps._terminal_panel import suppress_terminal_echo, suspend_for_external_write
from alohamini.apps.teleop_monitor import TeleopMonitor
from alohamini.client import HostClient, control_feedback_valid
from alohamini.client import control_session_compatible as _same_control_session
from alohamini.errors import ResponseTimeoutError
from alohamini.hardware.leader import BimanualLeader
from alohamini.inputs.keyboard import BASE_SPEED_LEVELS
from alohamini.model import get_robot_model
from alohamini.protocol import IDLE_LEASE, HostSnapshot, decode_command_context
from alohamini.runtime.handover import measured_hold_targets

logger = logging.getLogger(__name__)


class LiftHeightEntry:
    """Numeric keyboard entry shared by the input listener and control loop."""

    def __init__(self):
        self._lock = threading.Lock()
        self._output_epoch = 0
        self.reset()

    def reset(self):
        with self._lock:
            self._limits = self._text = self._target = None

    @property
    def active(self) -> bool:
        """Whether an interactive height prompt is currently awaiting digits."""
        with self._lock:
            return self._text is not None

    @property
    def output_epoch(self) -> int:
        """Monotonic counter incremented whenever this prompt writes to stdout."""
        with self._lock:
            return self._output_epoch

    def target(self, lower, upper, *, manual):
        with self._lock:
            if self._limits != (lower, upper) or manual:
                self._target = self._text = None
            self._limits = (lower, upper)
            return self._target

    def press(self, name):
        message = None
        end = "\n"
        with self._lock:
            if self._limits is None:
                return
            lower, upper = self._limits
            if name in ("space", " ", "u", "j"):
                if self._target is not None or self._text is not None:
                    message = "Lift height target canceled."
                self._target = self._text = None
            elif name == "h" and self._text is None:
                self._target = None
                self._text = ""
                message = f"Lift height ({lower:g}–{upper:g} mm), then Enter:"
            elif self._text is not None:
                if name == "enter":
                    try:
                        value = float(self._text)
                    except ValueError:
                        value = math.nan
                    if lower <= value <= upper:
                        self._target, self._text = value, None
                        message = f"Lift target: {value:g} mm"
                    else:
                        self._text = ""
                        message = f"Enter a height from {lower:g} to {upper:g} mm:"
                elif name == "backspace":
                    self._text = self._text[:-1]
                elif isinstance(name, str) and len(name) == 1 and name not in "wszxadtghq":
                    self._text += name
                else:
                    return
                if message is None:
                    message = f"Lift height (mm): {self._text}"
                    end = ""
            if message is not None:
                with suspend_for_external_write():
                    print(f"\r\033[K{message}", end=end, flush=True)
                self._output_epoch += 1


class KeyboardInput:
    """Held-key input; terminal key-down bytes cannot substitute for releases."""

    def __init__(self, lift_entry=None):
        self._listener = None
        self._lift_entry = lift_entry
        self._pressed = set()
        self._quit = False
        self._lock = threading.Lock()

    def __enter__(self):
        if sys.platform.startswith("linux") and (
            not os.environ.get("DISPLAY")
            or os.environ.get("WAYLAND_DISPLAY")
            or os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
        ):
            raise RuntimeError(
                "Keyboard teleoperation requires an X11 desktop; "
                "pass --no_keyboard to use leader arms only."
            )
        from pynput import keyboard

        def update(key, pressed):
            name = getattr(key, "char", None) or getattr(key, "name", None)
            self.update(name, pressed)

        self._listener = keyboard.Listener(
            on_press=lambda key: update(key, True), on_release=lambda key: update(key, False)
        )
        self._listener.start()
        if getattr(self._listener, "IS_TRUSTED", True) is False:
            self.close()
            raise RuntimeError("Keyboard listener lacks system input permissions.")
        return self

    def __exit__(self, *_exc):
        self.close()

    def update(self, name, pressed):
        if pressed and self._lift_entry is not None:
            self._lift_entry.press(name)
        with self._lock:
            if name in ("esc", "q") and pressed:
                self._quit = True
                self._pressed.clear()
            elif name == "enter" or (
                isinstance(name, str) and len(name) == 1 and name in "wszxadtguj"
            ):
                if pressed:
                    self._pressed.add(name)
                else:
                    self._pressed.discard(name)

    def read(self) -> set[str] | None:
        with self._lock:
            if self._quit:
                return None
            if self._listener is None or not self._listener.is_alive():
                self._pressed.clear()
                raise RuntimeError("Keyboard listener stopped; exiting teleoperation.")
            return set(self._pressed)

    def close(self):
        if self._listener is not None:
            self._listener.stop()
            self._listener.join(timeout=0.5)
            self._listener = None
        with self._lock:
            self._pressed.clear()


class KeyboardTargets:
    """Original key map, speed levels and feedback-latched absolute lift target."""

    def __init__(self, lift_entry=None):
        self.speed_index = 1
        self.lift_entry = lift_entry
        self.reset()

    def reset(self):
        if self.lift_entry is not None:
            self.lift_entry.reset()
        self.lift_segment_start = None
        self._height = self._last_time = None
        self._direction = 0

    def base_targets(self, keys) -> dict[str, float]:
        if "t" in keys:
            self.speed_index = min(self.speed_index + 1, len(BASE_SPEED_LEVELS) - 1)
        if "g" in keys:
            self.speed_index = max(self.speed_index - 1, 0)
        xy, theta = BASE_SPEED_LEVELS[self.speed_index]
        return {
            "x.vel": (int("w" in keys) - int("s" in keys)) * xy,
            "y.vel": (int("z" in keys) - int("x" in keys)) * xy,
            "theta.vel": (int("a" in keys) - int("d" in keys)) * theta,
        }

    def targets(self, keys, payload, *, now: float) -> dict[str, float]:
        finite_number(now, "keyboard time")
        h_now = payload["lift_axis.height_mm"]
        lift = payload["_robot_metadata"]["lift_axis"]
        lower, upper = lift["soft_min_mm"], lift["soft_max_mm"]
        for value in (h_now, lower, upper):
            finite_number(value, "lift height/limit")
        if lower >= upper:
            raise ValueError("Invalid Host lift limits")
        direction = int("u" in keys) - int("j" in keys)
        absolute = (
            self.lift_entry.target(lower, upper, manual="u" in keys or "j" in keys)
            if self.lift_entry is not None
            else None
        )
        if absolute is not None:
            self.lift_segment_start = None
            self._height = absolute
        elif direction == 0:
            self._height = h_now
        else:
            relatch = self._height is None or direction != self._direction
            if relatch:
                self.lift_segment_start = now
                self._height = h_now
            dt = (
                1 / 50
                if self._last_time is None or relatch
                else min(max(now - self._last_time, 0), 0.1)
            )
            self._height += direction * 150.0 * dt
            self._height = min(max(self._height, h_now - 50.0), h_now + 50.0)
        self._height = min(max(self._height, lower), upper)
        self._last_time, self._direction = now, direction
        return {
            **self.base_targets(keys),
            "lift_axis.height_mm": self._height,
        }


def ready_units(snapshot: HostSnapshot, robot_model: str, client_id: str) -> dict[str, str] | None:
    """Require valid full-robot state without gating commands on contact telemetry."""
    payload = snapshot.payload
    if snapshot.robot_model != robot_model:
        raise ValueError("Host robot_model does not match teleoperation")
    safety = payload["_safety"]
    if safety.get("fault") or safety.get("phase") in ("fault", "closed"):
        raise RuntimeError(f"Host unavailable: {safety.get('fault') or safety.get('phase')}")
    if (
        decode_command_context(payload, client_id=client_id) is None
        or safety.get("feedback_valid") is not True
        or safety.get("lift_reference_valid") is not True
        or safety.get("phase") not in ("ready", "active")
    ):
        return None
    motors = payload["_robot_metadata"]["motors"]
    units = {}
    for motor in get_robot_model(robot_model).actuators:
        if motor.name.startswith("arm_"):
            key = f"{motor.name}.pos"
            finite_number(payload[key], key)
            unit = motors[motor.name]["normalization"]
            allowed = (
                ("range_0_100",)
                if motor.name.endswith("gripper")
                else ("range_m100_100", "degrees")
            )
            if unit not in allowed:
                raise ValueError(f"Incompatible Host position units: {key}")
            units[key] = unit
    for key in ("x.vel", "y.vel", "theta.vel", "lift_axis.height_mm"):
        finite_number(payload[key], key)
    return units


def _send_and_confirm_idle(client, identity, snapshot, *, after_stop: bool) -> None:
    """Send IDLE_LEASE and wait briefly for Host to enter supervised READY."""
    verb = "Idle handoff" if after_stop else "Idle stop"
    suffix = " after stop" if after_stop else ""
    fallback_effect = "release control" if after_stop else "stop motion"
    try:
        idle = client.send_command({IDLE_LEASE: 1}, based_on=snapshot)
        if idle is None:
            logger.warning(
                "%s was not sent%s; Host watchdog will %s after command timeout.",
                verb,
                suffix,
                fallback_effect,
            )
            return
        deadline = time.monotonic() + 0.3
        while time.monotonic() < deadline:
            reply = client.read().payload["_safety"]
            if (
                reply.get("host_session_id") != identity.host_session_id
                or reply.get("control_epoch") != identity.control_epoch
                or reply.get("control_owner") not in (None, client.client_id)
            ):
                return
            command = reply.get("command", {})
            if (
                command.get("client_id") == client.client_id
                and command.get("sequence") == idle.sequence
                and reply.get("phase") == "ready"
                and reply.get("target_source") == "idle"
            ):
                return
        logger.warning(
            "%s was not confirmed%s; Host watchdog will %s after command timeout.",
            verb,
            suffix,
            fallback_effect,
        )
    except Exception as exc:
        logger.warning(
            "%s%s did not complete: %s; Host watchdog will %s on disconnect.",
            verb,
            suffix,
            exc,
            fallback_effect,
        )


def stop_owned_robot(client, robot_model, identity):
    """Best-effort measured hold/zero and idle handoff for this unchanged control lease."""
    if identity is None or identity.client_id != client.client_id:
        return
    try:
        snapshot = client.read()
        safety = snapshot.payload["_safety"]
        if (
            safety.get("control_owner") not in (None, client.client_id)
            or safety.get("host_session_id") != identity.host_session_id
            or safety.get("control_epoch") != identity.control_epoch
        ):
            return
        # On supporting Hosts where this client already holds the lease, a single
        # IDLE_LEASE atomically stops motion (measured arm hold + zero base/lift
        # velocity) and transitions to supervised READY without watchdog expiry.
        if (
            snapshot.robot_model == robot_model
            and not safety.get("fault")
            and safety.get("supports_idle_lease") is True
            and safety.get("control_owner") == client.client_id
            and safety.get("phase") in ("ready", "active")
            and decode_command_context(snapshot.payload, client_id=client.client_id) is not None
        ):
            if (
                safety.get("phase") == "ready"
                and safety.get("target_source") == "idle"
                and safety.get("command", {}).get("sequence") == identity.sequence
            ):
                return
            _send_and_confirm_idle(client, identity, snapshot, after_stop=False)
            return
        # A prefetched reply can precede our first command's ownership claim, or
        # the Host may predate IDLE_LEASE. Send explicit measured hold targets
        # first to supersede any in-flight command, then hand off to idle if supported.
        units = ready_units(snapshot, robot_model, client.client_id)
        if units is None:
            return
        try:
            targets = measured_hold_targets(snapshot, [*units, "lift_axis.height_mm"])
        except ValueError:
            # If the lift overran past feedback tolerance, stop it explicitly
            # without driving it back while still holding the arms and base.
            targets = measured_hold_targets(snapshot, units)
            targets["lift_axis.stop"] = 1.0
        stopped = client.send_command(targets, based_on=snapshot)
        if stopped is None:
            logger.warning(
                "Stop target was not sent; Host watchdog will stop motion after command timeout."
            )
            return
        deadline = time.monotonic() + 0.3
        confirmed_snapshot = None
        while time.monotonic() < deadline:
            reply_snapshot = client.read()
            reply = reply_snapshot.payload["_safety"]
            command = reply.get("command", {})
            if (
                command.get("client_id") == client.client_id
                and command.get("sequence") == stopped.sequence
            ):
                confirmed_snapshot = reply_snapshot
                break
        if confirmed_snapshot is None:
            logger.warning(
                "Stop target was not confirmed; "
                "Host watchdog will stop motion after command timeout."
            )
            return
        confirmed_safety = confirmed_snapshot.payload["_safety"]
        if (
            confirmed_safety.get("supports_idle_lease") is True
            and confirmed_safety.get("control_owner") == client.client_id
            and confirmed_safety.get("host_session_id") == identity.host_session_id
            and confirmed_safety.get("control_epoch") == identity.control_epoch
            and confirmed_safety.get("phase") == "active"
        ):
            _send_and_confirm_idle(client, identity, confirmed_snapshot, after_stop=True)
    except Exception as exc:
        logger.warning(
            "Stop request did not complete: %s; Host watchdog will stop motion on disconnect.", exc
        )


def run_loop(
    client,
    robot_model,
    leader,
    keyboard,
    *,
    fps=50,
    camera_fps=30,
    on_frame=None,
    stop_event=None,
    tracking=None,
    lift_entry=None,
):
    """Observe -> input -> send -> monitor -> submit the latest preview state.

    A missing client is explicit no_robot mode, never a connection-error fallback.
    Host lease/feedback checks and measured-stop cleanup remain authoritative.
    """
    finite_number(fps, "teleoperation fps")
    if not 0 < fps <= 50:
        raise ValueError("Teleoperation fps must be in (0, 50]")
    finite_number(camera_fps, "camera fps")
    if not 0 < camera_fps <= fps:
        raise ValueError("--camera-fps must be positive and must not exceed --fps")
    if leader is None and keyboard is None:
        raise ValueError("Teleoperation needs a leader or keyboard")
    stop = stop_event if stop_event is not None else threading.Event()
    mapper = KeyboardTargets(lift_entry)
    monitor = TeleopMonitor(target_hz=fps)
    last_entry_epoch = lift_entry.output_epoch if lift_entry is not None else 0
    identity = context = previous = None
    debug_report_t = -math.inf
    timeout_report_t = -math.inf
    waiting_since = None
    timeout_warned = False
    default_units = {
        f"{m.name}.pos": "range_0_100" if m.name.endswith("gripper") else "range_m100_100"
        for m in get_robot_model(robot_model).actuators
        if m.name.startswith("arm_")
    }
    echo_stack = ExitStack()
    try:
        if keyboard is not None and monitor.is_interactive():
            echo_stack.enter_context(suppress_terminal_echo())
        while not stop.is_set():
            t0 = time.perf_counter()
            if client is None:
                keys = set() if keyboard is None else keyboard.read()
                if keys is None:
                    break
                action = {} if leader is None else leader.read(default_units)
                action.update(mapper.base_targets(keys))
                if t0 - debug_report_t >= 1.0:
                    print(f"[TELEOP ACTION] {action} keys={','.join(sorted(keys))}", flush=True)
                    debug_report_t = t0
                if on_frame is not None:
                    on_frame(None, action)
                # There is no physical height in no_robot mode: do not invent one.
                stop.wait(max(1.0 / fps - (time.perf_counter() - t0), 0.0))
                continue
            new_response = True
            try:
                snapshot = client.read()
            except ResponseTimeoutError as exc:
                new_response = False
                now = time.perf_counter()
                if waiting_since is None:
                    waiting_since = now
                cached_valid = control_feedback_valid(previous)
                if not cached_valid:
                    mapper.reset()
                if (
                    not cached_valid
                    and now - waiting_since >= 0.5
                    and now - timeout_report_t >= 1.0
                ):
                    monitor.suspend()
                    logger.warning("Waiting for fresh Host feedback; pausing action sends: %s", exc)
                    timeout_report_t = now
                    timeout_warned = True
                if not cached_valid:
                    if keyboard is not None and keyboard.read() is None:
                        break
                    stop.wait(max(1.0 / fps - (now - t0), 0.0))
                    continue
                snapshot = previous
            if new_response and timeout_warned:
                monitor.suspend()
                logger.info("Host feedback recovered; resuming teleoperation.")
            if new_response:
                waiting_since = None
                timeout_warned = False
            if tracking is not None and new_response:
                tracking.submit(snapshot.payload)
            units = ready_units(snapshot, robot_model, client.client_id)
            keys = set() if keyboard is None else keyboard.read()
            if keys is None:
                break
            safety = snapshot.payload["_safety"]
            current_context = (safety.get("host_session_id"), safety.get("control_epoch"))
            if context is not None and current_context != context:
                # The old lease is no longer ours: cleanup must not claim a new one.
                identity = None
                if safety.get("host_session_id") != context[0]:
                    raise RuntimeError("Host restarted or session changed; restart teleoperation.")
                if units is None or not _same_control_session(previous, snapshot, client.client_id):
                    raise RuntimeError(
                        f"Host control state changed: {context} -> {current_context}; "
                        f"owner={safety.get('control_owner')}. Check Host logs."
                    )
                mapper.reset()
                # Source teleoperation resumes on valid feedback. Sample the
                # current leader/keys below, never replay the pre-timeout action.
                monitor.suspend()
                logger.info(
                    "Host response recovered; resampling leader arms and keys to resume "
                    "teleoperation."
                )
                context = current_context
            previous = snapshot
            # Refill the bounded request window before local input processing if
            # transport backpressure delayed a send (HostClient also prefetches
            # before decoding replies).
            client.prefetch()
            sent = False
            if units is None:
                mapper.reset()
            else:
                action = {} if leader is None else leader.read(units)
                keys = set() if keyboard is None else keyboard.read()
                if keys is None:
                    break
                if not control_feedback_valid(snapshot):
                    mapper.reset()
                    if lift_entry is not None and lift_entry.output_epoch != last_entry_epoch:
                        monitor.suspend()
                        last_entry_epoch = lift_entry.output_epoch
                    monitor.update(
                        snapshot.payload,
                        sent=False,
                        fresh=False,
                        permitted=False,
                        suppress_output=bool(lift_entry is not None and lift_entry.active),
                    )
                    stop.wait(max(1.0 / fps - (time.perf_counter() - t0), 0.0))
                    continue
                action.update(mapper.targets(keys, snapshot.payload, now=time.monotonic()))
                if stop.is_set():
                    break
                submitted = client.send_command(action, based_on=snapshot)
                if submitted is not None:
                    identity = submitted
                    context = current_context
                    sent = True
            if lift_entry is not None and lift_entry.output_epoch != last_entry_epoch:
                monitor.suspend()
                last_entry_epoch = lift_entry.output_epoch
            monitor.update(
                snapshot.payload,
                sent=sent,
                fresh=(
                    new_response
                    and safety.get("feedback_valid") is True
                    and safety.get("lift_reference_valid") is True
                ),
                permitted=units is not None,
                suppress_output=bool(lift_entry is not None and lift_entry.active),
                currents_fresh=(new_response and safety.get("feedback_valid") is True),
            )
            if sent and on_frame is not None:
                on_frame(snapshot, action)
            # Same per-cycle sleep as source precise_sleep on Linux, cancellable.
            stop.wait(max(1.0 / fps - (time.perf_counter() - t0), 0.0))
    finally:
        echo_stack.close()
        monitor.finish()
        mapper.reset()
        if client is not None:
            stop_owned_robot(client, robot_model, identity)


def teleoperate(
    host,
    robot_model,
    *,
    leader_id=None,
    calibration_dir=None,
    left_port="/dev/am_arm_leader_left",
    right_port="/dev/am_arm_leader_right",
    no_leader=False,
    no_keyboard=False,
    no_robot=False,
    no_preview=False,
    fps=50,
    camera_fps=30,
    arm_profile=None,
    tracking=False,
):
    if no_leader and no_keyboard:
        raise ValueError("Cannot disable both leader arms and keyboard.")
    if tracking and no_robot:
        raise ValueError(
            "--tracking requires live Host feedback and cannot be used with --no_robot."
        )
    finite_number(fps, "teleoperation fps")
    if not 0 < fps <= 50:
        raise ValueError("Teleoperation fps must be in (0, 50]")
    finite_number(camera_fps, "camera fps")
    if not 0 < camera_fps <= fps:
        raise ValueError("--camera-fps must be positive and must not exceed --fps")
    get_robot_model(robot_model)
    expected_profile = "so-arm-5dof" if robot_model == "alohamini1" else "am-leader-6dof"
    if arm_profile is not None and arm_profile != expected_profile:
        raise ValueError(f"{robot_model} requires leader profile {expected_profile}")
    with ExitStack() as cleanup:
        # Validate both calibration files and keyboard availability before serial I/O.
        leader = (
            None
            if no_leader
            else BimanualLeader(
                robot_model,
                leader_id=leader_id,
                calibration_dir=calibration_dir,
                left_port=left_port,
                right_port=right_port,
            )
        )
        lift_entry = None if no_keyboard or no_robot else LiftHeightEntry()
        keyboard = None if no_keyboard else cleanup.enter_context(KeyboardInput(lift_entry))
        client = None
        if no_robot:
            print("🧪 NO_ROBOT mode enabled: robot will not connect, only print actions.")
            print("No lift height feedback: u/j keys are shown without generating a height target.")
        else:
            client = cleanup.enter_context(
                HostClient(
                    host,
                    expected_model=robot_model,
                    timeout_s=0.2,
                    request_window=3,
                    prefetch_before_decode=True,
                )
            )
            client.connect_control()  # Verify both channels before touching leaders or preview.
        on_frame = None
        if leader is not None:
            cleanup.enter_context(leader)
        if not no_preview:
            from alohamini.apps.visualization import TeleopPreview, init_rerun, shutdown_rerun

            cleanup.push(shutdown_rerun)
            init_rerun(session_name="alohamini_teleop")
            preview = cleanup.enter_context(
                TeleopPreview(None if no_robot else host, robot_model, fps=camera_fps)
            )
            on_frame = preview.submit
        if no_leader:
            print(
                "🧪 NO_LEADER mode enabled: leader arms will not connect; "
                "keyboard controls base and lift."
            )
        tracking_log = None
        if tracking:
            from alohamini.apps.tracking import TrackingLog

            tracking_log = TrackingLog()
            cleanup.callback(tracking_log.close)
        run_loop(
            client,
            robot_model,
            leader,
            keyboard,
            fps=fps,
            camera_fps=camera_fps,
            on_frame=on_frame,
            tracking=tracking_log,
            lift_entry=lift_entry,
        )

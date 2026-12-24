"""Native Host control loop. Only this thread reads feedback and submits commands.

Coordinate frames and safety gating:
- Wheel feedback and chassis commands use ``base_link`` body velocity
  (``x_m_s`` forward, ``y_m_s`` left, ``yaw_rad_s`` CCW), bounded by
  ``config["limits"]`` and validated against the model's low-speed profile
  (``actuator_enabled`` + ``BaseOutput`` output interlock).
- Odometry and metric obstacle grids live in ``odom``; ``base_link`` reference
  waypoints are anchored to ``odom`` at capture time inside ``Controller``.
- Host lift height (``lift_axis.height_mm``) maps to URDF ``vertical_move`` (m)
  via ``lift_conversion`` so RGB/depth extrinsics track vertical mast motion.
- Motion requires preflight readiness (fresh wheels, cameras, map, reference),
  measured standstill, and explicit approval before arming ``RobotCommands``;
  exiting while armed always runs ``confirm_stop``.
"""

import math
import select
import sys
import time
from dataclasses import asdict

from alohamini.calibration.lift import LiftCalibration
from alohamini.client import HostClient
from alohamini.datasets.experience.storage import atomic_json
from alohamini.jsonl import BoundedJsonlWriter
from alohamini.model.joint_spec import ModelJointSpecification
from alohamini.runtime.host_commands import RobotCommands

from .configuration import check_host
from .controller import Controller
from .output import BaseOutput, actuator_enabled
from .perception import Perception
from .rgb_navigation import LiftHistory
from .scheduler import Periodic
from .state import ZERO, load_config
from .timing import HostTimeline


def lift_conversion(snapshot):
    """Build the Host mm -> URDF ``vertical_move`` (m) mapping from Host soft limits."""
    joint = ModelJointSpecification.from_model(snapshot.robot_model).joints["vertical_move"]
    limits = snapshot.payload["_robot_metadata"]["lift_axis"]
    return LiftCalibration.from_joint(
        joint, limits["soft_min_mm"] / 1000, limits["soft_max_mm"] / 1000
    )


def wheels_still(velocity, control):
    """Return True when measured ``base_link`` planar and yaw speeds are below stop thresholds."""
    return (
        math.hypot(velocity.x_m_s, velocity.y_m_s) <= control["still_linear_m_s"]
        and abs(velocity.yaw_rad_s) <= control["still_angular_rad_s"]
    )


def confirm_stop(client, gate, timeline, control, log, *, wait_for_release=False):
    """Verify zero-command acceptance, sustained wheel standstill, and optional lease release.

    Drains ``RobotCommands.finish()``, requires fresh wheel feedback within
    standstill thresholds for ``stop_confirm_s``, and if ``wait_for_release``
    is set waits for the Host watchdog to drop ``control_owner`` while faulting
    immediately on any wheel motion.
    """
    gate.finish(client, timeout=1.0)
    diag = gate.diagnostics()
    if diag["stop_pending"] or diag["command_fault"]:
        raise RuntimeError("Host stop unconfirmed; inspect Host watchdog and measured wheels")
    deadline = time.monotonic() + 1.0
    still_since = None
    awaiting_release = False
    stop_ack = None
    while time.monotonic() < deadline:
        snapshot = client.read()
        feedback = timeline.feedback(snapshot, time.monotonic())
        status = snapshot.payload["_safety"]
        if (
            status["feedback_valid"] is not True
            or status["fault"]
            or status["control_owner"] not in (None, client.client_id)
        ):
            break
        if feedback is None:
            continue
        if wheels_still(feedback.velocity, control):
            if still_since is None:
                still_since = feedback.stamp
            if feedback.stamp - still_since >= control["stop_confirm_s"]:
                if not awaiting_release:
                    stop_ack = status["command"]
                if wait_for_release and status["control_owner"] is not None:
                    if not awaiting_release:
                        timeout = status["command_watchdog_timeout_s"]
                        if not math.isfinite(timeout) or timeout <= 0:
                            raise ValueError("Invalid Host command watchdog timeout")
                        deadline = time.monotonic() + timeout + control["feedback_age_s"]
                        awaiting_release = True
                    continue
                log.write(
                    {
                        "event": "shutdown",
                        "stamp": feedback.stamp,
                        "wheel": asdict(feedback.velocity),
                        "host_ack": stop_ack,
                        "control_released": status["control_owner"] is None,
                        "standstill": True,
                    }
                )
                return
        elif awaiting_release:
            raise RuntimeError("Wheels moved while waiting for Host control release")
        else:
            still_since = None
    if awaiting_release:
        raise RuntimeError("Host control release unconfirmed after standstill")
    raise RuntimeError("Standstill unconfirmed from fresh wheel feedback")


def terminal_approval():
    """Nonblocking stdin gate requiring ``GO`` to arm chassis actuation; other input aborts."""
    if not select.select([sys.stdin], [], [], 0)[0]:
        return False
    if sys.stdin.readline().strip() != "GO":
        raise ValueError("Enable cancelled")
    return True


def run(
    args,
    directory,
    stopping,
    state,
    *,
    check_only=False,
    approval=terminal_approval,
    wait_for_release=False,
):
    """Execute the preflight -> approval/arm -> gated control -> confirmed-stop loop.

    Enforces immutable Host session/epoch/calibration/lift-reference context,
    camera/map/reference TTL deadlines, and a 0.105 m protective clearance
    abort while armed. Never sends motion in ``dry_run`` or ``check_only`` mode.
    """
    observe_only = args.dry_run or check_only
    config = getattr(args, "resolved_config", None)
    if config is None:
        config = load_config(args.config)
    if config["control"]["continuous_follow"] != (args.action == "follow"):
        raise ValueError("Navigation profile does not match the requested mode")
    model = config.setdefault("robot_model", "alohamini2pro")
    actuator_enabled(
        args.dry_run, not args.dry_run, "measured_metric", args.config, config, model
    )
    atomic_json(directory / "config.json", config)
    core = Controller(config, model)
    timeline = HostTimeline(core.c["feedback_age_s"])
    lift = LiftHistory()
    scheduler = Periodic(core.c["frequency_hz"])
    gate = RobotCommands(core.c["feedback_age_s"], core.c["command_ttl_s"])
    perception = Perception(
        config,
        args.calibration,
        args.color,
        args.instruction,
        args.lightnav_url,
        args.depth_url,
        directory,
    )
    output = BaseOutput(
        lambda v: gate.accept(v, gate.input_epoch), core.limits, clock=time.monotonic
    )
    armed = prompted = False
    initial = conversion = previous_reason = None
    started = time.monotonic()
    result = "stopped"
    try:
        with (
            BoundedJsonlWriter(directory / "events.jsonl") as log,
            HostClient(
                args.host, expected_model=model, request_window=1, timeout_s=0.12
            ) as client,
        ):
            try:
                if not observe_only:
                    client.connect_control()
                while not stopping():
                    snapshot = client.read(include_images=True)
                    now = time.monotonic()
                    status = snapshot.payload["_safety"]
                    context = (
                        status["host_session_id"],
                        status["control_epoch"],
                        status["watchdog_events"],
                        snapshot.payload.get("lift_axis.reference_sequence"),
                        snapshot.payload["_robot_metadata"],
                    )
                    if initial is None:
                        check_host(snapshot, config)
                        initial, conversion = context, lift_conversion(snapshot)
                    if (
                        context != initial
                        or status["phase"] not in ("ready", "active")
                        or status["feedback_valid"] is not True
                        or status["lift_reference_valid"] is not True
                        or status["fault"]
                        or status["joint_holds"]
                        or status["control_owner"] not in (None, client.client_id)
                    ):
                        raise ValueError(
                            "Host ownership, protection, calibration or feedback changed"
                        )
                    feedback = timeline.feedback(snapshot, now)
                    if feedback is None:
                        if now - started > args.startup_timeout and not prompted and not armed:
                            raise ValueError("No advancing Host feedback")
                        continue
                    if (
                        core.odom.history
                        and feedback.stamp - core.odom.history[-1][0].stamp
                        > core.c["max_wheel_gap_s"]
                    ):
                        raise ValueError("Wheel feedback gap; restart navigation")
                    core.feedback(feedback)
                    if core.odom.fault:
                        raise ValueError(core.odom.fault)
                    q = conversion.height_to_position(
                        snapshot.payload["lift_axis.height_mm"] / 1000
                    )
                    lift.push(feedback.stamp, q)
                    perception.update(snapshot, timeline, lift, core, now, log)
                    tick = scheduler.poll(time.monotonic())
                    if tick is None:
                        time.sleep(min(0.005, scheduler.period))
                        continue
                    decision = core.tick(tick)
                    v = feedback.velocity
                    still = wheels_still(v, core.c)
                    camera_deadline = (
                        min(
                            perception.accepted.get(cam, -math.inf)
                            for cam in config["cameras"]["obstacle_grid"]
                        )
                        + core.c["map_ttl_s"]
                    )
                    waypoint = config["cameras"]["waypoint"]
                    camera_deadline = min(
                        camera_deadline, perception.last.get(waypoint, -math.inf) + 0.45
                    )
                    cameras_ready = tick.now < camera_deadline
                    ready = (
                        lift.baseline is not None
                        and cameras_ready
                        and core.reference is not None
                        and 0 <= tick.now - core.reference.capture < core.c["reference_ttl_s"]
                    )
                    if armed and (
                        core.arrival
                        and core.valid_arrival(tick.now, measured_only=True)
                        and core.arrival.distance_m < 0.105
                    ):
                        raise ValueError("Target inside protective clearance")
                    if not armed:
                        gate.step(client, snapshot)
                        if ready and still and not prompted:
                            if check_only:
                                return "preflight_passed"
                            state("observing" if args.dry_run else "awaiting_GO")
                            prompted = True
                            if not args.dry_run and approval is terminal_approval:
                                print("Preflight passed. Type GO to enable the base.", flush=True)
                        if not prompted and now - started > args.startup_timeout:
                            raise RuntimeError(
                                "Preflight timed out waiting for wheels, cameras, map and reference"
                            )
                        if prompted and not observe_only and approval():
                            if stopping() or not ready or not still:
                                raise ValueError("Enable cancelled or preflight expired")
                            ok, reason = gate.enable()
                            if not ok:
                                raise ValueError(reason)
                            armed = True
                            state("enabled")
                            continue
                    if stopping():
                        break
                    actual = ZERO
                    if armed:
                        submit_at = time.monotonic()
                        if submit_at >= camera_deadline:
                            raise ValueError("Navigation camera or measured map expired")
                        decision = output.apply(core, decision, submit_at)
                        gate.step(client, snapshot)
                        if not gate.status()[0]:
                            raise RuntimeError(gate.status()[2])
                        actual = decision.command
                    log.write(
                        {
                            "event": "control",
                            "stamp": tick.now,
                            "feedback_stamp": feedback.stamp,
                            "host_sample_ns": feedback.source_stamp_ns,
                            "host_session": timeline.session,
                            "clock_anchor_uncertainty_s": timeline.uncertainty,
                            "wheel": asdict(v),
                            "pose": asdict(core.odom.history[-1][1]),
                            "lift": q,
                            "state": decision.state,
                            "reason": decision.reason,
                            "planned": asdict(decision.command),
                            "requested": asdict(actual),
                            "command_count": gate.diagnostics()["command_count"],
                            "host_ack": status.get("command"),
                            "armed": armed,
                        }
                    )
                    if decision.reason != previous_reason:
                        print(f"{decision.state}: {decision.reason}", flush=True)
                        previous_reason = decision.reason
                    if (
                        (armed or (args.dry_run and prompted))
                        and still
                        and (
                            decision.state == "ARRIVED"
                            or (
                                args.action != "follow"
                                and core.stop_source == "model_stop"
                                and decision.state == "REOBSERVE"
                                and decision.reason == "arrival_evidence_missing_or_invalid"
                            )
                        )
                    ):
                        result = "metric_arrival" if decision.state == "ARRIVED" else "model_stop"
                        break
            finally:
                if armed:
                    confirm_stop(
                        client, gate, timeline, core.c, log, wait_for_release=wait_for_release
                    )
    finally:
        perception.close()
    return result

"""Velocity limits, STOP debounce and command deadlines for navigation outputs."""

from dataclasses import replace
import math
import time

from alohamini.model import get_robot_model

from .obstacles import contains_footprint
from .state import ZERO, load_config


class StopDebounce:
    def __init__(self, count):
        if type(count) is not int or count < 1:
            raise ValueError("stop_confirm_count must be a positive integer")
        self.threshold = count
        self.pending = 0

    def observe(self, stop):
        self.pending = min(self.threshold, self.pending + 1) if stop else 0
        return self.pending == self.threshold


def validate_publish_deadline(controller, decision, now):
    if decision.command != ZERO and (
        not math.isfinite(decision.valid_until) or now >= decision.valid_until
    ):
        controller.previous = ZERO
        controller.selected = None
        return replace(
            decision,
            state="SAFETY_HOLD",
            reason="expired_during_control_tick",
            valid_until=now,
            command=ZERO,
            selected=None,
        )
    return decision


PROFILES = {
    "alohamini2pro-rgb-navigation-v1": "rgb-navigation",
    "alohamini2pro-rgb-follow-v1": "rgb-follow",
}


def actuator_enabled(dry_run, enable_actuators, grid_source, config_path, config, model):
    if dry_run is True and enable_actuators is False:
        return False
    if dry_run is not False or enable_actuators is not True:
        raise ValueError("actuator output requires both explicit unlocks")
    profile = config.get("actuation_profile")
    if (
        grid_source != "measured_metric"
        or model != "alohamini2pro"
        or not config_path
        or profile not in PROFILES
    ):
        raise ValueError("expected measured_metric and explicit AlohaMini2 Pro low-speed profile")
    if bool(config["control"].get("continuous_follow")) != (
        profile == "alohamini2pro-rgb-follow-v1"
    ):
        raise ValueError("actuation profile does not match continuous_follow")
    baseline = load_config(
        get_robot_model(model).asset_path(f"config/navigation/{PROFILES[profile]}.json")
    )
    if not contains_footprint(config["footprint_m"], baseline["footprint_m"]):
        raise ValueError("Actuation requires at least the model base footprint")
    if config["planner"]["margin_m"] < baseline["planner"]["margin_m"]:
        raise ValueError("Actuation clearance is below the model profile")
    control = config["control"]
    for key in (
        "feedback_age_s",
        "command_ttl_s",
        "map_ttl_s",
        "reference_ttl_s",
        "max_wheel_gap_s",
        "still_linear_m_s",
        "still_angular_rad_s",
    ):
        if control[key] > baseline["control"][key]:
            raise ValueError(f"Unsafe actuation parameter: {key}")
    if control["stop_confirm_s"] < baseline["control"]["stop_confirm_s"]:
        raise ValueError("Standstill confirmation is shorter than the model profile")
    for key, cap in baseline["limits"].items():
        if not 0 < config["limits"][key] <= cap:
            raise ValueError(f"unsafe low-speed limit for {profile}: {key}")
    return True


class BaseOutput:
    """Single executor owns the latch, the deadline check and the volatile Twist writer."""

    def __init__(self, send, limits, encode=lambda velocity: velocity, clock=time.perf_counter):
        self.send = send
        self.encode = encode
        self.clock = clock
        self.limits = limits
        self.estopped = False

    def estop(self, active):
        if active:
            self.estopped = True
            if self.send:
                self.send(self.encode(ZERO))

    def apply(self, controller, decision, now):
        decision = validate_publish_deadline(controller, decision, now)
        if self.estopped:
            decision = replace(
                decision,
                state="SAFETY_HOLD",
                reason="estop_latched",
                command=ZERO,
                selected=None,
                valid_until=now,
            )
        if self.send:
            v = decision.command
            lim = self.limits
            tol = 1e-9  # Ignore numerical round-off at a planned velocity limit.
            if v != ZERO and (
                decision.state not in {"TRACKING", "BRAKING"}
                or not -lim["reverse_m_s"] - tol <= v.x_m_s <= lim["forward_m_s"] + tol
                or abs(v.y_m_s) > lim["lateral_m_s"] + tol
                or math.hypot(v.x_m_s, v.y_m_s) > lim["linear_m_s"] + tol
                or abs(v.yaw_rad_s) > lim["yaw_rad_s"] + tol
            ):
                decision = replace(
                    decision,
                    state="SAFETY_HOLD",
                    reason="output_interlock",
                    command=ZERO,
                    selected=None,
                    valid_until=now,
                )
            # Recheck immediately at the writer, after building the ROS message.
            message = self.encode(decision.command)
            decision = validate_publish_deadline(controller, decision, self.clock())
            self.send(message if decision.command != ZERO else self.encode(ZERO))
        if decision.command == ZERO and (self.estopped or decision.reason == "output_interlock"):
            controller.previous = ZERO
            controller.selected = None
        return decision

    def close(self):
        if self.send:
            self.estopped = True
            for i in range(3):
                self.send(self.encode(ZERO))
                if i < 2:
                    time.sleep(0.025)

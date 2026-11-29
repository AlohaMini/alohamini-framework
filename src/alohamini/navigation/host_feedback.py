"""Align measurements within one Host session and bound their age at reception."""

import math

from alohamini._validation import finite_float
from alohamini.calibration.lift import LiftCalibration
from alohamini.model.joint_spec import ModelJointSpecification
from alohamini.schema import BodyVelocity

from .state import Feedback


class HostTimeline:
    def __init__(self, max_age):
        self.max_age = max_age
        self.offset = None
        self.session = None
        self.previous = None

    def feedback(self, snapshot, now):
        data = snapshot.payload
        timing, status = data["_host_timing"], data["_safety"]
        session = status["host_session_id"]
        if not session or timing["clock_id"] != session or self.session not in (None, session):
            raise ValueError("Host measurement clock changed")
        start, end = (
            finite_float(timing[k], k)
            for k in ("state_sample_started_monotonic_s", "state_sample_finished_monotonic_s")
        )
        status_at = finite_float(status["sampled_at_monotonic_s"], "Host status time")
        request, receipt = snapshot.request_started_s, snapshot.received_s
        if not (
            0 <= start <= end <= status_at
            and request <= receipt <= now
            and now - request + status_at - start <= self.max_age
        ):
            raise ValueError("Host feedback exceeded its age bound")
        # Anchor once. Network jitter changes the age bound, never the sampling interval.
        lo, hi = request - status_at, receipt - status_at
        if self.offset is None:
            self.offset = lo
            self.uncertainty = hi - lo
            self.session = session
        elif hi < self.offset - 0.002 or lo > self.offset + self.uncertainty + 0.002:
            raise ValueError("Host clock drift exceeds the session anchor")
        midpoint = (start + end) / 2
        if self.previous is not None and midpoint < self.previous:
            raise ValueError("Host sampling clock ran backwards")
        if self.previous == midpoint:
            return None
        self.previous = midpoint
        return Feedback(
            midpoint + self.offset,
            receipt,
            BodyVelocity(data["x.vel"], data["y.vel"], math.radians(data["theta.vel"])),
            source_stamp_ns=round(midpoint * 1e9),
        )

    def camera_stamp(self, snapshot, name):
        capture = finite_float(
            snapshot.payload["_host_timing"]["camera_capture_monotonic_s"][name],
            "camera capture time",
        )
        if capture <= 0 or capture > snapshot.payload["_safety"]["sampled_at_monotonic_s"] + 0.02:
            raise ValueError("invalid Host camera clock")
        return self.offset + capture


def lift_conversion(snapshot):
    joint = ModelJointSpecification.from_model(snapshot.robot_model).joints["vertical_move"]
    limits = snapshot.payload["_robot_metadata"]["lift_axis"]
    return LiftCalibration(
        limits["soft_min_mm"] / 1000, limits["soft_max_mm"] / 1000, joint.lower, joint.upper
    )

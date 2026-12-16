"""Derive keyboard lift training targets from each press and its release feedback."""

import json
from collections import deque
from itertools import groupby
from statistics import median

RELEASE_ENDPOINT = "release_endpoint_v2"


def keyboard_lift_sample(record):
    event = record.get("event") or {}
    if event.get("type") == "keyboard_lift_endpoint":
        height = event["height_mm"]
        return event["start"], 0, None, record["client_monotonic_s"], height, height
    key = record.get("keyboard_lift")
    if key is None or record["frame_index"] is None:
        return None
    return (
        key["start"],
        key["direction"],
        record["frame_index"],
        record["client_timing"]["action_sample_finished_monotonic_s"],
        record["requested_action"]["lift_axis.height_mm"],
        key["measured_mm"],
    )


def read_keyboard_lift_samples(path):
    with path.open() as stream:
        for line in stream:
            if '"keyboard_lift"' not in line and '"keyboard_lift_endpoint"' not in line:
                continue
            sample = keyboard_lift_sample(json.loads(line))
            if sample is not None:
                yield sample


def keyboard_lift_labels(samples):
    """Bound held requests by the last neutral height observed for the same press."""
    labels = {}
    for _, segment in groupby(samples, key=lambda sample: sample[0]):
        held = []
        endpoint = None
        for _, direction, index, _, target, _ in segment:
            if direction:
                held.append((index, direction, target))
            else:
                # At release the keyboard holds measured height within the Host soft limits.
                endpoint = target
        if endpoint is not None:
            for frame, sign, requested in held:
                labels[frame] = min(requested, endpoint) if sign > 0 else max(requested, endpoint)
    return labels


def settled_keyboard_lift_labels(samples, fps):
    """Clip each uninterrupted key press at the first confirmed plateau after release."""
    labels = {}
    max_gap = max(0.1, 2 / fps)
    for _, segment in groupby(samples, key=lambda sample: sample[0]):
        held = []
        window = deque()
        previous = None
        for _, direction, index, stamp, target, measured in segment:
            if previous is not None and not 0 < stamp - previous <= max_gap:
                held.clear()
                window.clear()
            previous = stamp
            if direction:
                held.append((index, direction, target))
            elif abs(target - measured) > 0.0001:
                # Outside a soft limit the neutral request is clipped; it cannot confirm rest.
                window.clear()
                held.clear()
            elif held:
                window.append((stamp, measured))
                while len(window) > 2 and stamp - window[1][0] >= 0.25:
                    window.popleft()
                heights = [height for _, height in window]
                if stamp - window[0][0] >= 0.25 and max(heights) - min(heights) <= 1.0:
                    endpoint = median(heights)
                    for frame, sign, requested in held:
                        labels[frame] = (
                            min(requested, endpoint) if sign > 0 else max(requested, endpoint)
                        )
                    held.clear()
    return labels

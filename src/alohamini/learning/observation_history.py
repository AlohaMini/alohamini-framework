"""Causal history windows shared by local and remote native inference."""

import math
from bisect import bisect_right
from collections import deque

import torch


class ObservationHistory:
    def __init__(self, offsets, fps):
        self.offsets = {key: tuple(value) for key, value in offsets.items()}
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("History requires a positive recording FPS")
        for value in self.offsets.values():
            if not value or value[-1] != 0 or any(type(i) is not int or i > 0 for i in value):
                raise ValueError("Live history offsets must be causal and end at zero")
            if list(value) != sorted(set(value)):
                raise ValueError("History offsets must be ordered and unique")
        self.fps = fps
        self.span = max((-min(value) for value in self.offsets.values()), default=0) / fps
        self.frames = deque()

    def append(self, batch, timestamp):
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("History requires a finite source-client observation timestamp")
        if self.frames and timestamp < self.frames[-1][0]:
            raise ValueError("Observation clock moved backwards; reset the policy first")
        if not self.frames or timestamp > self.frames[-1][0]:
            self.frames.append(
                (timestamp, {key: batch[key].detach().clone() for key in self.offsets})
            )
        # Keep one sample before the earliest requested time for causal sample-and-hold.
        while len(self.frames) > 1 and self.frames[1][0] <= timestamp - self.span:
            self.frames.popleft()
        stamps = [frame[0] for frame in self.frames]
        result = dict(batch)
        for key, offsets in self.offsets.items():
            wanted = [timestamp + offset / self.fps for offset in offsets]
            indices = [max(0, bisect_right(stamps, value + 1e-9) - 1) for value in wanted]
            result[key] = torch.stack([self.frames[i][1][key] for i in indices], dim=1)
            result[key + "_is_pad"] = torch.tensor(
                [value < stamps[0] - 1e-9 for value in wanted],
                dtype=torch.bool,
                device=batch[key].device,
            )[None].expand(batch[key].shape[0], -1)
        return result


class AppliedActionHistory:
    """Raw action rows from the Host's ordered command-result journal."""

    def __init__(self, length, names, *, active=None):
        self.names = tuple(names)
        self.active = tuple(range(len(names))) if active is None else active
        self.rows = deque(maxlen=length)
        self.cursor = None
        self.session = None

    def read(self, safety):
        if safety.get("command_result_schema") == 1:
            results = safety["command_results"]
        elif "applied_actions" in safety:
            results = safety["applied_actions"]
        else:
            raise ValueError("This policy requires a Host with applied command results")
        session = (safety.get("host_session_id"), safety.get("control_epoch"))
        if self.cursor is not None and session != self.session:
            raise ValueError("Host session changed; reset the policy")
        self.session = session
        if self.cursor is None:
            # Opening or resetting a policy starts a new episode.
            self.cursor = max((r["result_id"] for r in results), default=0)
        for result in results:
            rid = result["result_id"]
            if rid <= self.cursor:
                continue
            if rid != self.cursor + 1:
                raise ValueError("Host lost applied-action history; reset the policy")
            if result["status"] == "applied":
                targets = result["targets"]
                row = [0.0] * len(self.names)
                for i in self.active:
                    name = self.names[i]
                    if name not in targets or not math.isfinite(targets[name]):
                        raise ValueError(
                            "Host receipt lacks the checkpoint's recorded action fields"
                        )
                    row[i] = targets[name]
                self.rows.append(row)
            elif result["status"] not in {"rejected", "superseded"}:
                raise ValueError("Unknown Host execution outcome; reset the policy")
            self.cursor = rid
        missing = self.rows.maxlen - len(self.rows)
        rows = [[0.0] * len(self.names)] * missing + list(self.rows)
        return torch.tensor(rows, dtype=torch.float32)[None]

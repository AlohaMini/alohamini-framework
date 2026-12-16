"""Bind named, operator-selected native checkpoints to the robot tools."""

import json
import re
from contextlib import ExitStack
from pathlib import Path

from alohamini._validation import finite_number


class PolicySkills:
    """The agent supplies only a name. The operator owns all execution settings."""

    def __init__(self, path, backend, *, robot_model, device):
        path = Path(path).expanduser().resolve()
        entries = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entries, dict) or not entries:
            raise ValueError("Expected a non-empty mapping of policy names")
        for name, entry in entries.items():
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name):
                raise ValueError("Invalid policy name")
            if not isinstance(entry, dict) or entry.keys() - {
                "path",
                "task",
                "duration_s",
                "max_calls",
            }:
                raise ValueError(f"Invalid settings for policy {name}")
            if not isinstance(entry.get("path"), str) or not entry["path"].strip():
                raise ValueError(f"Missing checkpoint for {name}")
            entry["path"] = (path.parent / Path(entry["path"]).expanduser()).resolve(strict=True)
            if not isinstance(entry.get("task"), str) or not entry["task"].strip():
                raise ValueError(f"Provide a task description for {name}")
            finite_number(entry.get("duration_s"), "duration_s")
            if not 0 < entry["duration_s"] <= 60:
                raise ValueError("Skill duration must be positive and at most 60 seconds")
            limit = entry.setdefault("max_calls", 1)
            if type(limit) is not int or limit < 1:
                raise ValueError("Each skill needs a positive integer max_calls")
        self.entries = entries
        self.robot_model = robot_model
        self.device = device
        self.backend = backend
        self.loaded = {}
        self.cleanup = ExitStack()

    def describe(self):
        names = {name: entry["task"] for name, entry in self.entries.items()}
        return "robot.run_policy(name) executes one of " + json.dumps(names, ensure_ascii=False)

    def _load(self, entry):
        from alohamini.learning.policy import NativePolicy
        from alohamini.learning.trajectory_execution import prepare_execution

        native = NativePolicy(
            entry["path"],
            device=self.device,
            task=entry["task"],
            robot_model=self.robot_model,
            calibration_mode="strict",
        )
        executor = prepare_execution(native, control_fps=native.fps)
        if hasattr(executor, "close"):
            self.cleanup.callback(executor.close)
        return executor

    def run(self, name):
        if not isinstance(name, str) or name not in self.entries:
            raise ValueError("Choose a configured policy name")
        entry = self.entries[name]
        if not entry["max_calls"]:
            raise ValueError(f"No remaining calls for {name}")
        if name not in self.loaded:
            self.loaded[name] = self._load(entry)
        executor = self.loaded[name]
        entry["max_calls"] -= 1
        receipt = self.backend.run_policy(
            executor, fps=executor.fps, duration_s=entry["duration_s"]
        )
        return {
            "policy": name,
            "manifest_sha256": executor.checkpoint_manifest_sha256,
            "fps": executor.fps,
            "duration_s": entry["duration_s"],
            **receipt,
        }

    def close(self):
        self.cleanup.close()
        self.loaded.clear()

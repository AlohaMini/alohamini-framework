"""Store only observed pictures, actions and actual outcomes in each interaction."""

import json
import re
import time
from contextlib import contextmanager
from uuid import uuid4

import numpy as np

from alohamini.agents._transcript import Transcript
from alohamini.datasets.experience.storage import RunLock, atomic_json


class _Records:
    def __init__(self, root, bench):
        name = re.sub(r"[^A-Za-z0-9_.-]+", "-", bench).strip("-")
        self.dir = root / f"{name}-{uuid4().hex[:12]}-{time.strftime('%Y%m%dT%H%M%S')}"
        self.dir.mkdir(parents=True)
        for folder in ("frames", "pictures", "cells", "workspace"):
            (self.dir / folder).mkdir()
        self._started = time.monotonic()

    def _append(self, name, entry):
        line = json.dumps(entry, ensure_ascii=False, allow_nan=False, default=lambda v: v.tolist())
        with (self.dir / name).open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def event(self, event):
        self._append("events.jsonl", {"t": round(time.monotonic() - self._started, 3), **event})

    def state(self, turn, state):
        self._append("states.jsonl", {"turn": turn, "state": state})

    def cell(self, turn, code, output, error, calls):
        (self.dir / "cells" / f"{turn:03d}.py").write_text(code, encoding="utf-8")
        self._append(
            "cells.jsonl",
            {
                "cell": turn,
                "t": round(time.monotonic() - self._started, 3),
                "code": code,
                "turn": turn,
                "output": output,
                "error": error,
                "calls": calls,
            },
        )


class Observations:
    def __init__(self, records):
        self.records = records
        self.capture = 0

    def observe(self, views):
        """Keep the exact pixels and geometry consumed by the measurement tools."""
        self.capture += 1
        event = {
            "kind": "observation",
            "capture": self.capture,
            "time_ns": time.time_ns(),
            "views": {},
        }
        for index, (name, view) in enumerate(views.items()):
            file = f"frames/{self.capture:05d}_{index}.npz"
            arrays = {key: value for key, value in vars(view).items() if value is not None}
            np.savez_compressed(self.records.dir / file, **arrays)
            event["views"][name] = file
        self.records.event(event)
        return self.capture


class Session(Observations):
    def state_text(self, state):
        return "State: " + json.dumps(state, allow_nan=False)

    def start(self, prompt, task, views, state):
        self.chat = Transcript(self.records.dir, prompt)
        (self.records.dir / "prompt.md").write_text(prompt, encoding="utf-8")
        self.records.state(0, state)
        initial = [(name, v.rgb, None) for name, v in views.items()]
        self.chat.user(f"Task: {task}\n{self.state_text(state)}", initial, start=True)
        self.chat.save()

    def _trim(self):
        dropped = self.chat.trim()
        if dropped:
            self.records.event({"kind": "pictures_dropped", "numbers": dropped})

    def wire(self):
        self._trim()
        return self.chat.wire()

    def decision(self, turn, decision):
        # Scripts bypass wire(). Record any evicted pictures before the next reply.
        self._trim()
        self.records.event({"kind": "reply", "turn": turn, "finish_status": decision.status})
        self.call_id = f"call_{turn:04d}"
        calls = []
        if decision.function:
            calls.append({"id": self.call_id, "type": "function", "function": decision.function})
        elif decision.code:
            calls.append(
                {
                    "id": self.call_id,
                    "type": "function",
                    "function": {
                        "name": "python",
                        "arguments": json.dumps({"code": decision.code}),
                    },
                }
            )
        self.chat.assistant(decision.text, calls)
        self.chat.save()

    def retry(self):
        self.chat.user("Call one of the available tools or finish the episode.")

    def feedback_pictures(self, tools):
        return tools.pictures or [(name, view.rgb, None) for name, view in tools.views.items()]

    def feedback(self, turn, code, output, error, tools, state):
        self.records.cell(turn, code, output, error, tools.calls)
        self.records.state(turn, state)
        self.chat.tool(self.call_id, output + ("\n" + error if error else ""))
        self.chat.user(self.state_text(state), self.feedback_pictures(tools))
        self.chat.save()


@contextmanager
def record_episode(root, metadata):
    """Publish the verdict last so interrupted episodes remain distinguishable."""
    record = _Records(root, metadata["bench"])
    result = {**metadata, "success": None, "infrastructure_valid": False}
    try:
        yield Session(record), result
    except BaseException as exc:
        result.update(end="interrupted", error=type(exc).__name__, success=None)
        raise
    else:
        result["infrastructure_valid"] = True
    finally:
        atomic_json(record.dir / "result.json", result)
        print(json.dumps({"record": str(record.dir), **result}, ensure_ascii=False))


def score_episode(episode, outcome):
    """Add the operator's task verdict once, after a completed Host interaction."""
    path = episode.expanduser().resolve(strict=True) / "result.json"
    with RunLock(path.with_name(".score.lock")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if (
            result.get("bench") != "host"
            or result.get("allow_motion") is not True
            or result.get("infrastructure_valid") is not True
            or result.get("success") is not None
            or not result.get("cells")
            or outcome not in ("success", "failure")
        ):
            raise ValueError("Only completed, unscored Host control episodes may be scored")
        result.update(
            success=outcome == "success", score_source="operator", scored_ns=time.time_ns()
        )
        atomic_json(path, result)

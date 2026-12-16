"""Store only observed pictures, actions and actual outcomes in each interaction."""

import json
import time
from contextlib import contextmanager
from uuid import uuid4

import numpy as np

from alohamini.datasets.experience.storage import RunLock, atomic_json


class Session:
    def __init__(self, records):
        self.records = records
        self.chat = None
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

    def _picture(self, cam, image, *, start=False, caption=None):
        kind = ("start_" if start else "view_") + cam
        pic = self.chat.picture(image, caption or cam, pinned=start, kind=kind)
        pic.file = self.records.picture(pic.number, kind, pic.data)
        return pic

    def start(self, prompt, task, views, state):
        from rua_harness.runtime.conversation import Conversation

        self.chat = Conversation(prompt, images_max=20, images_low=14)
        self.records.write_text("prompt.md", prompt)
        self.records.state({"turn": 0, "state": state})
        initial = [self._picture(name, v.rgb, start=True) for name, v in views.items()]
        self.chat.user(f"Task: {task}\nState: {json.dumps(state, allow_nan=False)}", initial)
        self.records.write_json("transcript.json", self.chat.for_record())

    def wire(self):
        dropped = self.chat.trim()
        if dropped:
            self.records.event({"kind": "pictures_dropped", "numbers": dropped})
        return self.chat.wire()

    def decision(self, turn, decision):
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
        self.records.write_json("transcript.json", self.chat.for_record())

    def retry(self):
        self.chat.user("Use the python tool for the next action or finish to end the episode.")

    def feedback(self, turn, code, output, error, tools, state):
        self.records.cell(
            turn, code, {"turn": turn, "output": output, "error": error, "calls": tools.calls}
        )
        self.records.state({"turn": turn, "state": state})
        self.chat.tool(self.call_id, output + ("\n" + error if error else ""))
        pictures = [
            self._picture(cam, image, caption=f"{cam} {json.dumps(info)}")
            for cam, image, info in tools.pictures
        ]
        if not pictures:
            pictures = [self._picture(name, view.rgb) for name, view in tools.views.items()]
        self.chat.user(f"State: {json.dumps(state, allow_nan=False)}", pictures)
        self.records.write_json("transcript.json", self.chat.for_record())


@contextmanager
def record_episode(root, metadata):
    """Commit the verdict last. Never include interrupted episodes in SFT."""
    from rua_harness.runtime.records import Records

    record = Records(root, {}, name=f"{metadata['bench']}-{uuid4().hex[:12]}")
    result = {**metadata, "success": None, "infrastructure_valid": False}
    try:
        yield Session(record), result
    except BaseException as exc:
        result.update(end="interrupted", error=type(exc).__name__, success=None)
        raise
    else:
        result["infrastructure_valid"] = True
    finally:
        record.close()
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

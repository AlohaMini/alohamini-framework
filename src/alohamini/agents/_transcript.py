"""Episode messages with file references on disk and a bounded live image window."""

import base64
import io
import json
import re

import numpy as np
from PIL import Image

from alohamini.datasets.experience.storage import atomic_json

_MAX_PICTURES = 20
_KEEP_PICTURES = 14
_MAX_URL_BYTES = 10_000_000


class Transcript:
    def __init__(self, directory, prompt):
        self.directory = directory
        self.messages = [{"role": "system", "content": prompt}]
        self._urls = {}
        self._initial = 0
        self.dropped = 0

    def _picture(self, camera, rgb, *, start):
        number = self.dropped + len(self._urls) + 1
        if start:
            self._initial = number
        kind = ("start_" if start else "view_") + camera
        name = re.sub(r"[^A-Za-z0-9_.-]+", "-", kind).strip("-")
        filename = f"pictures/{number:03d}_{name}.jpg"
        buffer = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).save(buffer, "JPEG", quality=90)
        data = buffer.getvalue()
        (self.directory / filename).write_bytes(data)
        self._urls[number] = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        return {"type": "picture", "number": number, "file": filename}

    def user(self, text, pictures=(), *, start=False):
        parts = [{"type": "text", "text": text}]
        for cam, rgb, info in pictures:
            ref = self._picture(cam, rgb, start=start)
            caption = cam if info is None else f"{cam} {json.dumps(info)}"
            parts.append({"type": "text", "text": f"[picture {ref['number']}: {caption}]"})
            parts.append(ref)
        self.messages.append({"role": "user", "content": parts if len(parts) > 1 else text})

    def assistant(self, text, calls):
        message = {"role": "assistant", "content": text or ""}
        if calls:
            message["tool_calls"] = calls
        self.messages.append(message)

    def tool(self, call_id, text):
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": text})

    def save(self):
        atomic_json(self.directory / "transcript.json", self.messages)

    def trim(self):
        """Pin the initial camera views and release evicted JPEGs before the next decision."""
        size = sum(map(len, self._urls.values()))
        if len(self._urls) <= _MAX_PICTURES and size <= _MAX_URL_BYTES:
            return []
        dropped = []
        for message in self.messages:
            if not isinstance(message["content"], list):
                continue
            for part in message["content"]:
                if len(self._urls) <= _KEEP_PICTURES and size <= _MAX_URL_BYTES * 7 // 10:
                    return dropped
                if part["type"] != "picture" or part["number"] <= self._initial:
                    continue
                number = part["number"]
                size -= len(self._urls.pop(number))
                dropped.append(number)
                self.dropped += 1
                part.clear()
                part.update(
                    type="text",
                    text=f"[picture {number} removed to keep the conversation small; "
                    "call look() again for a current one]",
                )
        return dropped

    def wire(self):
        messages = []
        for message in self.messages:
            if isinstance(message["content"], list):
                parts = [
                    {"type": "image_url", "image_url": {"url": self._urls[part["number"]]}}
                    if part["type"] == "picture"
                    else part
                    for part in message["content"]
                ]
                message = {**message, "content": parts}
            messages.append(message)
        return messages

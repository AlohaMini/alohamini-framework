"""HTTP helpers for local image uploads."""

import time


def discard_upload(handler, limit):
    """Let a local sender finish a bounded POST after an early rejection."""
    value = handler.headers.get("Content-Length", "")
    if len(value) > 9 or not value.isdecimal() or int(value) > limit:
        return
    remaining = int(value)
    deadline = time.monotonic() + 0.5
    try:
        while remaining and (timeout := deadline - time.monotonic()) > 0:
            handler.connection.settimeout(timeout)
            chunk = handler.rfile.read1(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)
    except OSError:
        pass  # The peer stopped uploading after receiving the rejection.

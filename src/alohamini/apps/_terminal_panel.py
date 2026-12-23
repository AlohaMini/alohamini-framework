"""Fixed in-place terminal status panel with automatic plain-text fallback."""

from __future__ import annotations

import os
import re
import shutil
import sys
from collections.abc import Sequence

_ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")

ANSI_BOLD = "1"
ANSI_DIM = "2"
ANSI_RED = "31"
ANSI_BOLD_RED = "1;31"
ANSI_GREEN = "32"
ANSI_YELLOW = "33"
ANSI_CYAN = "36"


def strip_ansi(text: str) -> str:
    """Remove ANSI SGR color sequences from text."""
    return _ANSI_SGR_RE.sub("", text)


def style_text(text: str, code: str, *, enabled: bool) -> str:
    """Wrap text in a single ANSI SGR sequence when styling is enabled."""
    return f"\033[{code}m{text}\033[0m" if enabled else text


def _truncate_visible(text: str, max_columns: int) -> str:
    """Clamp text to max_columns visible characters without breaking SGR codes."""
    if max_columns <= 0:
        return ""
    out: list[str] = []
    visible = 0
    styled = False
    truncated = False
    pos = 0
    for match in _ANSI_SGR_RE.finditer(text):
        chunk = text[pos : match.start()]
        if chunk:
            remaining = max_columns - visible
            if len(chunk) > remaining:
                out.append(chunk[:remaining])
                visible = max_columns
                truncated = True
                break
            out.append(chunk)
            visible += len(chunk)
        seq = match.group(0)
        out.append(seq)
        styled = seq != "\x1b[0m"
        pos = match.end()
    if not truncated and pos < len(text):
        chunk = text[pos:]
        remaining = max_columns - visible
        if len(chunk) > remaining:
            out.append(chunk[:remaining])
            truncated = True
        else:
            out.append(chunk)
    if truncated and styled:
        out.append("\033[0m")
    return "".join(out)


class LivePanel:
    """Render a multi-line status block in place on interactive TTYs.

    On an interactive TTY, each render moves the cursor back to the top of the
    previous block and overwrites lines atomically so only changing values
    update without scrolling the terminal. On pipes, log files, or captured
    test streams, it writes plain lines with zero ANSI escape sequences.
    """

    def __init__(self, *, stream=None, interactive: bool | None = None) -> None:
        self._stream = stream
        self._interactive = interactive
        self._rendered_lines = 0

    def _target(self):
        return sys.stdout if self._stream is None else self._stream

    def is_interactive(self) -> bool:
        if self._interactive is not None:
            return self._interactive
        stream = self._target()
        isatty = getattr(stream, "isatty", None)
        if not callable(isatty) or not isatty():
            return False
        return os.environ.get("TERM", "").lower() != "dumb"

    def supports_color(self) -> bool:
        return self.is_interactive() and not os.environ.get("NO_COLOR")

    def render(self, lines: Sequence[str]) -> None:
        clean = [str(line).replace("\r", "").replace("\n", " ") for line in lines]
        if not clean:
            return
        stream = self._target()
        if not self.is_interactive():
            plain = [strip_ansi(line) for line in clean]
            stream.write("\n".join(plain) + "\n")
            stream.flush()
            self._rendered_lines = 0
            return

        # Keep every row strictly within one terminal line so cursor-up counts stay exact.
        raw_columns = shutil.get_terminal_size((120, 24)).columns
        columns = max(1, (raw_columns if raw_columns > 0 else 120) - 1)
        clamped = [_truncate_visible(line, columns) for line in clean]
        parts: list[str] = []
        if self._rendered_lines > 0:
            parts.append(f"\033[{self._rendered_lines}F")
        for line in clamped:
            parts.append(f"\r\033[2K{line}\n")
        if len(clamped) < self._rendered_lines:
            parts.append("\033[J")
        stream.write("".join(parts))
        stream.flush()
        self._rendered_lines = len(clamped)

    def suspend(self) -> None:
        """Leave the current block intact so external logs/prompts print below it."""
        self._rendered_lines = 0

    def clear(self) -> None:
        """Erase the current in-place block on interactive TTYs."""
        if self._rendered_lines > 0 and self.is_interactive():
            stream = self._target()
            stream.write(f"\033[{self._rendered_lines}F\033[J")
            stream.flush()
        self._rendered_lines = 0

    def finish(self) -> None:
        """Release the panel cleanly at exit without erasing the final state."""
        self._rendered_lines = 0

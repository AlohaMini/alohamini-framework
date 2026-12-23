"""Fixed in-place terminal status panel with automatic plain-text fallback."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import sys
import threading
import weakref
from collections.abc import Sequence

_ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")

ANSI_BOLD = "1"
ANSI_DIM = "2"
ANSI_RED = "31"
ANSI_BOLD_RED = "1;31"
ANSI_GREEN = "32"
ANSI_YELLOW = "33"
ANSI_CYAN = "36"

_SHORT_JOINT_NAMES = {
    "shoulder_pan": "pan",
    "shoulder_lift": "lift",
    "elbow_flex": "elbow",
    "wrist_flex": "w_flex",
    "wrist_yaw": "w_yaw",
    "wrist_roll": "w_roll",
    "gripper": "grip",
}

_SHORT_SPECIAL_MOTORS = {
    "base_left_wheel": "base.L",
    "base_back_wheel": "base.B",
    "base_right_wheel": "base.R",
    "lift_axis": "lift",
}

_IO_LOCK = threading.RLock()
_ACTIVE_PANELS: weakref.WeakSet[LivePanel] = weakref.WeakSet()
_ORIG_STREAM_EMIT = logging.StreamHandler.emit
_LOGGING_WRAPPED = False


def short_joint_name(motor: str) -> str:
    """Return a compact joint token for an arm motor name."""
    for prefix in ("arm_left_", "arm_right_"):
        if motor.startswith(prefix):
            suffix = motor.removeprefix(prefix)
            return _SHORT_JOINT_NAMES.get(suffix, suffix)
    return _SHORT_SPECIAL_MOTORS.get(motor, motor)


def short_motor_label(motor: str) -> str:
    """Return a concise, human-scannable motor label for interactive status panels."""
    if motor.startswith("arm_left_"):
        return f"L.{short_joint_name(motor)}"
    if motor.startswith("arm_right_"):
        return f"R.{short_joint_name(motor)}"
    return _SHORT_SPECIAL_MOTORS.get(motor, motor)


def _stream_writes_to_console(handler: logging.StreamHandler) -> bool:
    """Return True when a StreamHandler targets stdout, stderr, or a TTY."""
    if isinstance(handler, logging.FileHandler):
        return False
    stream = getattr(handler, "stream", None)
    if stream is None:
        return False
    if stream in (sys.stdout, sys.stderr):
        return True
    isatty = getattr(stream, "isatty", None)
    return callable(isatty) and bool(isatty())


def _wrapped_stream_emit(self: logging.StreamHandler, record: logging.LogRecord) -> None:
    if _ACTIVE_PANELS and _stream_writes_to_console(self):
        with _IO_LOCK:
            for panel in list(_ACTIVE_PANELS):
                panel._rendered_lines = 0
            _ORIG_STREAM_EMIT(self, record)
        return
    _ORIG_STREAM_EMIT(self, record)


def _ensure_logging_hook() -> None:
    global _LOGGING_WRAPPED
    if not _LOGGING_WRAPPED:
        logging.StreamHandler.emit = _wrapped_stream_emit  # type: ignore[method-assign]
        _LOGGING_WRAPPED = True


def suspend_active_panels() -> None:
    """Detach cursor tracking on every active panel so external output never collides."""
    with _IO_LOCK:
        for panel in list(_ACTIVE_PANELS):
            panel._rendered_lines = 0


@contextlib.contextmanager
def suspend_for_external_write():
    """Hold the panel I/O lock and suspend active panels around an external stdout write."""
    with _IO_LOCK:
        for panel in list(_ACTIVE_PANELS):
            panel._rendered_lines = 0
        yield


def strip_ansi(text: str) -> str:
    """Remove ANSI SGR color sequences from text."""
    return _ANSI_SGR_RE.sub("", text)


def style_text(text: str, code: str, *, enabled: bool) -> str:
    """Wrap text in a single ANSI SGR sequence when styling is enabled."""
    return f"\033[{code}m{text}\033[0m" if enabled else text


def _terminal_columns(stream) -> int:
    """Query the live kernel TTY width first so stale $COLUMNS never causes line wrapping."""
    fileno = getattr(stream, "fileno", None)
    if callable(fileno):
        try:
            cols = os.get_terminal_size(fileno()).columns
            if cols > 0:
                return cols
        except (OSError, ValueError):
            pass
    cols = shutil.get_terminal_size((120, 24)).columns
    return cols if cols > 0 else 120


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


@contextlib.contextmanager
def suppress_terminal_echo(stream=None):
    """Suppress POSIX TTY input echo during global keyboard-hook loops.

    Global X11 key listeners (pynput) do not consume bytes from the terminal's
    stdin, so held movement keys and Enter would otherwise echo below a live
    panel (shifting the cursor and stranding top rows) and dump buffered
    characters back into the shell on exit. Keeps ISIG intact for Ctrl+C.
    """
    target = sys.stdin if stream is None else stream
    isatty = getattr(target, "isatty", None)
    fileno = getattr(target, "fileno", None)
    if not callable(isatty) or not isatty() or not callable(fileno):
        yield
        return
    try:
        import termios
    except ImportError:
        yield
        return
    try:
        fd = fileno()
        original = termios.tcgetattr(fd)
    except (OSError, ValueError, termios.error):
        yield
        return
    updated = list(original)
    echo_bits = termios.ECHO | getattr(termios, "ECHONL", 0)
    updated[3] = updated[3] & ~echo_bits
    try:
        termios.tcsetattr(fd, termios.TCSADRAIN, updated)
    except (OSError, termios.error):
        yield
        return
    try:
        yield
    finally:
        try:
            # TCSAFLUSH discards unread buffered keystrokes before restoring ECHO.
            termios.tcsetattr(fd, termios.TCSAFLUSH, original)
        except (OSError, termios.error):
            pass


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
        with _IO_LOCK:
            stream = self._target()
            if not self.is_interactive():
                plain = [strip_ansi(line) for line in clean]
                stream.write("\n".join(plain) + "\n")
                stream.flush()
                self._rendered_lines = 0
                return

            _ensure_logging_hook()
            # Keep every row strictly within one terminal line so cursor-up counts stay exact.
            columns = max(1, _terminal_columns(stream) - 1)
            clamped = [_truncate_visible(line, columns) for line in clean]
            parts: list[str] = []
            if self._rendered_lines > 0:
                parts.append(f"\033[{self._rendered_lines}A\r")
            for line in clamped:
                parts.append(f"\r\033[2K{line}\n")
            if len(clamped) < self._rendered_lines:
                parts.append("\033[J")
            stream.write("".join(parts))
            stream.flush()
            self._rendered_lines = len(clamped)
            _ACTIVE_PANELS.add(self)

    def suspend(self) -> None:
        """Leave the current block intact so external logs/prompts print below it."""
        with _IO_LOCK:
            self._rendered_lines = 0

    def clear(self) -> None:
        """Erase the current in-place block on interactive TTYs."""
        with _IO_LOCK:
            if self._rendered_lines > 0 and self.is_interactive():
                stream = self._target()
                stream.write(f"\033[{self._rendered_lines}A\r\033[J")
                stream.flush()
            self._rendered_lines = 0
            _ACTIVE_PANELS.discard(self)

    def finish(self) -> None:
        """Release the panel cleanly at exit without erasing the final state."""
        with _IO_LOCK:
            self._rendered_lines = 0
            _ACTIVE_PANELS.discard(self)

"""Bundled Fast-RUA programs for interactive EmbodiChain tasks."""

from pathlib import Path

_PROGRAMS = {
    "reach": "reach.py",
    "push": "push.py",
    "color-sort": "color_sort.py",
}


def demonstration(task: str) -> Path:
    if task not in _PROGRAMS:
        raise ValueError(f"No demonstration for {task!r}. Choose from {', '.join(_PROGRAMS)}.")
    return Path(__file__).with_name("assets") / "experts" / _PROGRAMS[task]

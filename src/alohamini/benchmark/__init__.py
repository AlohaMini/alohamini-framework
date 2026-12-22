"""AlohaMini-Bench (benchmark2pro) suite, scoring, vision verification, and trajectory metrics.

Shared between real-robot evaluation (`alohamini evaluate --benchmark2pro`),
offline dataset auditing (`alohamini benchmark ...`), and EmbodiChain simulation.
Optional dependencies (cv2, numpy, pyarrow) are imported lazily so minimal
CLI/Host environments can inspect commands, cards, and built-in references cleanly.
"""

from __future__ import annotations

from .scoring import (
    VIOLATION_LEVELS,
    EpisodeOutcome,
    EpisodeScore,
    aggregate_results,
    load_results_jsonl,
    parse_operator_tag,
    render_summary_markdown,
    score_episode,
    write_results_jsonl,
    write_summary_csv,
)
from .suite import (
    BENCHMARK2PRO_CARDS,
    BENCHMARK2PRO_VERSION,
    TASKS,
    BenchmarkCard,
    TaskSpec,
    default_cards,
    filter_cards,
    get_card,
    get_task,
    load_suite,
    save_suite,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BUILTIN_DEMO_REFS_PATH": (".dataset_metrics", "BUILTIN_DEMO_REFS_PATH"),
    "DemoReference": (".dataset_metrics", "DemoReference"),
    "EpisodeMetrics": (".dataset_metrics", "EpisodeMetrics"),
    "calibrate_demo_reference": (".dataset_metrics", "calibrate_demo_reference"),
    "estimate_gripper_retries": (".dataset_metrics", "estimate_gripper_retries"),
    "extract_episode_metrics": (".dataset_metrics", "extract_episode_metrics"),
    "write_summary_xlsx": (".excel_export", "write_summary_xlsx"),
    "list_dataset_episode_ids": (".dataset_metrics", "list_dataset_episode_ids"),
    "load_builtin_demo_refs": (".dataset_metrics", "load_builtin_demo_refs"),
    "load_demo_refs": (".dataset_metrics", "load_demo_refs"),
    "save_demo_refs": (".dataset_metrics", "save_demo_refs"),
    "WhiteboardClearance": (".vision", "WhiteboardClearance"),
    "compute_dataset_whiteboard_clearance": (".vision", "compute_dataset_whiteboard_clearance"),
    "compute_episode_whiteboard_clearance": (".vision", "compute_episode_whiteboard_clearance"),
    "compute_whiteboard_clearance": (".vision", "compute_whiteboard_clearance"),
    "load_episode_boundary_frames": (".vision", "load_episode_boundary_frames"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module = import_module(target[0], __name__)
    value = getattr(module, target[1])
    globals()[name] = value
    return value


__all__ = [
    "BENCHMARK2PRO_CARDS",
    "BENCHMARK2PRO_VERSION",
    "BUILTIN_DEMO_REFS_PATH",
    "TASKS",
    "VIOLATION_LEVELS",
    "BenchmarkCard",
    "DemoReference",
    "EpisodeMetrics",
    "EpisodeOutcome",
    "EpisodeScore",
    "TaskSpec",
    "WhiteboardClearance",
    "aggregate_results",
    "calibrate_demo_reference",
    "compute_dataset_whiteboard_clearance",
    "compute_episode_whiteboard_clearance",
    "compute_whiteboard_clearance",
    "default_cards",
    "estimate_gripper_retries",
    "extract_episode_metrics",
    "filter_cards",
    "get_card",
    "get_task",
    "list_dataset_episode_ids",
    "load_builtin_demo_refs",
    "load_demo_refs",
    "load_episode_boundary_frames",
    "load_results_jsonl",
    "load_suite",
    "parse_operator_tag",
    "render_summary_markdown",
    "save_demo_refs",
    "save_suite",
    "score_episode",
    "write_results_jsonl",
    "write_summary_csv",
    "write_summary_xlsx",
]

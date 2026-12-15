"""Run the geometry pipeline and optional Gaussian/Isaac stages in their respective environments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from filelock import FileLock, Timeout

from .artifacts import (
    DEPENDENCIES,
    MAP2_FRAMES,
    MAP2_OUTPUT,
    MAP2_PREDICTIONS,
    prerequisites,
    stage_outputs,
)
from .lingbot_map2_infer import ORIENTATIONS

TAG = "[cli]"

STAGES = tuple(DEPENDENCIES)
DEFAULT_UNTIL = "scene_prep"

DEFAULTS: dict[str, Any] = {
    "main_python": sys.executable,
    "nurec_python": sys.executable,
    "isaac_python": sys.executable,
    "lingbot_backend": "v2",
    "lingbot_repo": None,
    "lingbot_model": None,
    "lingbot_config": None,
    "robot": None,
    "video": None,
    "workdir": None,
    "stage_args": {},
}


def _log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


def load_config(config_path: Path | None) -> dict[str, Any]:
    """DEFAULTS <- YAML file (when given). CLI overrides are applied later."""
    cfg = dict(DEFAULTS)
    if config_path is None:
        return cfg
    try:
        import yaml
    except ImportError:
        raise SystemExit(
            f"{TAG} ERROR: --config given but PyYAML is not importable under {sys.executable}"
        ) from None
    if not config_path.is_file():
        raise SystemExit(f"{TAG} ERROR: config not found: {config_path}")
    loaded = yaml.safe_load(config_path.read_text()) or {}
    if not isinstance(loaded, dict):
        raise SystemExit(f"{TAG} ERROR: config must be a YAML mapping: {config_path}")
    cfg.update(loaded)
    return cfg


def stage_extra_args(cfg: dict[str, Any], stage: str) -> list[str]:
    """Normalize cfg['stage_args'][stage] to a flat argv list.

    dict -> ``--key value`` pairs (key used verbatim — stage modules differ on
    underscore vs hyphen flags, so NO rewriting); ``true`` -> bare flag,
    ``false``/``null`` -> dropped. list -> passed through as strings.
    """
    spec = (cfg.get("stage_args") or {}).get(stage)
    if spec is None:
        return []
    if isinstance(spec, dict):
        out: list[str] = []
        for k, v in spec.items():
            flag = f"--{k}"
            if v is True:
                out.append(flag)
            elif isinstance(v, (list, tuple)):
                out.extend([flag, *map(str, v)])
            elif v is False or v is None:
                continue
            else:
                out.extend([flag, str(v)])
        return out
    if isinstance(spec, (list, tuple)):
        return [str(x) for x in spec]
    raise SystemExit(f"{TAG} ERROR: stage_args.{stage} must be a mapping or list")


def build_cmd(
    stage: str,
    cfg: dict[str, Any],
    workdir: Path,
    video: Path | None,
    force: bool,
    gui: bool,
) -> list[str]:
    """argv for one stage subprocess (explicit paths bridge stage-default gaps)."""
    main_py = str(cfg["main_python"])
    W = str(workdir)
    use_map2 = cfg.get("lingbot_backend", "v2") == "v2"

    def base(mod: str, python: str = main_py) -> list[str]:
        return [python, "-m", f"video2sim.{mod}", "--workdir", W]

    if stage == "extract":
        if video is None:
            raise SystemExit(
                f"{TAG} ERROR: extract must run but no VIDEO was given "
                f"(pass it positionally or as config key 'video')"
            )
        cmd = [main_py, "-m", "video2sim.extract", str(video), "--workdir", W]
        if force:
            cmd.append("--force")  # extract refuses to clobber stale frames otherwise
    elif stage == "lingbot_infer":
        if use_map2:
            cmd = base("lingbot_map2_infer")
            if cfg.get("lingbot_config"):
                cmd += ["--model-config", str(cfg["lingbot_config"])]
            if force:
                cmd.append("--force")
        else:
            cmd = base("lingbot_infer") + ["--python", main_py]
        if cfg.get("lingbot_repo"):
            cmd += ["--lingbot-repo", str(cfg["lingbot_repo"])]
        if cfg.get("lingbot_model"):
            cmd += ["--model", str(cfg["lingbot_model"])]
    elif stage == "fuse":
        cmd = base("fuse")
    elif stage == "refine":
        # refine's own defaults probe WORKDIR/fuse/ then WORKDIR root; pass
        # the fuse outputs explicitly anyway to keep the stage deterministic.
        cmd = base("refine") + [
            "--mesh",
            str(workdir / "fuse" / "mvtsdf_mesh.ply"),
            "--cloud",
            str(workdir / "fuse" / "mvtsdf.ply"),
        ]
    elif stage == "to_colmap":
        cmd = base("to_colmap")
    elif stage == "train":
        cmd = base("train")
    elif stage == "export":
        cmd = base("export") + ["--nurec-python", str(cfg["nurec_python"])]
    elif stage == "scene_prep":
        cmd = base("scene_prep")
    elif stage == "scene":
        cmd = base("scene", python=str(cfg["isaac_python"]))
        if cfg.get("robot"):
            cmd += ["--robot", str(cfg["robot"])]
        if gui:
            cmd.append("--gui")
    else:
        raise ValueError(f"unknown stage {stage!r}")
    if use_map2:
        if stage in ("fuse", "refine", "to_colmap"):
            cmd += ["--pred", str(workdir / MAP2_PREDICTIONS)]
        if stage == "fuse":
            cmd += ["--frames_glob", str(workdir / MAP2_FRAMES / "f_*.jpg")]
        elif stage == "to_colmap":
            cmd += ["--frames_dir", str(workdir / MAP2_FRAMES)]
        elif stage == "train":
            cmd += ["--frames-dir", str(workdir / MAP2_FRAMES)]
    # Intermediate paths are a contract between stages. Standalone commands
    # still accept custom input/output paths.
    extra = stage_extra_args(cfg, stage)
    managed = {
        "extract": {"--out"},
        "lingbot_infer": {
            "--frames",
            "--out",
            "--model",
            "--model-config",
            "--lingbot-repo",
            "--force",
        },
        "fuse": {"--pred", "--frames_glob", "--out"},
        "refine": {"--mesh", "--cloud", "--pred", "--out-prefix"},
        "scene_prep": {"--mesh", "--out"},
        "to_colmap": {"--pred", "--cloud", "--frames_dir"},
        "train": {"--frames-dir", "--sparse-dir", "--out", "--vggt"},
        "export": {"--splat", "--tsdf", "--out-ply", "--usdz", "--no-usdz"},
        "scene": {"--usdz", "--align-npz", "--collider-npz", "--save-usd"},
    }
    for token in extra:
        if token.split("=", 1)[0] in managed[stage] | {"--workdir"}:
            raise ValueError(
                f"{stage}: {token} overrides a pipeline path; use the standalone stage"
            )
    if stage == "lingbot_infer" and cfg.get("orientation") is not None:
        extra += ["--orientation", str(cfg["orientation"])]
    return cmd + extra


def run_stage(stage: str, cmd: list[str]) -> float:
    """Run one stage subprocess; return elapsed seconds. Exits on failure."""
    env = os.environ.copy()
    env["PATH"] = str(Path(cmd[0]).parent) + os.pathsep + env.get("PATH", "")
    _log(f"--- {stage}: " + " ".join(cmd))
    t0 = time.monotonic()
    # A wheel lives alongside the geometry environment's binary dependencies.
    # Expose only this package to the selected interpreter and its subprocesses.
    with TemporaryDirectory(prefix="video2sim-") as import_root:
        Path(import_root, "video2sim").symlink_to(
            Path(__file__).resolve().parent, target_is_directory=True
        )
        paths = [import_root]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
        proc = subprocess.run(cmd, env=env)
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        raise SystemExit(
            f"{TAG} ERROR: stage '{stage}' failed with exit code {proc.returncode} after {dt:.1f}s"
        )
    _log(f"--- {stage}: done in {dt:.1f}s")
    return dt


def run_pipeline(
    video: Path | None,
    workdir: Path,
    cfg: dict[str, Any],
    from_stage: str = STAGES[0],
    until_stage: str = DEFAULT_UNTIL,
    gui: bool = False,
    force: bool = False,
) -> None:
    """Resume stages only after successful completion with matching configuration."""
    workdir = workdir.expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    state_dir = workdir / ".video2sim"
    state_dir.mkdir(exist_ok=True)
    try:
        with FileLock(state_dir / "run.lock", timeout=0):
            _run(
                video,
                workdir,
                dict(cfg),
                from_stage,
                until_stage,
                gui,
                force,
                state_dir / "stages.json",
            )
    except Timeout:
        raise ValueError(f"Another reconstruction is using {workdir}") from None


def _signature(paths, root):
    """Fingerprint the file list and its stat metadata, without rereading large artifacts."""
    if not paths:
        return None
    digest = hashlib.sha256()
    for path in paths:
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        if not path.is_file() or not stat.st_size:
            return None
        entry = [str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns]
        digest.update(json.dumps(entry).encode())
    return digest.hexdigest()


def _run(video, workdir, cfg, first, last, gui, force, state_file):
    needed = prerequisites(last)
    if first not in needed:
        raise ValueError(f"{first} is not a prerequisite of {last}")
    selected = [s for s in STAGES[STAGES.index(first) :] if s in needed]
    backend = cfg.get("lingbot_backend", "v2")
    if backend not in ("v1", "v2"):
        raise ValueError("lingbot_backend must be v1 or v2")
    if cfg.get("orientation") is not None and (
        backend != "v2" or cfg["orientation"] not in ORIENTATIONS
    ):
        raise ValueError("orientation requires LingBot-Map 2.0 and must be landscape or portrait")
    other = (
        any((workdir / "lingbot").glob("pred-*.pt"))
        if backend == "v2"
        else (workdir / MAP2_OUTPUT).exists()
    )
    if other:
        raise ValueError(f"{workdir} contains predictions from another backend. Use a new workdir.")

    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    if video is None and state.get("video"):
        video = Path(state["video"])
    if video is not None:
        video = video.expanduser().resolve()
        if state.get("video") not in (None, str(video)) and not (force and first == "extract"):
            raise ValueError(
                "A different video owns this workdir. Use a new workdir or --force from extract."
            )
    # A saved stage can be reopened without repeating a long checkpoint path.
    requested_model = cfg.get("lingbot_model")
    model_changed = requested_model and str(
        Path(requested_model).expanduser().absolute()
    ) != state.get("lingbot_model")
    for key in ("lingbot_model", "lingbot_config", "lingbot_repo"):
        previous_value = None if key == "lingbot_config" and model_changed else state.get(key)
        value = cfg.get(key) or previous_value
        if value:
            cfg[key] = str(Path(value).expanduser().absolute())

    def save():
        pending = state_file.with_suffix(".tmp")
        pending.write_text(json.dumps(state) + "\n")
        pending.replace(state_file)

    _log("stages: " + " -> ".join(selected))
    for stage in selected:
        dependency_files = {}
        for dep in DEPENDENCIES[stage]:
            current = _signature(stage_outputs(dep, workdir, backend), workdir)
            dependency_files[dep] = current
            if not current or (dep in state and state[dep].get("outputs") != current):
                raise ValueError(f"{stage} needs completed {dep} outputs. Resume from {dep}.")
        cmd = build_cmd(stage, cfg, workdir, video, force=False, gui=gui)
        sources = []
        if stage == "extract":
            sources = [video]
        elif stage == "lingbot_infer":
            sources = [Path(cfg[k]) for k in ("lingbot_model", "lingbot_config") if cfg.get(k)]
            if backend == "v2" and not cfg.get("lingbot_model"):
                raise ValueError("v2 inference requires --lingbot-model")
            if backend == "v2" and not cfg.get("lingbot_config"):
                sibling = Path(cfg["lingbot_model"]).with_name("config.json")
                sources.append(
                    sibling if sibling.is_file() else Path(str(cfg["lingbot_model"]) + ".json")
                )
        inputs = []
        for source in sources:
            stat = source.stat()
            inputs.append([str(source), stat.st_size, stat.st_mtime_ns])
        # Do not let the interactive viewer flag change the reconstruction identity.
        settings = [[token for token in cmd if token != "--gui"], inputs, dependency_files]
        outputs = _signature(stage_outputs(stage, workdir, backend), workdir)
        managed_stage = state.get(stage, {}).get("owned", False)
        if stage in ("extract", "lingbot_infer") and outputs and not managed_stage and not force:
            raise ValueError(
                f"Existing {stage} output has no completion record. "
                "Use --force or --from a later stage."
            )
        previous = state.get(stage, {})
        if previous.get("settings") != settings and previous.get("outputs") and not force:
            raise ValueError(
                f"{stage} inputs or settings changed. Use a new workdir or --force from {stage}."
            )
        if (
            outputs
            and outputs == previous.get("outputs")
            and not force
            and not (stage == "scene" and gui)
        ):
            _log(f"{stage}: using completed outputs")
            continue
        if stage == "extract":
            state["video"] = str(video)
        if stage == "lingbot_infer":
            for key in ("lingbot_model", "lingbot_config", "lingbot_repo"):
                state[key] = cfg.get(key)
        # Invalidate consumers before starting, even if this invocation stops
        # early or the subprocess is interrupted while replacing its outputs.
        for dependent in STAGES:
            if stage in prerequisites(dependent):
                owned = dependent == stage or state.get(dependent, {}).get("owned", False)
                state[dependent] = {"owned": owned}
        save()
        if stage == "extract" or (stage == "lingbot_infer" and backend == "v2"):
            if force or managed_stage:
                cmd.append("--force")
        run_stage(stage, cmd)
        outputs = _signature(stage_outputs(stage, workdir, backend), workdir)
        if not outputs:
            raise ValueError(f"{stage} did not produce its expected outputs")
        state[stage] = {"owned": True, "settings": settings, "outputs": outputs}
        save()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="alohamini-video2sim",
        description="Reconstruct a scene mesh and collider from video. "
        "Optionally build a Gaussian scene for Isaac Sim.",
        epilog="stages: "
        + " -> ".join(STAGES)
        + f"  ('scene' runs only with --gui or --until scene; "
        f"default --until {DEFAULT_UNTIL})",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    run = sub.add_parser(
        "run", help="run the pipeline (idempotent: existing stage outputs are skipped)"
    )
    run.add_argument(
        "video",
        type=Path,
        nargs="?",
        default=None,
        help="input phone video (optional when resuming past extract)",
    )
    run.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="pipeline working directory (all stage outputs land here)",
    )
    run.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config merged over defaults; CLI flags override it",
    )
    run.add_argument(
        "--from",
        dest="from_stage",
        choices=STAGES,
        default=STAGES[0],
        help="first stage to run (default: extract)",
    )
    run.add_argument(
        "--until",
        dest="until_stage",
        choices=STAGES,
        default=None,
        help=f"last stage to run (default: {DEFAULT_UNTIL}; --gui bumps it to scene)",
    )
    run.add_argument(
        "--gui",
        action="store_true",
        help="run the scene stage with the Isaac GUI open "
        "(implies --until scene unless --until is given)",
    )
    run.add_argument(
        "--force", action="store_true", help="re-run selected stages even when their outputs exist"
    )
    run.add_argument(
        "--main-python", type=Path, default=None, help="main venv interpreter override"
    )
    run.add_argument(
        "--nurec-python",
        type=Path,
        default=None,
        help="NuRec venv interpreter override (export USDZ substep)",
    )
    run.add_argument(
        "--isaac-python",
        type=Path,
        default=None,
        help="Isaac venv interpreter override (scene stage)",
    )
    run.add_argument(
        "--lingbot-backend",
        choices=("v1", "v2"),
        default=None,
        help="LingBot-Map inference version (default: v2)",
    )
    run.add_argument(
        "--lingbot-repo", type=Path, default=None, help="LingBot-Map checkout override"
    )
    run.add_argument(
        "--orientation",
        choices=ORIENTATIONS,
        help="orient the LingBot-Map 2.0 input size (default: use configured dimensions)",
    )
    run.add_argument("--lingbot-model", type=Path, default=None, help="LingBot checkpoint override")
    run.add_argument(
        "--lingbot-config",
        type=Path,
        default=None,
        help="paired checkpoint JSON for LingBot-Map 2.0",
    )
    run.add_argument(
        "--robot", type=Path, default=None, help="robot USD override for the scene stage"
    )
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    for key, val in (
        ("main_python", args.main_python),
        ("nurec_python", args.nurec_python),
        ("isaac_python", args.isaac_python),
        ("lingbot_backend", args.lingbot_backend),
        ("orientation", args.orientation),
        ("lingbot_repo", args.lingbot_repo),
        ("lingbot_model", args.lingbot_model),
        ("lingbot_config", args.lingbot_config),
        ("robot", args.robot),
    ):
        if val is not None:
            cfg[key] = val

    video = (
        args.video if args.video is not None else (Path(cfg["video"]) if cfg.get("video") else None)
    )
    workdir = (
        args.workdir
        if args.workdir is not None
        else (Path(cfg["workdir"]) if cfg.get("workdir") else None)
    )
    if workdir is None:
        raise SystemExit(f"{TAG} ERROR: --workdir is required (or config key 'workdir')")
    until = args.until_stage or ("scene" if args.gui else DEFAULT_UNTIL)

    try:
        run_pipeline(
            video,
            workdir,
            cfg,
            from_stage=args.from_stage,
            until_stage=until,
            gui=args.gui,
            force=args.force,
        )
    except (OSError, ValueError) as exc:
        ap.exit(1, f"{TAG} {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

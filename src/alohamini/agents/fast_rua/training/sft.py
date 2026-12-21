"""Validate teacher episodes and launch the upstream export, index and full SFT jobs."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from alohamini.agents.fast_rua import upstream_entry


def _scene_field(metrics, key, path):
    # Color sorting reports scene metadata directly. Tangram nests it under layout.
    layout = metrics.get("layout") or {}
    if key in metrics and key in layout and metrics[key] != layout[key]:
        raise ValueError(f"Conflicting teacher scene {key} in {path}")
    return layout.get(key, metrics.get(key))


def _check_episodes(sources):
    """Reject scripts and incompatible model interfaces before invoking the SFT exporter."""
    reference = None
    seeds = set()
    task_configs = {}
    for source in sources:
        for path in source.rglob("result.json"):
            if not path.with_name("transcript.json").is_file():
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            agent, bench = record.get("agent"), record.get("bench")
            if agent in ("ora", "neso"):
                raise ValueError(f"Cannot export {agent} structured actions as Fast-RUA: {path}")
            if agent == "program" or record.get("expert") or record.get("program"):
                raise ValueError(f"Platform scripts are not Fast-RUA teacher episodes: {path}")
            if bench not in ("host", "embodichain"):
                continue
            if not record.get("success") or record.get("infrastructure_valid") is False:
                continue
            protocol = tuple(
                record.get(key) for key in ("harness_revision", "prompt_sha256", "segmentation")
            )
            if agent != "fast_rua" or not all(protocol):
                raise ValueError(f"Missing Fast-RUA harness or prompt identity: {path}")
            if bench == "embodichain":
                task = record["task"]
                key = (task, record["seed"])
                if key in seeds:
                    raise ValueError(f"Duplicate teacher task and seed {key} in {path}")
                seeds.add(key)
                metrics = record.get("metrics") or {}
                recipe = _scene_field(metrics, "recipe", path)
                environment = _scene_field(metrics, "environment", path)
                cameras = record.get("cameras")
                if not isinstance(cameras, dict) or "head" not in cameras:
                    raise ValueError(f"Expected a cameras mapping with a head view in {path}")
                previous, prior_recipe, prior_environment, prior_cameras = task_configs.setdefault(
                    task, (path, recipe, environment, cameras)
                )
                if recipe != prior_recipe:
                    raise ValueError(
                        f"Different teacher scene recipes for {task}: "
                        f"{prior_recipe!r} ({previous}), {recipe!r} ({path})"
                    )
                if environment != prior_environment:
                    raise ValueError(
                        f"Different teacher scene environments for {task}: "
                        f"{prior_environment!r} ({previous}), {environment!r} ({path})"
                    )
                if cameras != prior_cameras:
                    raise ValueError(
                        f"Different teacher cameras for {task}: "
                        f"{prior_cameras!r} ({previous}), {cameras!r} ({path})"
                    )
            contract = record.get("action_contract")
            if not isinstance(contract, dict):
                raise ValueError(f"Expected an action_contract mapping in {path}")
            if reference is None:
                reference = (path, bench, contract, protocol)
                continue
            previous, prior_bench, prior_contract, prior_protocol = reference
            if bench != prior_bench:
                raise ValueError(
                    f"Different Fast-RUA benches: {prior_bench} ({previous}), {bench} ({path})"
                )
            if protocol != prior_protocol:
                raise ValueError(
                    f"Different Fast-RUA harness, prompt or segmentation in {previous} and {path}"
                )
            if contract != prior_contract:
                raise ValueError(
                    f"Different Fast-RUA action_contract values in {previous} ({prior_contract}) "
                    f"and {path} ({contract})"
                )


def export_episodes(args, root, python, out, env):
    if not 0 < args.val_ratio < 1:
        raise ValueError("--val-ratio must be between 0 and 1")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use an empty export directory: {out}")
    script = upstream_entry(root, "sft_export")
    cmd = [str(python), str(script), "--seed", str(args.seed), "--val-ratio", str(args.val_ratio)]
    sources = []
    for source in args.episodes_dir:
        source = source.expanduser().resolve()
        if not source.is_dir():
            raise FileNotFoundError(f"Episode directory missing: {source}")
        if any(source.is_relative_to(other) or other.is_relative_to(source) for other in sources):
            raise ValueError(
                "Overlapping episode directories could duplicate train/validation data"
            )
        sources.append(source)
        cmd += ["--episodes-dir", str(source)]
    _check_episodes(sources)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish both splits together, never leaving an old index beside new rows.
    with TemporaryDirectory(dir=out.parent) as temp:
        dataset = Path(temp) / "dataset"
        cmd += ["--output-dir", str(dataset)]
        status = subprocess.run(cmd, cwd=root, env=env, check=False).returncode
        if status:
            return status
        if any((dataset / name).stat().st_size == 0 for name in ("train.jsonl", "val.jsonl")):
            raise ValueError(
                "SFT requires nonempty splits. Check successful episodes and --val-ratio"
            )
        dataset.replace(out)
    return 0


def index_decisions(args, root, python, out, env):
    upstream_entry(root, "sft_index")
    if args.max_length <= 0:
        raise ValueError("--max-length must be positive")
    cmd = [
        str(python),
        "-m",
        "sft.action_index",
        "--data-dir",
        str(out),
        "--model",
        str(args.model.expanduser().resolve()),
        "--max-length",
        str(args.max_length),
    ]
    return subprocess.run(cmd, cwd=root, env=env, check=False).returncode


def launch_sft(args, root, python, out, env):
    env.update(
        MODEL_PATH=str(args.model.expanduser().resolve()),
        DATA_DIR=str(args.dataset.expanduser().resolve()),
        OUTPUT_DIR=str(out),
        PYTHON_BIN=str(python),
    )
    if args.teacher:
        env["TEACHER_DATA"] = str(args.teacher.expanduser().resolve())
    if args.config:
        env["CONFIG"] = str(args.config.expanduser().resolve())
    if args.size == "27B":
        cmd = ["bash", str(upstream_entry(root, "sft"))]
        if args.reference_processor:
            cmd += ["--reference-processor", str(args.reference_processor.expanduser().resolve())]
    else:
        cmd = ["bash", str(upstream_entry(root, "sft_small")), args.size]
        if args.reference_processor:
            env["REFERENCE_PROCESSOR"] = str(args.reference_processor.expanduser().resolve())
    if args.check_data:
        cmd.append("--check-data")
    return subprocess.run(cmd, cwd=root, env=env, check=False).returncode

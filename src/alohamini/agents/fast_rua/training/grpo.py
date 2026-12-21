"""EmbodiChain inputs for Fast-RUA's online GRPO launcher."""

import json
import os
import re
import subprocess
from itertools import pairwise

from alohamini.agents.fast_rua import MAX_TURNS, upstream_entry
from alohamini.datasets.experience.storage import atomic_json

ENV_CLASS = f"{__package__}.embodichain.EmbodiChainEnv"


def _seeds(spec):
    for part in spec.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not match:
            raise ValueError("Expected comma-separated seeds or inclusive ranges such as 0-99,105")
        first, last = int(match[1]), int(match[2] or match[1])
        if not first <= last < 2**32:
            raise ValueError(f"Invalid EmbodiChain seed range: {part}")
        yield first, last


def _save(path, config):
    # The upstream launcher resumes from RUN/ckpt. Keep its episode definitions stable.
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError(
                f"EmbodiChain configuration changed. Choose a new --output_dir: {path}"
            )
    else:
        atomic_json(path, config)
    return str(path)


def prepare_embodichain(args, root, out, env):
    """Write EpisodeDataset products and the single RuaHarnessTool configuration."""
    tasks = args.tasks or ["reach", "push", "color-sort"]
    if len(tasks) != len(set(tasks)):
        raise ValueError("Duplicate EmbodiChain tasks")
    train = args.train_seeds if args.train_seeds is not None else "0-99"
    val = args.val_seeds if args.val_seeds is not None else "100-109"
    spans = sorted([*_seeds(train), *_seeds(val)])
    if any(end >= start for (_, end), (start, _) in pairwise(spans)):
        raise ValueError("Training and validation seeds must be unique and disjoint")

    # Fast-RUA refills only whole groups. A smaller session cap would stall the sampler.
    group = int(env.setdefault("N", "8"))
    servers = args.server_n if args.server_n is not None else group
    if group < 2 or servers < group:
        raise ValueError("GRPO requires --server-n >= N >= 2")
    config = {
        "type": "native",
        "native_xml": True,
        "env_class": ENV_CLASS,
        "log_dir": "${oc.env:FAST_RUA_LOG_DIR}",
        "server_n": servers,
        "max_turns": MAX_TURNS,
        "budget_s": 1800,
        "sim_python": str(args.sim_python.expanduser().absolute()),
        "sim_gpu": args.sim_gpu,
        "asset_dir": str(args.asset_dir.expanduser().resolve()) if args.asset_dir else None,
        "harness_root": str(root / "harness"),
        "sam3_url": env.get("RUA_HARNESS_SAM3_URL", ""),
    }
    tool = {"class_name": "fast_rua.envs.rua_harness.tool.RuaHarnessTool", "config": config}
    folder = out / "embodichain"
    folder.mkdir(parents=True, exist_ok=True)
    for key, filename, spec in (
        ("EPISODES", "train.json", train),
        ("VAL_EPISODES", "val.json", val),
    ):
        product = {
            "env_class": ENV_CLASS,
            "data_source": "task",
            "env": {"task": tasks, "seed": spec},
        }
        env[key] = _save(folder / filename, product)
    env["TOOL_CONFIG"] = _save(folder / "tools.yaml", {"tools": [tool]})
    env["EXTRA_MODULES"] = "fast_rua.envs.rua_harness.tool_parser"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root / "src"), env.get("PYTHONPATH")]))
    # Defaults from rl/configs/libero_qwen27b.yaml, with the simulator's largest RGB frame.
    env.setdefault("GPU", "b200")
    env.setdefault("TRAINER_NNODES", "2")
    env.setdefault("ROLLOUT_NNODES", "3")
    env.setdefault("MAX_PROMPT", "16384")
    env.update(IMAGE_WIDTH="640", IMAGE_HEIGHT="480")
    return [
        "actor_rollout_ref.rollout.agent.default_agent_loop=rua_harness_native",
        "actor_rollout_ref.rollout.multi_turn.format=rua_harness_native",
        "actor_rollout_ref.rollout.standalone_gpu_memory_utilization=0.80",
        "~data.apply_chat_template_kwargs.reasoning_effort",
        "++data.apply_chat_template_kwargs.enable_thinking=false",
        "trainer.v1.sampler.initial_state_sampling.enable=true",
        "trainer.v1.sampler.initial_state_sampling.skip_probability=0.8",
        "trainer.v1.sampler.initial_state_sampling.recovery_groups=1",
        "trainer.v1.sampler.initial_state_sampling.recovery_min_failures=2",
    ]


def launch_grpo(args, root, python, out, env):
    """Let the upstream launcher own Ray, checkpoints and optimizer state."""
    if args.dry_run:
        launcher = upstream_entry(root, "grpo_launcher")
        if 'if [ "${DRY_RUN:-0}" = 1 ]' not in launcher.read_text(encoding="utf-8"):
            raise ValueError("Fast-RUA launcher lacks the expected DRY_RUN guard")
        env["DRY_RUN"] = "1"
    env.update(
        MODEL=str(args.model.expanduser().resolve()),
        RUN=str(out),
        WORK_DIR=str(args.work_dir.expanduser().resolve()),
        RUA_HARNESS_PYTHON=str(python),
        YAML_PYTHON=str(python),
    )
    if args.gpu:
        env["GPU"] = args.gpu
    if args.sam3_url:
        env["RUA_HARNESS_SAM3_URL"] = args.sam3_url
    if args.bench == "embodichain":
        entry = upstream_entry(root, "grpo_launcher")
        cmd = ["bash", str(entry), *prepare_embodichain(args, root, out, env)]
    else:
        entry = upstream_entry(root, "grpo")
        if args.config:
            env["CONFIG"] = str(args.config.expanduser().resolve())
            env.pop("RUA_HARNESS_BENCH", None)
        else:
            env.pop("CONFIG", None)
            env["RUA_HARNESS_BENCH"] = args.bench or "libero"
        cmd = ["bash", str(entry)]
    return subprocess.run(cmd, cwd=root, env=env, check=False).returncode

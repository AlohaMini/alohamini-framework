"""Train or resume the chunk critic on scored v3 episodes."""

import argparse
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import torch

from alohamini.datasets.experience.storage import RunLock
from alohamini.learning.stages import read_stage_weights, save_stage_checkpoint
from alohamini.learning.training_state import restore_rng
from alohamini.rl.trainer import RLTrainer

from .algorithm import ChunkCritic, QPlanningLearner
from .configuration import QFunctionConfig, coordinate_system
from .replay import QReplay


def main(argv=None):
    parser = argparse.ArgumentParser(prog="alohamini train qplanning")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("Q-Planning critic training currently uses one process")
    c = QFunctionConfig(**cfg["critic"])
    seed = cfg.get("seed", 42)
    torch.manual_seed(seed)
    replay = QReplay(
        cfg["dataset"],
        c,
        episodes=cfg.get("episodes"),
        allow_unannotated=cfg.get("allow_unannotated", False),
        seed=seed,
        successful_demonstrations=cfg.get("successful_demonstrations", False),
    )
    stats = replay.data.statistics(keys=["action"])["action"]
    model = ChunkCritic(c, stats["mean"], stats["std"]).to(cfg.get("device", "cuda"))
    learner = QPlanningLearner(
        model, lr=cfg.get("lr", 3e-4), backbone_lr=cfg.get("backbone_lr", 9e-5)
    )
    warmup = cfg.get("warmup_steps", 2000)
    decay = cfg.get("decay_steps", 40000)
    floor = cfg.get("min_lr", 1e-6)
    if not 0 <= warmup < decay or not 0 <= floor <= min(
        g["lr"] for g in learner.optimizer.param_groups
    ):
        raise ValueError("Invalid critic warmup, decay duration or minimum learning rate")

    def factor(step, lr):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / (decay - warmup))
        return floor / lr + (1 - floor / lr) * 0.5 * (1 + math.cos(math.pi * progress))

    from functools import partial

    schedule = torch.optim.lr_scheduler.LambdaLR(
        learner.optimizer, [partial(factor, lr=g["lr"]) for g in learner.optimizer.param_groups]
    )
    manifest = dict(
        format="qplanning-v1",
        critic=asdict(c),
        actions=replay.data.info["features"]["action"],
        fps=replay.data.info["fps"],
        coordinates=coordinate_system(replay.data.info),
        table_sha256=replay.data.table_sha256,
    )
    root = Path(cfg["output_dir"]).expanduser()
    with RunLock(root / "qplanning.lock"):
        start = 0
        if args.resume:
            path = (root / "checkpoints/last").resolve(strict=True)
            old, _ = read_stage_weights(path / "pretrained_model")
            previous = json.loads((path / "pretrained_model/train_config.json").read_text())
            if any(old.get(k) != v for k, v in manifest.items()) or any(
                previous.get(k) != cfg.get(k)
                for k in set(previous) | set(cfg)
                if k not in {"steps", "save_freq", "log_freq", "device"}
            ):
                raise ValueError("Q-function dataset coordinates or architecture changed")
            model.load_state_dict(old["model"])
            saved = torch.load(
                path / "training_state/state.pt", weights_only=True, map_location="cpu"
            )
            start = saved["step"]
            learner.target.load_state_dict(saved["target"])
            learner.optimizer.load_state_dict(saved["optimizer"])
            replay.sampler.set_rng_state(saved["sampler"])
            restore_rng(saved["rng"])
            schedule.load_state_dict(saved["scheduler"])
        elif (root / "checkpoints").exists():
            raise FileExistsError("Specify --resume or use a fresh output directory")

        def save(step, _):
            save_stage_checkpoint(
                root,
                step,
                {"model": model},
                manifest,
                cfg,
                training=dict(
                    target=learner.target.state_dict(),
                    optimizer=learner.optimizer.state_dict(),
                    sampler=replay.sampler.get_rng_state(),
                    scheduler=schedule.state_dict(),
                ),
            )

        def report(step, metrics):
            schedule.step()
            if step % cfg.get("log_freq", 50) == 0 or step == cfg.get("steps", 40000):
                print(json.dumps(dict(step=step, **metrics)), flush=True)

        RLTrainer(learner, replay, batch_size=cfg.get("batch_size", 48)).fit(
            cfg.get("steps", 40000),
            start_step=start,
            save_checkpoint=save,
            save_freq=cfg.get("save_freq", 1000),
            on_step=report,
        )
    return 0

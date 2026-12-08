"""Online DreamerV3 on Gymnasium vector observations and continuous actions."""

import argparse
import json
import os
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import torch

from alohamini.datasets.experience.storage import RunLock
from alohamini.learning.stages import read_stage_weights, save_stage_checkpoint
from alohamini.learning.training_state import restore_rng
from alohamini.rl.online import ContinuousEnvironment
from alohamini.rl.trainer import RLTrainer

from .algorithm import DreamerLearner
from .model import DreamerConfig, WorldAgent
from .replay import SequenceReplay


def main(argv=None, *, evaluate=False):
    import gymnasium as gym

    parser = argparse.ArgumentParser(
        prog=f"alohamini {'evaluate' if evaluate else 'train'} dreamerv3"
    )
    parser.add_argument("--env", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    if evaluate:
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--episodes", type=int, default=1)
    else:
        parser.add_argument("--output_dir", type=Path, required=True)
        parser.add_argument("--config", type=Path, help="JSON network and imagination settings")
        parser.add_argument("--steps", type=int, default=100000)
        parser.add_argument("--warmup", type=int, default=1024)
        parser.add_argument("--capacity", type=int, default=100000)
        parser.add_argument("--sequence_length", type=int, default=64)
        parser.add_argument("--batch_size", type=int, default=16)
        parser.add_argument("--save_freq", type=int, default=5000)
        parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if int(os.environ.get("WORLD_SIZE", 1)) != 1 or args.seed < 0:
        raise ValueError("DreamerV3 requires a single learner and a nonnegative seed")
    torch.manual_seed(args.seed)
    with closing(gym.make(args.env)) as raw:
        env = ContinuousEnvironment(raw)
        if evaluate:
            if args.episodes < 1:
                raise ValueError("episodes must be positive")
            state, _ = read_stage_weights(args.checkpoint)
            if (
                state.get("format") != "dreamerv3-vector-v1"
                or state["environment"] != env.contract
                or state["env"] != args.env
            ):
                raise ValueError("Checkpoint and environment differ")
            model = WorldAgent(
                env.contract["observations"], len(env.low), DreamerConfig(**state["network"])
            ).to(args.device)
            model.load_state_dict(state["agent"])
            model.eval()
            for ep in range(args.episodes):
                obs = env.reset(args.seed + ep)
                carry = None
                score = 0.0
                while True:
                    carry, action = act(model, obs, carry, greedy=True)
                    trans = env.step(action)
                    carry = carry[0], trans["action"]
                    score += float(trans["reward"])
                    if trans["terminated"] or trans["truncated"]:
                        break
                    obs = trans["next_state"]
                print(json.dumps(dict(episode=ep, episode_return=score)), flush=True)
            return 0
        if (
            min(args.steps, args.batch_size, args.save_freq, args.sequence_length) < 1
            or args.warmup < 0
        ):
            raise ValueError("Invalid training steps, batch size, warmup or save interval")
        c = DreamerConfig(**(json.loads(args.config.read_text()) if args.config else {}))
        model = WorldAgent(env.contract["observations"], len(env.low), c).to(args.device)
        learner = DreamerLearner(model)
        replay = SequenceReplay(args.capacity, args.sequence_length, args.seed)
        trainer = RLTrainer(learner, replay, batch_size=args.batch_size)
        manifest = dict(
            format="dreamerv3-vector-v1", env=args.env, environment=env.contract, network=asdict(c)
        )
        cfg = {k: v for k, v in vars(args).items() if k not in {"config", "output_dir", "resume"}}
        root = args.output_dir.expanduser()
        with RunLock(root / "dreamerv3.lock"):
            start = 0
            if args.resume:
                path = (root / "checkpoints/last").resolve(strict=True)
                state, _ = read_stage_weights(path / "pretrained_model")
                old = json.loads((path / "pretrained_model/train_config.json").read_text())
                if any(state[k] != v for k, v in manifest.items()) or any(
                    cfg[k] != v for k, v in old.items() if k not in {"steps", "save_freq", "device"}
                ):
                    raise ValueError("Resume requires the same network, replay and environment")
                model.load_state_dict(state["agent"])
                saved = torch.load(
                    path / "training_state/state.pt", map_location="cpu", weights_only=True
                )
                learner.slow.load_state_dict(saved["slow"])
                learner.optimizer.load_state_dict(saved["optimizer"])
                replay.load_state_dict(saved["replay"])
                restore_rng(saved["rng"])
                start = saved["step"]
            elif (root / "checkpoints").exists():
                raise FileExistsError("Use --resume or a new output directory")
            if start >= args.steps:
                raise ValueError("steps must exceed the saved step")
            replay.new_episode()
            obs = env.reset(args.seed + start)
            carry = None
            for step in range(start + 1, args.steps + 1):
                carry, proposal = act(model, obs, carry)
                trans = env.step(env.random_action() if step <= args.warmup else proposal)
                replay.add(dict(state=obs, **trans))
                carry = carry[0], trans["action"]
                metrics = {}
                if step >= args.warmup and replay.starts:
                    metrics = trainer.update_once(step=step)
                if step % 100 == 0 or step == args.steps:
                    print(json.dumps(dict(step=step, **metrics)), flush=True)
                if step % args.save_freq == 0 or step == args.steps:
                    save_stage_checkpoint(
                        root,
                        step,
                        {"agent": model},
                        manifest,
                        cfg,
                        training=dict(
                            slow=learner.slow.state_dict(),
                            optimizer=learner.optimizer.state_dict(),
                            replay=replay.state_dict(),
                        ),
                    )
                if trans["terminated"] or trans["truncated"]:
                    obs = env.reset(args.seed + step)
                    carry = None
                else:
                    obs = trans["next_state"]
    return 0


@torch.no_grad()
def act(model, obs, carry, greedy=False):
    x = torch.as_tensor(obs, device=model.buckets.device)[None]
    if carry is None:
        state, prev = model.initial(x), x.new_zeros(1, model.actions)
    else:
        state, prev = carry
        prev = torch.as_tensor(prev, device=x.device).reshape(1, -1)
    state, _ = model.observe(state, prev, x, greedy)
    dist, mode = model.policy(torch.cat(state, -1))
    action = (mode if greedy else dist.sample())[0].cpu().numpy()
    return (state, action), action

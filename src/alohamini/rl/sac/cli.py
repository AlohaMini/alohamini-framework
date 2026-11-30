"""Online SAC training and deterministic evaluation on a Gymnasium environment."""

import argparse
import json
import math
import os
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from alohamini.datasets.experience.storage import RunLock
from alohamini.learning.precision import tf32_context
from alohamini.learning.stages import read_stage_weights, save_stage_checkpoint
from alohamini.learning.training_state import restore_rng
from alohamini.policies.gaussian_actor.model import GaussianActor
from alohamini.rl.online import ContinuousEnvironment, TransitionReplay, train_online
from alohamini.rl.sac.algorithm import SoftActorCritic

FORMAT = "alohamini-sac-v1"


def _gym():
    try:
        import gymnasium
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install the online-rl extra: pip install -e '.[online-rl]'") from exc
    return gymnasium


def _actor(env, hidden, device):
    return GaussianActor(env.contract["observations"], len(env.low), hidden).to(device)


def _train(env, args):
    if (
        min(
            args.steps,
            args.batch_size,
            args.capacity,
            args.hidden,
            args.save_freq,
            args.updates_per_step,
        )
        < 1
    ):
        raise ValueError(
            "Steps, batch size, replay capacity, hidden width and frequencies must be positive"
        )
    if args.seed < 0 or args.warmup < 0 or args.batch_size > args.capacity:
        raise ValueError("Invalid seed, warmup or batch size for replay")
    if not (0 <= args.gamma <= 1 and 0 < args.tau <= 1 and math.isfinite(args.lr) and args.lr > 0):
        raise ValueError("Invalid SAC learning rate, discount or target smoothing")
    if args.target_entropy is not None and not math.isfinite(args.target_entropy):
        raise ValueError("target_entropy must be finite")
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("Online SAC uses one actor and learner in a single process")
    root = args.output_dir.expanduser().resolve()
    config = {k: v for k, v in vars(args).items() if k not in ("output_dir", "resume")}
    config.update(preset="sac-applications-state-v1", gymnasium_version=_gym().__version__)
    torch.manual_seed(args.seed)
    actor = _actor(env, args.hidden, args.device)
    learner = SoftActorCritic(
        actor,
        env.contract["observations"],
        len(env.low),
        hidden=args.hidden,
        gamma=args.gamma,
        tau=args.tau,
        lr=args.lr,
        target_entropy=args.target_entropy,
    )
    replay = TransitionReplay(args.capacity, args.seed)
    start = 0
    with RunLock(root / "sac.lock"), tf32_context(args.tf32):
        last = root / "checkpoints/last"
        if args.resume:
            path = last.resolve(strict=True)
            old = json.loads((path / "pretrained_model/train_config.json").read_text())
            manifest, _ = read_stage_weights(path / "pretrained_model")
            if (
                manifest["format"] != FORMAT
                or env.contract != manifest["environment"]
                or any(
                    old.get(k) != v for k, v in config.items() if k not in ("steps", "save_freq")
                )
            ):
                raise ValueError(
                    "Resume requires the same environment, network and learning settings"
                )
            saved = torch.load(
                path / "training_state/state.pt", map_location="cpu", weights_only=True
            )
            start = saved["step"]
            if args.steps <= start:
                raise ValueError("Set --steps above the last completed environment step")
            actor.load_state_dict(manifest["actor"])
            learner.critics.load_state_dict(saved["critic"])
            learner.targets.load_state_dict(saved["targets"])
            with torch.no_grad():
                learner.log_alpha.copy_(saved["log_alpha"])
            for k, optim in learner.optimizers.items():
                optim.load_state_dict(saved["optimizers"][k])
            replay.load_state_dict(saved["replay"])
            restore_rng(saved["rng"])
        elif (root / "checkpoints").exists():
            raise FileExistsError(f"Use a fresh output directory or --resume: {root}")

        @torch.no_grad()
        def select(state):
            action, _ = actor.sample(torch.from_numpy(state).to(args.device))
            return action.cpu().numpy()

        def on_step(step, metrics):
            if step == args.steps or step % 100 == 0 or "episode_return" in metrics:
                print(json.dumps(dict(env_step=step, replay=len(replay), **metrics)), flush=True)
            if step == args.steps or step % args.save_freq == 0:
                save_stage_checkpoint(
                    root,
                    step,
                    {"actor": actor},
                    dict(format=FORMAT, environment=env.contract),
                    config,
                    training=dict(
                        critic=learner.critics.state_dict(),
                        targets=learner.targets.state_dict(),
                        log_alpha=learner.log_alpha.detach(),
                        optimizers={k: o.state_dict() for k, o in learner.optimizers.items()},
                        replay=replay.state_dict(),
                    ),
                )

        train_online(
            env,
            select,
            learner,
            replay,
            start=start,
            steps=args.steps,
            seed=args.seed,
            batch_size=args.batch_size,
            warmup=args.warmup,
            updates_per_step=args.updates_per_step,
            on_step=on_step,
        )


def main(argv, *, evaluate=False):
    parser = argparse.ArgumentParser(
        prog="alohamini evaluate sac" if evaluate else "alohamini train sac"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    if evaluate:
        parser.add_argument("--policy.path", dest="checkpoint", required=True, type=Path)
        parser.add_argument("--episodes", type=int, default=5)
        args = parser.parse_args(argv)
        if args.episodes < 1 or args.seed < 0:
            parser.error("episodes must be positive and seed nonnegative")
        directory = args.checkpoint.expanduser()
        saved, _ = read_stage_weights(directory)
        if saved.get("format") != FORMAT:
            raise ValueError("Expected a SAC actor checkpoint")
        config = json.loads((directory / "train_config.json").read_text())
        with (
            closing(_gym().make(config["env"])) as gym_env,
            torch.inference_mode(),
            tf32_context(config.get("tf32", True)),
        ):
            env = ContinuousEnvironment(gym_env)
            if env.contract != saved["environment"]:
                raise ValueError("Environment spaces differ from the saved policy")
            actor = _actor(env, config["hidden"], args.device).eval()
            actor.load_state_dict(saved["actor"])
            returns = []
            for episode in range(args.episodes):
                state = env.reset(args.seed + episode)
                total = 0.0
                while True:
                    action = actor(torch.from_numpy(state).to(args.device)).cpu().numpy()
                    transition = env.step(action)
                    total += float(transition["reward"])
                    if transition["terminated"] or transition["truncated"]:
                        break
                    state = transition["next_state"]
                returns.append(total)
            print(json.dumps(dict(returns=returns, mean_return=float(np.mean(returns)))))
    else:
        parser.add_argument(
            "--env", required=True, help="Registered Gymnasium state-vector environment ID"
        )
        parser.add_argument("--output_dir", type=Path, required=True)
        parser.add_argument("--steps", type=int, default=1_000_000, help="Total environment steps")
        parser.add_argument("--batch_size", type=int, default=256)
        parser.add_argument("--capacity", type=int, default=1_000_000)
        parser.add_argument(
            "--warmup", type=int, default=1000, help="Initial uniformly random actions"
        )
        parser.add_argument("--updates_per_step", type=int, default=1)
        parser.add_argument("--hidden", type=int, default=256)
        parser.add_argument("--lr", type=float, default=3e-4)
        parser.add_argument("--gamma", type=float, default=0.99)
        parser.add_argument("--tau", type=float, default=0.005)
        parser.add_argument(
            "--target_entropy", type=float, help="Default: negative action dimension"
        )
        parser.add_argument("--save_freq", type=int, default=50000)
        parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument("--resume", action="store_true")
        args = parser.parse_args(argv)
        with closing(_gym().make(args.env)) as gym_env:
            _train(ContinuousEnvironment(gym_env), args)
    return 0

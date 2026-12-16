# Online SAC

Activate `alohamini` and install the optional Gymnasium interface from the repository root.

```bash
python -m pip install -e '.[online-rl]'
alohamini train sac --env Pendulum-v1 --steps 30000 --output_dir runs/sac
alohamini evaluate sac --policy.path runs/sac/checkpoint --episodes 10
alohamini train sac --env Pendulum-v1 --steps 60000 --output_dir runs/sac --resume
```

Use a registered single Gymnasium environment with floating-point vector observations, finite continuous action bounds and an episode end condition. The environment supplies rewards. An intervention wrapper must report the executed action in environment units in `info["executed_action"]`. Collect and learn in one process. Evaluation uses the deterministic actor.

| Training option | Default | Meaning |
|---|---|---|
| `--steps`, `--warmup` | 1,000,000 / 1,000 | Total interactions / first interactions using random actions |
| `--capacity`, `--batch_size` | 1,000,000 / 256 | Replay transitions / transitions per update |
| `--updates_per_step`, `--hidden` | 1 / 256 | Updates per environment step / width of each of two hidden layers |
| `--lr`, `--gamma`, `--tau` | 0.0003 / 0.99 / 0.005 | Adam learning rate, reward discount, target critic update fraction |
| `--target_entropy` | Negative action dimension | Entropy target in normalized action coordinates |
| `--save_freq`, `--device`, `--seed` | 50,000 / cpu / 42 | Checkpoint interval in interactions, model device, random seed |

Training uses FP32 parameters. Use `--no-tf32` for full FP32 matmuls on CUDA.

Each checkpoint includes actor weights, critics and target critics, temperature, optimizer states, replay and RNG states. Resume with the same environment and learning settings and a larger total step count. The environment starts a fresh episode at resume. The current interface supports state-vector simulation. Robot cameras, Host commands and distributed actor/learner transport require separate adapters.

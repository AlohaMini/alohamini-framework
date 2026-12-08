# DreamerV3

Install `alohamini-platform[online-rl]`. Select a Gymnasium environment with floating-point vector observations and bounded continuous actions.

```bash
alohamini train dreamerv3 --env Pendulum-v1 --device cuda --output_dir "$RUN" \
  --steps 100000 --sequence_length 64 --batch_size 16
alohamini evaluate dreamerv3 --env Pendulum-v1 --device cuda --checkpoint "$RUN/checkpoint" --episodes 5
```

Pass `--resume` with the same environment, network and replay settings to continue from the last saved update. The environment starts a fresh episode. Replay preserves executed actions and both episode-end flags. Only termination suppresses value bootstrapping.

Optional `--config network.json` fields include `hidden`, `deter`, `stoch`, `classes`, `groups`, `imagination`, `horizon`, `lam` and `lr`. This implementation supports a single environment and learner; checkpoints use the platform PyTorch format.

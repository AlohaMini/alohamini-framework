# INTACT

Train the single-task Direct policy with one RGB camera and recorded actions.

```bash
alohamini train --policy.type=intact --dataset.root=/data/task --cameras='["forward"]' --output_dir=/data/runs/intact
alohamini evaluate --policy.path=/data/runs/intact/checkpoint --host HOST --goal-images '{"forward":"goal.png"}'
```

The default uses eight images spaced five action rows apart, one epoch, batch 256 and BF16. Episodes need at least 36 rows. Direct predicts 25 action rows and executes five before replanning. Live evaluation requires a Host reporting applied targets for every selected action coordinate. Use recorded action coordinates. Supply a goal for offline evaluation as well.

Import an official single-task E1 `weights_epoch_1.pt` via `--policy.path` when the action dimension and architecture match. The published PushT weights use two action coordinates.

Enable SADL encoder regularization with `--policy.sadl_weight=0.01` (default `0`). Its statistics use each forward pass across training ranks.

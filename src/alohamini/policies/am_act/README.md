# AM-ACT

[Policy index](../../../../docs/training.md#policy-selection) · [Installation](../../../../docs/install.md#3-optional-extensions) · [Data and inputs](../../../../docs/training.md#3-select-data-and-inputs) · [Saving and resuming](../../../../docs/training.md#5-saving-and-resuming)

Run commands from the repository root. Examples reserve episode 1 for validation; for single-episode data, omit `--dataset.eval_episodes` and `--eval_steps`.

See [ACT: Camera identity embeddings](../act/README.md#camera-identity-embeddings) for shared settings and existing-model migration.

```bash
python -m alohamini.learning.train \
  --dataset.root="$HOME/Alohamini_workspace/datasets/task_demo_vision" \
  --dataset.eval_episodes='[1]' \
  --policy.type=am_act --policy.device=cuda --policy.chunk_size=100 \
  --output_dir="$HOME/Alohamini_workspace/runs/am_act_vision_01" \
  --steps=100000 --batch_size=2 --save_freq=10000 --log_freq=100 \
  --eval_steps=1000 --background
```

State-containing data is also supported. For velocity/current experiments, use data retaining feedback and add `--state=joint_velocity,joint_current`.
New AM-ACT runs detect keyboard speeds separately for each unfixed base axis in the training actions.
Each detected speed adds both directions alongside stop. One, two or three speeds give 3, 5 or 7 classes.

| Field | Recognized speeds | Unit |
| --- | --- | --- |
| `x.vel`, `y.vel` | 0.15, 0.20, 0.25 | m/s |
| `theta.vel` | 45, 60, 75 | deg/s |

Other targets map to the nearest class. An axis with no recognized speed uses level 1 and stop.
For continuous velocities, use `--policy.base_classification=false`.

Select weighting with `--policy.discrete_action_weighting=none|inverse_frequency|sqrt_inverse_frequency`
and adjust its cap with `--policy.discrete_action_max_weight_ratio`.

Common options:

| Option | Purpose |
| --- | --- |
| `--policy.base_classification=false` | Disable default base classification for new training and use continuous regression |
| `--policy.discrete_action_mask_absent_classes=true` | Mask classes absent from training data; disabled by default |
| `--policy.discrete_action_values='[[-0.15,0,0.15]]'` | Custom class values; also requires `discrete_action_dims` |

Check custom dimensions against `action.names`. Explicit class values override speed detection.
Inference, resume and fine-tuning keep the checkpoint's class centers. Fine-tuning with
`--policy.path=<OLD_CHECKPOINT>` updates counts and masks for those centers. Start a new run from scratch to learn additional speeds.
Changed data cannot use `--resume=true`. With `action_loss_groups`, include every continuous dimension requiring regression.

## Conditional CVAE

Default AM-ACT uses an action posterior with optional robot state, a standard Gaussian prior and
`z=0` at inference. The [conditional example](../../../../examples/learning/am_act_cvae.json)
uses vision only. It predicts **100 steps** and queues the first **10 steps** per prediction.

```bash
python -m alohamini.learning.train \
  --config=examples/learning/am_act_cvae.json \
  --dataset.root="$HOME/Alohamini_workspace/datasets/task_demo_vision" \
  --dataset.eval_episodes='[1]' --eval_steps=1000 --background
```

The example uses ResNet-18 with four attention queries, an image-and-action posterior and an
image-conditioned Gaussian prior. Both encoders have four layers and the action decoder has seven.
The KL weight ramps to 1 over 5,000 optimizer updates. RGB images use ImageNet normalization.
Actions use training statistics and return to recorded units at inference. Language is unused.

| Configuration | Values |
| --- | --- |
| `posterior_condition` | `image_action` / `action` |
| `prior_type` | `conditional_gaussian` / `standard_normal` |
| `latent_visual_pooling` | `multi_query_attention` / `gap` |
| `latent_inference_mode` | `sample` / `mean` / `zero` |
| `latent_refresh_mode` | `phase` / `chunk` |

With `sample` and `phase`, the first prediction samples `z` from the images. Later predictions reuse
`z` with fresh images. Call `policy.refresh_latent()` at each task phase boundary and `policy.reset()`
at episode start. Both clear the latent, policy action queue and temporal ensemble. There is no
automatic phase detection. Use `chunk` to resample each prediction. The `mean` and `zero` modes
ignore the phase cache.

### Train with prior-mean supervision

This new run adds a second reconstruction from the image prior mean and uses that mean at inference.
The weight of 0.25 is an example. For a baseline, use a separate output directory and set the weight to 0.

```bash
python -m alohamini.learning.train \
  --config=examples/learning/am_act_cvae.json \
  --dataset.root="$HOME/Alohamini_workspace/datasets/task_demo_vision" \
  --dataset.eval_episodes='[1]' --eval_steps=1000 \
  --policy.latent_inference_mode=mean --policy.prior_reconstruction_weight=0.25 \
  --policy.latent_diagnostics=true \
  --output_dir="$HOME/Alohamini_workspace/runs/am_act_prior_mean_01" --background
```

All four options require `use_vae=true`. Their defaults preserve existing checkpoint behavior.

| Option | Default | Effect |
| --- | --- | --- |
| `--policy.prior_reconstruction_weight` | `0` | A positive weight adds the same masked L1 and optional classification loss at the prior mean. Requires `conditional_gaussian`. |
| `--policy.latent_fixed_prior_std` | `false` | Fix the conditional prior standard deviation at 1 while learning its mean. Requires `conditional_gaussian`. |
| `--policy.latent_free_bits` | `0` | Set a nonnegative KL floor in nats per sample and latent dimension before summing dimensions and averaging samples. |
| `--policy.latent_diagnostics` | `false` | Compare prior and posterior means on validation batches. Adds validation compute only. |

In `metrics.jsonl`, `loss_prior_reconstruction_weighted` includes the auxiliary weight.
`loss_kl` is raw KL. `loss_kl_weighted` includes the floor and current warmup weight.
With 32 dimensions and a floor of 0.05, the minimum penalty before weighting is 1.6 nats.
Below the floor the KL gradient is zero, so raw KL can still approach zero.

In `validation-metrics.jsonl`, `prior_mean_l1` and `posterior_mean_l1` use the same normalized
continuous actions, masks and group weights. Only the posterior sees demonstrated actions.
`latent_eval_kl` reports raw KL averaged over samples. These diagnostics leave validation loss
unchanged. Validation applies the configured inference mode independently to each sample.
Evaluate phase caching separately in sequential rollouts.

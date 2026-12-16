# SmolVLA

[Policy index](../../../../docs/training.md#policy-selection) · [Installation](../../../../docs/install.md#3-optional-extensions) · [Data and inputs](../../../../docs/training.md#3-select-data-and-inputs) · [Saving and resuming](../../../../docs/training.md#5-saving-and-resuming)

Run commands from the repository root. Example episode 1 is reserved for validation; for a single episode, omit `--dataset.eval_episodes` and `--eval_steps`.

Prepare base weights plus VLM configuration and tokenizer files:

```bash
hf download lerobot/smolvla_base --local-dir "$HOME/Alohamini_workspace/pretrained/smolvla_base"
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --include '*.json' '*.jinja' '*.model' '*.txt' \
  --local-dir "$HOME/Alohamini_workspace/pretrained/smolvlm_assets"

python -m alohamini.learning.train \
  --policy.type=smolvla --policy.device=cuda \
  --policy.path="$HOME/Alohamini_workspace/pretrained/smolvla_base" \
  --policy.vlm_model_name="$HOME/Alohamini_workspace/pretrained/smolvlm_assets" \
  --dataset.root="$HOME/Alohamini_workspace/datasets/task_demo_ready" \
  --dataset.eval_episodes='[1]' \
  --output_dir="$HOME/Alohamini_workspace/runs/smolvla_01" \
  --batch_size=2 --policy.compile_model=false \
  --save_freq=10000 --log_freq=100 --background
```

Automatic preset `smolvla-realworld-alohamini-v1`: position state, task text, aspect-preserving padding to 512×512,
50-step action chunks, 10 flow-matching sampling steps, frozen VLM, BF16, AdamW, and warmup/cosine.
Training defaults to 200000 steps; provenance and overrides are saved in `paper_preset` and training configuration.
Checkpoints include tokenizer/backbone configuration. Vision-only input, PEFT, and ACT temporal ensembling are unsupported.

## CoMP demonstration selection

Use a trained native SmolVLA checkpoint. Set `CKPT` to its `pretrained_model` directory and `DATA` to the dataset root. The example fits the posterior on episodes 0–2, scores 3–6, and reserves episode 7 for validation.

```bash
alohamini dataset select fit --policy.path="$CKPT" --dataset.root="$DATA" \
  --dataset.episodes='[0,1,2]' --frames=30000 --device=cuda --output=posterior.safetensors
alohamini dataset select score --policy.path="$CKPT" --dataset.root="$DATA" \
  --dataset.episodes='[3,4,5,6]' --posterior=posterior.safetensors --budget=2 \
  --method=comp_ukf --device=cuda --output=selected.json
alohamini train --policy.path="$CKPT" --dataset.root="$DATA" --dataset.selection=selected.json \
  --dataset.replay_episodes='[0,1,2]' --dataset.eval_episodes='[7]' --eval_steps=1000 \
  --normalization=checkpoint --batch_size=32 --steps=8000 --optimizer.lr=5e-5 \
  --scheduler.type=warmup_cosine --scheduler.warmup_steps=200 \
  --scheduler.decay_steps=8000 --scheduler.decay_lr=5e-6 \
  --run_name=smolvla_comp
```

`fit` samples up to the requested number of frames across the original training episodes. The default augmented head adds pooled camera, language and state features. Use `--head=plain` for the action expert features alone. `score` uses the first frame of each candidate, the checkpoint's Euler grid and the covariance of the summed normalized actions. Use `--method=comp_ekf` for the Jacobian estimator or lower `--batch-size` to evaluate fewer sigma points or Jacobian rows at once. Keep the fit, candidate and replay pools separate from validation.

`--dataset.replay_episodes` draws equal numbers of training windows from the selected and original pools across global batches. Both lists use episode IDs from the training dataset root. Omit replay to train exclusively on selected episodes. Reuse the scores for a different budget or an equal-budget random control:

```bash
alohamini dataset select sample --scores=selected.json --budget=2 \
  --strategy=uniform --seed=0 --output=random.json
```

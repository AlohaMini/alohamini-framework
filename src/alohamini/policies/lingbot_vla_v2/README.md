# LingBot-VLA 2.0

[Policy index](../../../../docs/training.md#policy-selection) · [Installation](../../../../docs/install.md#3-optional-extensions) · [Data and inputs](../../../../docs/training.md#3-select-data-and-inputs) · [Saving and resuming](../../../../docs/training.md#5-saving-and-resuming)

Run commands from the repository root. Example episode 1 is reserved for validation; for a single episode, omit `--dataset.eval_episodes` and `--eval_steps`.

Use `lingbot_vla_v2` with a local base containing official LeRobot-format `config.json` and `model.safetensors`,
plus Qwen configuration, tokenizer, and image-processing assets. The teacher directory contains `moge/model.pt`, `depth/model.pt`,
`dino_video/teacher_step_10000.pth`, and `dino_video/config.yaml`.

```bash
alohamini train --policy.type=lingbot_vla_v2 \
  --policy.path="$HOME/Alohamini_workspace/pretrained/lingbot_vla_v2_base" \
  --policy.teacher_root="$HOME/Alohamini_workspace/pretrained/lingbot_vla_v2_teachers" \
  --dataset.root="$HOME/Alohamini_workspace/datasets/task_demo_ready" \
  --batch_size=1 --gradient_accumulation_steps=8 \
  --distributed_backend=fsdp2 --num_processes=4 \
  --output_dir="$HOME/Alohamini_workspace/runs/lingbot_01" --background
```

The policy uses the full 18-dimensional state, 55 semantic state/action slots, and task text.
Images follow the order of the base checkpoint's visual inputs. The standard base maps
`forward`, `wrist_left` and `wrist_right` to the main, left-wrist and right-wrist slots.
Available matching cameras are selected automatically. To select a subset, use
`--cameras='["forward","wrist_right"]'`; the left-wrist slot is then masked.
For other camera names, select the physical views and map them to checkpoint slots, for example
`--cameras='["chest","gripper"]' --policy.camera_mapping='{"camera_top":"chest","camera_wrist_left":"gripper"}'`.
The first slot supplies current and future frames for teacher supervision and must have a real source when distillation is enabled.
Checkpoints save the slot order and mapping for inference. Older native checkpoints retain their recorded view order and count.
Joint actions are relative to the current observation; grippers and base velocities remain absolute. Training mean/std is computed after action conversion.
The lift holds current height by default; explicit `--policy.lift_mode=reserved` uses platform extension slots for lift-action training.
Training uses future frames for teacher losses; inference reads only current frames and needs no teacher weights.
The optimizer uses platform AdamW with MoE expert learning-rate multipliers. Muon and RTC execution are not yet supported.
Adjust GPU count and batch size for model memory requirements.

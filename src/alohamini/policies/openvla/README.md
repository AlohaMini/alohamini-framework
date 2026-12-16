# OpenVLA

[Training](../../../../docs/training.md#policy-selection) · [Base weights](https://huggingface.co/openvla/openvla-7b)

Install `.[openvla]` and download the original 7B model and tokenizer to the PC.

```bash
base="$HOME/Alohamini_workspace/pretrained/openvla-7b"
hf download openvla/openvla-7b --revision 47a0ec7fc4ec123775a391911046cf33cf9ed83f \
  --include '*.json' '*.model' '*.safetensors' --local-dir "$base"

alohamini train --policy.type=openvla --policy.path="$base" \
  --dataset.root="$HOME/Alohamini_workspace/datasets/task_demo_ready" \
  --cameras='["forward"]' --batch_size=1 --gradient_accumulation_steps=16 \
  --output_dir="$HOME/Alohamini_workspace/runs/openvla_01" --background
```

Select one RGB camera and provide a nonempty task instruction per sample. The policy predicts one action vector per image and instruction. Its coordinates and units follow the selected dataset action fields. The network does not consume proprioception. Fine-tune on your robot before deployment.

LoRA is the default (rank 32, alpha 16). Set `--policy.finetuning_mode=full` for full fine-tuning or `--policy.gradient_checkpointing=true` to trade computation for activation memory. Native checkpoints bundle the tokenizer, normalization statistics, and model weights including any LoRA parameters.

For an OXE-format dataset, set `--policy.openx_action_order` to the seven **actual field names in dataset order** for delta XYZ (m), delta roll/pitch/yaw (rad), and absolute gripper [0,1]. This uses the original full-vocabulary decoding and leaves the gripper unscaled. For recorded robot actions the default fits all selected coordinates on training episodes and restricts decoding to action IDs.

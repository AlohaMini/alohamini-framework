# DPC-WAM

Install the [DINOv3 backbone code](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751) into the training environment. Download [checkpoint-660000](https://huggingface.co/kdwon/DPC/tree/main/wam_660k/checkpoint-660000) and `google/umt5-xxl` locally. DPC code is licensed for noncommercial use.

```bash
python -m alohamini.policies.dpc_wam.language --encoder /models/umt5-xxl --task "pick up the block" --output /models/dpc-language --device cuda
alohamini train --policy.type=dpc_wam --policy.path=/models/checkpoint-660000 --policy.assets_path=/models/dpc-language --dataset.root=/data/task --cameras='["forward","wrist_left","wrist_right"]' --output_dir=/runs/dpc
```

Repeat `--task` for every deployment or training instruction. The language cache is bundled in platform checkpoints. Supply dataset kinematics for TCP conversion. Each training window requires 65 rows, including its final camera observation. Inference predicts 32 actions from the current observation and executes 16 before replanning.

Default view slots are `primary=forward`, `wrist=wrist_left`, `aux=wrist_right`. Set `--policy.camera_layout='{"primary":"chest","wrist":"wrist_right"}'` for an explicitly selected pair. Omitted secondary views use black frames. Arm actions are relative to the window's anchor pose, grippers are absolute, and rotations use the first two matrix columns. The mobile adapter uses action slots 68–71 for base velocity and lift. Fine-tuning uses in-window skip targets and unit rotation gain.

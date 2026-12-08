# JAM (joint embedding)

Use a local LIBERO Small release for two ordered RGB views (external, wrist), or RoboTwin Base for three (head, left wrist, right wrist). Each episode needs an instruction.

```bash
BASE=~/Alohamini_workspace/pretrained/jam-small
hf download Mengmouxu/JAM-LIBERO-Small --revision 4f010e9ddb90f8f21d98bc25672b813e46c214ec --local-dir "$BASE"
alohamini train --policy.type jam --policy.path "$BASE" --dataset.root "$DATASET" \
  --cameras '["forward","wrist_left"]' --output_dir "$RUN"
```

The default trains on the dataset's named action coordinates and fits limits on the training split. The action head and action-conditioning projection start fresh. The release supplies the image history, sampling stride and action horizon. Inference needs the same cameras and a task.

For the original benchmark head, set `--policy.action_protocol libero` or `robotwin` and supply `--policy.action_order` matching the recorded columns. RoboTwin also needs `--policy.pose_state_order` and the matching observed state. Each arm uses world XYZ, a wxyz quaternion and gripper opening. The pose head consumes the preceding issued command. Use local sequential inference for this protocol.

# Q-Planning

Train a chunk critic on scored v3 episodes with executed actions, `next.reward`, `next.done` and optional `next.truncated`. For curated successful demonstrations without recorded rewards, set `successful_demonstrations: true` in the JSON configuration. This assigns a reward of one to the final executed transition.

```json
{
  "dataset": "/data/scored_v3",
  "output_dir": "/data/runs/qplanning",
  "episodes": [0, 1, 2],
  "device": "cuda",
  "steps": 40000,
  "critic": {
    "dino_model_name": "/data/pretrained/dinov2-large",
    "text_encoder_model": "/data/pretrained/t5-v1_1-base",
    "camera_keys": ["observation.images.forward", "observation.images.wrist_right"],
    "h": 32
  }
}
```

```bash
alohamini train qplanning --config critic.json
alohamini evaluate --host "$HOST" --robot_model alohamini2pro --task "$TASK" --policy.path "$FASTWAM_CHECKPOINT" \
  --qplanner.path /data/runs/qplanning/checkpoint --policy.n_action_steps 10
```

Prepare local facebook/dinov2-large and google/t5-v1_1-base encoder/tokenizer directories before training. The critic trains on one device. Use `--resume` to continue. Evaluation and scored collection can attach the trained critic to FastWAM; camera fields, recorded action coordinates, FPS and chunk length must match. The planner scores 64 candidate chunks sampled with three denoising steps and averages the top 16 using their softmax weights. This path uses recorded action coordinates and requires the critic's local backbone directories.

Use `--qplanner.count`, `--qplanner.elites`, `--qplanner.temperature` and `--qplanner.denoise_steps` to override planning at collection or evaluation.

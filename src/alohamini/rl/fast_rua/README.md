# Fast-RUA

Install the [official Fast-RUA environments](https://github.com/roboterax/Fast-RUA/tree/172d879753d07ed73526185e2f9de4a3bc79bb11) in a dedicated simulation environment. Use a local checkout at that revision. Serve the simulation checkpoint via the Fast-RUA gateway and start SAM3. For an authenticated gateway, set `FAST_RUA_API_KEY`. The harness executes generated Python in the selected simulator.

```bash
alohamini evaluate fast_rua --source /opt/Fast-RUA --python /env/harness/bin/python --sim-python /env/robolab/bin/python --bench robolab --task BananaInBowlTask --seed 0 --model fast-rua-qwen27b --api-base http://127.0.0.1:48710/v1 --sam3-url http://127.0.0.1:18300
alohamini train fast_rua --source /opt/Fast-RUA --python /env/sft/bin/python --output_dir /runs/rua-sft sft --model /models/Qwen3.8-27B --dataset /data/rua-action --check-data
alohamini train fast_rua --source /opt/Fast-RUA --python /env/harness/bin/python --output_dir /runs/rua-rl grpo --model /models/Fast-RUA-27B-SFT --work-dir /data/rua-work
```

For 27B SFT, provide the action-conversation JSONL dataset and remove `--check-data` to train. Add `--teacher DIR` for VQA co-training. GRPO uses the author's LIBERO rollout workers and verl environment. Checkpoints and episode results use Fast-RUA formats. Evaluation supports LIBERO, RoboCasa, RoboTwin and RoboLab. AlohaMini Host motion is outside this simulator interface.

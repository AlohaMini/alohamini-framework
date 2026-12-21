# Fast-RUA training and evaluation

Use the [pinned checkout and dependencies](../../../../docs/install.md#robot-agents). Pass `--source PATH` before the training stage to select an existing checkout. For EmbodiChain and Host inference, use [`alohamini agent run`](../../../../docs/agents.md).

In the [official environments](https://github.com/roboterax/Fast-RUA/blob/ff50c03655fc18ed111396f810a199d93b56a0b9/docs/getting_started/installation.md), use the harness interpreter for benchmarks and GRPO and the SFT interpreter for full language model training.

## Official benchmarks

Start the [model gateway and SAM3](https://github.com/roboterax/Fast-RUA/blob/ff50c03655fc18ed111396f810a199d93b56a0b9/examples/eval/README.md). Set `FAST_RUA_API_KEY` for an authenticated gateway. The harness runs generated Python in the selected simulator.

```bash
alohamini evaluate fast_rua --python /env/harness/bin/python \
  --bench libero --task libero_goal_t0 --seed 0 --sim-python /env/libero/bin/python \
  --model fast-rua-qwen27b --api-base http://127.0.0.1:48710/v1 \
  --sam3-url http://127.0.0.1:18300 --output_dir /runs/rua-eval
```

Use `--bench libero|robocasa|robotwin|robolab` with the matching simulator interpreter. LIBERO also accepts `--profile libero_robotiq`. RoboTwin uses RGB by default. The last JSON line reports the episode directory. Exit code 0 requires a successful episode in `result.json`. An unsuccessful or invalid episode returns 2. Launcher errors retain their exit code.

## Supervised fine-tuning

Export at least two successful episodes recorded by [`alohamini agent run`](../../../../docs/agents.md#episode-records) or RuaHarness. Use a new dataset directory. Repeat `--episodes-dir` for separate episode roots.

For AlohaMini, use Fast-RUA model episodes with the same backend, `action_contract`, harness revision, system prompt and segmentation mode. Keep camera mappings consistent within each task. In simulation, keep the scene recipe and environment version fixed and vary the seed per task. Exclude `--expert`, `--program`, ORA, Neso and records missing the required fields.

```bash
alohamini train fast_rua --python /env/sft/bin/python \
  --output_dir /data/rua-action export --episodes-dir /runs/agents --val-ratio 0.1 --seed 42

alohamini train fast_rua --python /env/sft/bin/python \
  --output_dir /data/rua-action index --model /models/Qwen3.5-4B

alohamini train fast_rua --python /env/sft/bin/python \
  --output_dir /runs/rua-sft sft --size 4B --model /models/Qwen3.5-4B \
  --dataset /data/rua-action --check-data
```

Export splits by episode and skips failed Python calls. `index` checks every training decision and writes `train.index.jsonl` once. Match the training processor and `--max-length` (default 139264). `--check-data` samples both splits without loading model weights. Remove it to train.

Use `--size 4B|9B` for Qwen3.5 or `--size 27B` (default) for Qwen3.8. Optional arguments include `--config FILE` for an upstream YAML recipe, `--reference-processor DIR` for a shared processor, and `--teacher DIR` for VQA co-training.

### Single-GPU LoRA

Follow the [single-GPU example](../../../../docs/agents.md#fast-rua-training-and-evaluation) to record episodes, export the dataset and build the index. Use the same `--max-length` for indexing and training. To override the training settings, run the final stage with a fresh adapter directory.

```bash
w=~/Alohamini_workspace
alohamini train fast_rua --output_dir "$w/runs/fast_rua/actions-lora" lora \
  --model 4B --dataset "$w/datasets/fast_rua_actions" --steps 100 --grad-accum 8 \
  --lr 1e-4 --rank 16 --alpha 32 --max-length 16384
```

Each microbatch contains one decision. Only the final Python call is supervised. The base model stays frozen. LoRA updates the language model's full and linear attention projections. Overlong decisions raise an error.

Validation runs at the last step and optionally every `--eval-steps N` updates. The output contains `metrics.jsonl`, `summary.json`, `adapter_config.json` and `adapter.safetensors`. Pass this directory to `agent run --lora` with the same base and processor. Omit `--load-in-4bit`.

## Online GRPO

Use the upstream Ray cluster, patched verl and a 27B checkpoint. `--dry-run` prints the launch command. Remove it to train. Use a new output directory for each run. Reusing a run resumes from `ckpt/`.

```bash
alohamini train fast_rua --python /env/harness/bin/python \
  --output_dir /runs/rua-rl grpo --model /models/Fast-RUA-27B-SFT --work-dir /data/rua-work \
  --bench libero --dry-run
```

Choose `--bench libero|libero_robotiq` or supply an upstream `--config FILE`. Set `--gpu b200|h100|gb300` to select a hardware preset.

### EmbodiChain

GRPO uses the same six-section prompt, robot API and tool responses as Fast-RUA inference with `head`, `left_wrist` and `right_wrist`. Set `--sam3-url` to enable `robot.find` and `robot.measure`.

Activate the [PC environment](../../../../docs/install.md#1-pc) for simulation and install AlohaMini in the verl environment. Provide the same paths on all nodes. Advertise Ray resource `embodichain` on simulator nodes and reserve a separate rendering GPU with `--sim-gpu` or per-node `ALOHAMINI_EMBODICHAIN_GPU`.

```bash
alohamini train fast_rua --python /env/harness/bin/python \
  --output_dir /runs/rua-ec grpo --model /models/Fast-RUA-27B-SFT --work-dir /data/rua-work \
  --bench embodichain --sim-python "$CONDA_PREFIX/bin/python" --sim-gpu 0 \
  --tasks reach push color-sort --train-seeds 0-99 --val-seeds 100-109 --server-n 8 --dry-run
```

Use `--tasks tangram` for the three-piece board and `--asset-dir` for custom assets. The launcher writes task and tool configurations under `embodichain/`. Seed ranges are inclusive and must be disjoint. Set `--server-n` between the GRPO group size (`N`, default 8) and available simulator slots. Set `TRAINER_NNODES`, `ROLLOUT_NNODES` and `BATCH` to override the upstream defaults of 2 trainer nodes, 3 rollout nodes and 128 groups per step.

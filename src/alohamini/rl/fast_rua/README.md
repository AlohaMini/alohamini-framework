# Fast-RUA

Install the [official environments](https://github.com/roboterax/Fast-RUA/blob/ff50c03655fc18ed111396f810a199d93b56a0b9/docs/getting_started/installation.md) at revision `ff50c03`. The [agent setup](../../../../docs/install.md#robot-agents) provides the default checkout. Use `--source PATH` to select another checkout. Use the harness interpreter for evaluation and GRPO, and the SFT interpreter for data checks and fine-tuning.

## Simulation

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

For AlohaMini, use Fast-RUA episodes from one backend with identical `action_contract` values. Keep legacy episodes without this field separate. ORA and Neso actions cannot be exported as Python decisions.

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

## Online GRPO

Use the upstream Ray cluster, patched verl and a 27B checkpoint. `--dry-run` prints the launch command. Remove it to train. Use a new output directory for each run. Reusing a run resumes from `ckpt/`.

```bash
alohamini train fast_rua --python /env/harness/bin/python \
  --output_dir /runs/rua-rl grpo --model /models/Fast-RUA-27B-SFT --work-dir /data/rua-work \
  --bench libero --dry-run
```

Choose `--bench libero|libero_robotiq` or supply an upstream `--config FILE`. Set `--gpu b200|h100|gb300` to select a hardware preset.

### EmbodiChain

Activate the [PC environment](../../../../docs/install.md#1-pc) for simulation and install AlohaMini in the verl environment. Provide the same paths on all nodes. Advertise Ray resource `embodichain` on simulator nodes and reserve a separate rendering GPU with `--sim-gpu` or per-node `ALOHAMINI_EMBODICHAIN_GPU`.

```bash
alohamini train fast_rua --python /env/harness/bin/python \
  --output_dir /runs/rua-ec grpo --model /models/Fast-RUA-27B-SFT --work-dir /data/rua-work \
  --bench embodichain --sim-python "$CONDA_PREFIX/bin/python" --sim-gpu 0 \
  --tasks reach push color-sort --train-seeds 0-99 --val-seeds 100-109 --server-n 8 --dry-run
```

The launcher writes task and tool configurations under `embodichain/`. Seed ranges are inclusive and must be disjoint. Set `--server-n` between the GRPO group size (`N`, default 8) and available simulator slots. Use `--asset-dir` for custom assets and `--sam3-url` for SAM3. Set `TRAINER_NNODES`, `ROLLOUT_NNODES` and `BATCH` to override the upstream defaults of 2 trainer nodes, 3 rollout nodes and 128 groups per step.

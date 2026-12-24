# Fast-RUA inference, training, and evaluation

Use the [pinned checkout and dependencies](../../../../docs/install.md#robot-agents). Pass `--source PATH` before training or evaluation stages to select an existing checkout. For the model-agnostic MCP server, direct Python `Backend`/`RobotTools`, safety contract, SAM3, and episode scoring, see [Robot agents](../../../../docs/agents.md) ([简体中文](../../../../docs/zh-CN/agents.md)).

## Requirements and defaults

Both local and gateway Fast-RUA runs require [RuaHarness](../../../../docs/install.md#robot-agents).

- **Coordinate translation**: native AlohaMini interfaces use REP-103 `base_link` (`world` in EmbodiChain; +X forward, +Y left, +Z up). `fast_rua` translates internally to its pretrained frame (+X right, +Y forward, +Z up).
- **Control point**: TCP on Host and EmbodiChain `reach`; finger-pad midpoint on other EmbodiChain tasks.
- **Simulation defaults**: `alohamini agent run` defaults to `--backend embodichain --agent fast_rua` at 30 Hz (`reach` / `push`: 2400 steps, `color-sort`: 4800 steps, `tangram`: 7200 steps) with `head`, `left_wrist`, and `right_wrist` RGB-D views (`--camera head` for single view; pass `--viewer` to display the simulator window).
- **Generation defaults**: `--max-turns 40`, up to 8192 tokens per turn; `--temperature` / `--top-p` default to `1.0 / 0.95` on EmbodiChain and `0.35 / 0.9` on Host (`--temperature 0` for greedy decoding).

## Local inference

`--local-model` accepts a local checkpoint directory or a preset name under `~/Alohamini_workspace/pretrained/`:

| `--local-model` | Checkpoint directory | Type |
|---|---|---|
| `4B`, `9B`, `27B` | `Fast-RUA-4B-SFT`, `Fast-RUA-9B-SFT`, `Fast-RUA-27B-SFT` | Supervised fine-tuning |
| `27B-RL` | `Fast-RUA-27B-RL` | Reinforcement learning |
| `27B-Real` | `Fast-RUA-27B-Real` | Real-robot tasks |

Full variant names such as `9B-SFT` also work; use `./9B` for a local directory named `9B`.

Start [SAM3](../../../../docs/agents.md#start-sam3) when using `robot.find`:

```bash
# EmbodiChain simulation
alohamini agent run --task reach --seed 7 --local-model 4B \
  --sam3-url http://127.0.0.1:18300

# Physical Host
alohamini agent run --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --allow-motion --task tabletop --local-model 27B-Real \
  --instruction "Pick up the blue block."
```

For `tangram`, [prepare the printed parts](../../../../docs/simulation.md) first and run with `--task tangram --seed 100 --viewer`.

- `--lora PATH`: load a trained LoRA adapter (incompatible with `--load-in-4bit`; match training cameras and tools).
- `--load-in-4bit` / `--vision-on-cpu`: reduce GPU memory use. For CPU model inference, omit both and pass `--device cpu` (EmbodiChain rendering still requires CUDA).
- `--model-python PATH`: specify a separate Python environment for model loading.

## Model gateway

Replace `--local-model` with `--api-base` and `--model` for any OpenAI-compatible Chat Completions gateway supporting image input and tool calling (set `ALOHAMINI_AGENT_API_KEY` when required; add `--no-chat-template-kwargs` if the server rejects `chat_template_kwargs`):

```bash
alohamini agent run --task reach \
  --agent fast_rua --api-base http://127.0.0.1:48710/v1 --model MODEL \
  --sam3-url http://127.0.0.1:18300
```

## Official benchmarks

In the [official environments](https://github.com/roboterax/Fast-RUA/blob/ff50c03655fc18ed111396f810a199d93b56a0b9/docs/getting_started/installation.md), use the harness interpreter for benchmarks and GRPO and the SFT interpreter for full language model training.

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

Collect at least two successful episodes under `--output-dir ~/Alohamini_workspace/runs/agents/teacher` with distinct seeds (reserving seed 1000 for evaluation), then export, index, train LoRA (BF16 CUDA GPU + local 4B model), and evaluate:

```bash
w=~/Alohamini_workspace
data="$w/datasets/fast_rua_actions"
adapter="$w/runs/fast_rua/actions-lora"
alohamini train fast_rua --output_dir "$data" export --episodes-dir "$w/runs/agents/teacher"
alohamini train fast_rua --output_dir "$data" index --model 4B --max-length 16384
alohamini train fast_rua --output_dir "$adapter" lora \
  --model 4B --dataset "$data" --steps 100 --grad-accum 8 \
  --lr 1e-4 --rank 16 --alpha 32 --max-length 16384
alohamini agent run --task reach --seed 1000 --local-model 4B --lora "$adapter" \
  --sam3-url http://127.0.0.1:18300
```

Use the same `--max-length` for indexing and training. To override training settings, run the final stage with a fresh adapter directory. Each microbatch contains one decision; only the final Python call is supervised. The base model stays frozen while LoRA updates the language model's full and linear attention projections. Overlong decisions raise an error.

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

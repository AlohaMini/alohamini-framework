# Robot agents

**English** | [简体中文](zh-CN/agents.md)

[Install the agent dependencies](install.md#robot-agents) and activate `alohamini` on the PC. The defaults are Fast-RUA, EmbodiChain and one episode.

| Mode | Options | Agents |
|---|---|---|
| Custom script | `--program` | EmbodiChain or Host, no model or API required |
| Built-in demonstrations | `--expert` | EmbodiChain, no model or API required |
| Local inference | `--local-model` | Fast-RUA, no API required |
| Model gateway | `--api-base` and `--model` | Fast-RUA, ORA, Neso |

## EmbodiChain simulation

Fast-RUA counts control steps at 30 Hz. Episode limits are 2400 steps for `reach` and `push`, 4800 for `color-sort` and 7200 for `tangram`.

Fast-RUA models use three RGB-D views by default, `head`, `left_wrist` and `right_wrist`. Specify `--camera head` for a single view. Scripts, demonstrations, ORA and Neso default to `head` only. Select wrist views with `--camera left_wrist` or `--camera right_wrist`. The head view is always included.

### Built-in demonstrations

`--expert` supports the three tasks below without a model or API. [Prepare the printed parts](simulation.md) for colour sorting. Run one command and close the viewer when the episode ends.

```bash
alohamini agent run --task reach --expert --seed 42 --viewer
alohamini agent run --task push --expert --seed 42 --viewer
alohamini agent run --task color-sort --expert --seed 42 --viewer
```

### Grasping tools for scripts (`--program` only)

- `robot.measure(target).protrusion` gives the `center` and `width_m` of a round protrusion in metres. It returns `None` when RGB-D observations are insufficient.
- `robot.goto(arm, xyz)` targets the TCP by default. With `grasp_width_m=w`, `xyz` targets the midpoint between the finger pads for widths of 0.012–0.060 m. Use `dry_run=True` to preview a move and check for a `reachable_alternative` if needed.
- Close with `robot.gripper(arm, "close", grasp_width_m=w)`. Wait for the jaws to settle and confirm `robot.state()[arm].holding` is `True` before carrying with `robot.goto(..., require_holding=True)`.

### Batch demonstrations

Omit `--viewer` to run headlessly. `--episodes` counts attempts on consecutive seeds starting at `--seed`. The final line reports the number of successful episodes.

```bash
alohamini agent run --task reach --expert --seed 42 --episodes 10 \
  --output-dir ~/Alohamini_workspace/runs/agents/reach
```

## Fast-RUA settings

Both local and gateway inference require [RuaHarness](install.md#robot-agents).

| Backend | `robot.goto` target | `--temperature` | `--top-p` |
|---|---|---|---|
| EmbodiChain | TCP for `reach`, finger pad midpoint for other tasks | 1.0 | 0.95 |
| Host | TCP | 0.35 | 0.9 |

The dual-arm API uses X right, Y forward and Z up. Positions are in metres and angles in degrees. The default is `--max-turns 40` with up to 8192 generated tokens per reply. Use `--temperature 0` for greedy decoding.

`robot.find` requires [SAM3](#start-sam3). `robot.measure` also requires calibrated RGB-D depth. Without `--sam3-url`, use `robot.look()` to inspect images.

### Start SAM3

After [installation and download](install.md#sam3-segmentation-service-optional), run the service in the SAM3 environment. It listens on localhost only. Press Ctrl+C to stop it.

```bash
alohamini perception sam3
```

In another terminal, activate `alohamini` and add `--sam3-url http://127.0.0.1:18300` to `agent run`. For a remote service, keep `ssh -N -L 18300:127.0.0.1:18300 USER@SERVER` running on the PC.

## Local Fast-RUA inference

`--local-model` accepts a local checkpoint directory or a preset. Presets use the [downloaded weights](install.md#robot-agents) in the workspace's `pretrained/` directory.

| `--local-model` | Checkpoint directory | Model |
|---|---|---|
| `4B`, `9B`, `27B` | `Fast-RUA-4B-SFT`, `Fast-RUA-9B-SFT`, `Fast-RUA-27B-SFT` | Supervised fine-tuning |
| `27B-RL` | `Fast-RUA-27B-RL` | Reinforcement learning |
| `27B-Real` | `Fast-RUA-27B-Real` | Real-robot tasks |

Full variant names such as `9B-SFT` also work. Use `./9B` for a local directory named `9B`. Selecting `27B-Real` does not change the backend or enable robot motion.

[Start SAM3](#start-sam3), then use the 4B model to hover the right TCP 7 cm above the centre of the blue block’s top face.

```bash
alohamini agent run --task reach --seed 7 --local-model 4B \
  --sam3-url http://127.0.0.1:18300
```

To use a [trained adapter](#fast-rua-training-and-evaluation), add `--lora PATH`, omit `--load-in-4bit` and match the training cameras and tools.

The model uses the launching interpreter by default. Set `--model-python` only for a separate model environment. To reduce GPU memory use, enable `--load-in-4bit` and move the vision encoder to the CPU with `--vision-on-cpu`. For CPU inference, omit both flags and add `--device cpu`. EmbodiChain still needs CUDA to render RGB.

### Zero-shot tangram inference

[Prepare the printed parts](simulation.md) and [start SAM3](#start-sam3) before running this example.

```bash
alohamini agent run --task tangram --seed 100 --local-model 4B \
  --sam3-url http://127.0.0.1:18300 --viewer
```

## Model gateway

The gateway must support images and tool calls through OpenAI-compatible Chat Completions. Set `ALOHAMINI_AGENT_API_KEY` for authentication. The gateway receives instructions, images and robot state.

[Start SAM3](#start-sam3) and replace `MODEL` with the served model name. If the gateway rejects `chat_template_kwargs`, add `--no-chat-template-kwargs` to let the server control thinking mode.

```bash
alohamini agent run --task reach \
  --agent fast_rua --api-base http://127.0.0.1:48710/v1 --model MODEL \
  --sam3-url http://127.0.0.1:18300
```

| `--agent` | Available actions |
|---|---|
| `fast_rua` | Call `python` or `finish` once per turn using the [dual-arm API](#fast-rua-settings). |
| `ora` | Observe, query pose, translate, control grippers, return home, wait and finish. Uses AlohaMini TCP poses and xyzw quaternions. No ORA motion planner. |
| `neso` | Observe the scene, move either arm in absolute or relative coordinates and control grippers. Uses fixed-axis XYZ degrees and world-frame increments. No Codex or MCP server required. |

## Native Host

[Start the Raspberry Pi Host](alohamini.md#4-start-the-raspberry-pi-host) with `forward` enabled. Replace `PI_IP` and the model with your settings. Run this example from the repository root to read state and images in read-only mode.

```bash
alohamini agent run --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --task inspect --program examples/agents/observe.py
```

Repeat `--camera ROLE=NAME` for additional views enabled on the Host. Include a `head` mapping. For read-only Fast-RUA inspection, replace `--program examples/agents/observe.py` with `--local-model 4B --instruction "Describe the scene."`.

### Camera calibration and policy calls

Add `--calibration calibration.yaml` for 3D location tools. Use Host camera names and paths relative to the YAML file. RGB projection needs a known plane height or corresponding pixels from two calibrated cameras. For `forward_d435i`, enable Host RGB-D streaming and specify only `extrinsics` for that camera.

```yaml
robot_model: alohamini2pro
cameras:
  forward:
    intrinsics: intrinsics/forward.yaml
    extrinsics: extrinsics/forward.yaml
```

`--allow-motion` enables arm control only. Complete Host reference calibration and supply measured `table_z_m`, `workspace_min_m` and `workspace_max_m` at the top of the YAML file. The last two fields are XYZ bounds in `base_link`, in metres. Both arms must stay within bounds. The controller checks joint and TCP limits and provides no collision planning. Returning home preserves gripper openings.

Only scripts, ORA and Neso support `--skills skills.json`. In a Host control session, a script can call `robot.run_policy("pick")`. Checkpoint paths are relative to the JSON file. Execution uses the checkpoint FPS and checks calibration. This example allows one call per episode.

```json
{"pick":{"path":"checkpoints/pick","task":"Pick the blue block","duration_s":3,"max_calls":1}}
```

## Monocular depth

[Install Metric3D v2](install.md#metric3d-v2) and start the service on the PC.

```bash
alohamini perception depth --model metric3d
```

Only scripts, ORA and Neso support `--metric3d-url http://127.0.0.1:18644` in simulation or a read-only Host session. Calibrate each Host camera used for estimates. Scripts can request a 3D position by pixel or target.

```python
robot.estimate_3d("head", xy=[160, 120])
robot.estimate_3d("head", target="blue")
```

Estimates carry `source="metric3d"` and `estimated=True`. Scale errors can be large. Use the results for inspection only. This option cannot be combined with `--allow-motion`. The `depth()`, `measure()` and `to_world()` tools never use estimated depth.

## Episode records

Episodes are saved under `~/Alohamini_workspace/runs/agents/` or `--output-dir`. The output field `record` points to the episode directory containing the transcript, images, sensor frames, tool calls, states and `result.json`.

Simulation scores each episode automatically. On Host, `finish(status="done", ...)` only ends the session. Operators can score a completed control episode once. Replace `EPISODE` with the episode directory and choose `success` or `failure`. Read-only episodes cannot be scored.

```bash
alohamini agent score EPISODE --outcome success
```

## Fast-RUA training and evaluation

For [single-GPU LoRA](../src/alohamini/agents/fast_rua/README.md#single-gpu-lora), use a BF16-capable CUDA GPU and the local 4B model. Run the [reach example](#local-fast-rua-inference) with `--output-dir ~/Alohamini_workspace/runs/agents/teacher` and distinct seeds until at least two episodes succeed. Reserve seed 1000 for evaluation.

```bash
w=~/Alohamini_workspace
data="$w/datasets/fast_rua_actions"
adapter="$w/runs/fast_rua/actions-lora"
alohamini train fast_rua --output_dir "$data" export --episodes-dir "$w/runs/agents/teacher"
alohamini train fast_rua --output_dir "$data" index --model 4B --max-length 16384
alohamini train fast_rua --output_dir "$adapter" lora --model 4B --dataset "$data"
alohamini agent run --task reach --seed 1000 --local-model 4B --lora "$adapter" \
  --sam3-url http://127.0.0.1:18300
```

Use `alohamini evaluate fast_rua` for [official benchmarks](../src/alohamini/agents/fast_rua/README.md#official-benchmarks). See [SFT](../src/alohamini/agents/fast_rua/README.md#supervised-fine-tuning) and [online GRPO](../src/alohamini/agents/fast_rua/README.md#online-grpo) for other training options.

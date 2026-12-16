# Robot agents

**English** | [简体中文](zh-CN/agents.md)

[Install the agent dependencies](install.md#robot-agents), activate `alohamini` on the PC and run from the repository root. The defaults are Fast-RUA, EmbodiChain and one episode.

| Mode | Options | Agents |
|---|---|---|
| Example script | `--program` | EmbodiChain or Host, no model or API required |
| Tangram demonstrations | `--expert` | EmbodiChain, no model or API required |
| Local inference | `--local-model` | Fast-RUA, no API required |
| Model gateway | `--api-base` and `--model` | Fast-RUA, ORA, Neso |

If your Fast-RUA checkout is elsewhere, add `--source PATH`.

## EmbodiChain simulation

### Scripted demos

`--program` runs a fixed script with simulated RGB and depth. No model or API is required. [Prepare the blocks and basket](simulation.md) before running `color-sort`.

```bash
alohamini agent run --task reach --program examples/agents/reach.py --seed 42 --viewer
alohamini agent run --task push --program examples/agents/push.py --seed 42 --viewer
alohamini agent run --task color-sort --program examples/agents/color_sort.py --seed 42 --viewer
```

Run one command at a time. Close the viewer after the episode, or omit `--viewer` to run headlessly.

### Tangram demonstrations

[Prepare the tangram assets](simulation.md). Use `--expert` to generate and replay demonstrations on consecutive seeds. `--episodes` counts attempts. The last line reports the number of successful replays.

```bash
alohamini agent run --task tangram --expert --seed 42 --episodes 10 \
  --output-dir ~/Alohamini_workspace/runs/agents/tangram
```

### Tangram inference

After [export and LoRA training](../src/alohamini/rl/fast_rua/README.md#single-gpu-lora), load the adapter with its original base. Omit `--lora` to evaluate the base alone.

```bash
alohamini agent run --task tangram --seed 100 --local-model 4B \
  --lora ~/Alohamini_workspace/runs/fast_rua/tangram-lora --viewer
```

## Local Fast-RUA inference

`--local-model` accepts a local checkpoint directory or a preset. Presets use the [downloaded weights](install.md#robot-agents) in the workspace's `pretrained/` directory.

| `--local-model` | Checkpoint directory | Model |
|---|---|---|
| `4B`, `9B`, `27B` | `Fast-RUA-4B-SFT`, `Fast-RUA-9B-SFT`, `Fast-RUA-27B-SFT` | Supervised fine-tuning |
| `27B-RL` | `Fast-RUA-27B-RL` | Reinforcement learning |
| `27B-Real` | `Fast-RUA-27B-Real` | Real-robot tasks |

Full variant names such as `9B-SFT` also work. Use `./9B` for a local directory named `9B`. Selecting `27B-Real` does not change the backend or enable robot motion.

Use the 4B model to move the right TCP 7 cm above the centre of the blue block's top face.

```bash
alohamini agent run --task reach --seed 7 \
  --local-model 4B \
  --load-in-4bit --vision-on-cpu --max-turns 5 \
  --instruction "Measure the blue block with robot.measure('blue'). Move the right TCP 7 cm above its top centre with pitch=0, yaw=-90, roll=180. Wait 8 ticks."
```

The model uses the launching interpreter by default. Set `--model-python` only for a separate model environment. To reduce GPU memory use, enable `--load-in-4bit` and move the vision encoder to the CPU with `--vision-on-cpu`. For CPU inference, omit both flags and add `--device cpu`. EmbodiChain still needs CUDA to render RGB.

## Model gateway

Replace `MODEL` with the served model name. The gateway must support images and tool calls through OpenAI-compatible Chat Completions. Set `ALOHAMINI_AGENT_API_KEY` if authentication is required. The gateway receives instructions, images and robot state.

```bash
alohamini agent run --task reach \
  --agent fast_rua --api-base http://127.0.0.1:48710/v1 --model MODEL
```

| `--agent` | Available actions |
|---|---|
| `fast_rua` | Run one Python cell or finish per turn. Select targets by colour, pixel or box. Add `--sam3-url URL` for [SAM3](https://github.com/roboterax/Fast-RUA/tree/ff50c03655fc18ed111396f810a199d93b56a0b9/examples/eval). |
| `ora` | Observe, query pose, translate, control grippers, return home, wait and finish. Uses AlohaMini TCP poses and xyzw quaternions. No ORA motion planner. |
| `neso` | Observe the scene, move either arm in absolute or relative coordinates and control grippers. Uses fixed-axis XYZ degrees and world-frame increments. No Codex or MCP server required. |

## Native Host

[Start the Raspberry Pi Host](alohamini.md#4-start-the-raspberry-pi-host) with `forward` enabled. Replace `PI_IP` and the model with your settings. This example reads state and images in the default read-only mode.

```bash
alohamini agent run --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --task inspect --program examples/agents/observe.py
```

Repeat `--camera ROLE=NAME` for additional views enabled on the Host. Include a `head` mapping.

### Camera calibration and policy calls

Add `--calibration calibration.yaml` for 3D location tools. Use Host camera names and paths relative to the YAML file. RGB projection needs a known plane height or corresponding pixels from two calibrated cameras. For `forward_d435i`, enable Host RGB-D streaming and specify only `extrinsics` for that camera.

```yaml
robot_model: alohamini2pro
cameras:
  forward:
    intrinsics: intrinsics/forward.yaml
    extrinsics: extrinsics/forward.yaml
```

`--allow-motion` enables arm control only. Complete Host reference calibration and supply measured `table_z_m`, `workspace_min_m` and `workspace_max_m` at the top of the YAML file. The last two fields are XYZ bounds in `base_link`, in metres. Both arms must stay within bounds. The controller checks joint and TCP limits and provides no collision planning. Returning home preserves gripper openings on the Host and resets them in simulation.

For Host control sessions, add `--skills skills.json` to allow Fast-RUA to call `robot.run_policy("pick")`. Checkpoint paths are relative to the JSON file. Execution uses the checkpoint FPS and strict calibration checks. This example allows one call per episode.

```json
{"pick":{"path":"checkpoints/pick","task":"Pick the blue block","duration_s":3,"max_calls":1}}
```

## Monocular depth

[Install Metric3D v2](install.md#metric3d-v2) and start the service on the PC.

```bash
alohamini perception depth --model metric3d
```

Add `--metric3d-url http://127.0.0.1:18644` to `agent run` in simulation or a read-only Host session. Calibrate each Host camera used for estimates. Fast-RUA can request a 3D position by pixel or target.

```python
robot.estimate_3d("head", xy=[160, 120])
robot.estimate_3d("head", target="blue")
```

Estimates carry `source="metric3d"` and `estimated=True`. Scale errors can be large. Use the results for inspection only. This option cannot be combined with `--allow-motion`. The `depth()`, `measure()` and `to_world()` tools never use estimated depth.

## Episode records

Episodes are saved under `~/Alohamini_workspace/runs/agents/` or `--output-dir`. The output field `record` points to the episode directory containing the transcript, images, sensor frames, tool calls, states and `result.json`.

Simulation scores each episode automatically. Operators can score a completed Host control episode once. Replace `EPISODE` with the episode directory and choose `success` or `failure`. Read-only episodes cannot be scored.

```bash
alohamini agent score EPISODE --outcome success
```

SFT requires at least two successful Fast-RUA episodes from the same backend with matching `action_contract` values, including gripper limits. See [Fast-RUA training and evaluation](../src/alohamini/rl/fast_rua/README.md) for export, SFT, online GRPO and benchmarks.

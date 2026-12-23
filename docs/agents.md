# Robot agents

**English** | [简体中文](zh-CN/agents.md)

[Install the agent dependencies](install.md#robot-agents) and activate `alohamini` on the PC. `alohamini agent` connects Robot-Use Agents (RUAs), external MCP/coding agents, and Python scripts to physical AlohaMini hardware (`host`) or EmbodiChain simulation (`embodichain`).

| Entry mode | Interface | Intended callers |
|---|---|---|
| Single-step MCP server | `alohamini agent mcp` | External multimodal and coding agents over stdio |
| Direct Python backend | `alohamini.agents.backends.host.Backend` | Developers and scripts calling whole-body APIs directly from Python |
| Model gateway | `alohamini agent run --api-base --model` | `fast_rua`, `ora`, `neso` |
| Local inference | `alohamini agent run --local-model` | `fast_rua` |

All native interfaces use the REP-103 **`base_link`** frame on Host (`world` in EmbodiChain; both +X forward, +Y left, +Z up; metres and degrees). `fast_rua` translates internally to its pretrained frame (+X right, +Y forward, +Z up).

For the wire protocol, Host runtime limits/tolerances, and low-level `HostClient` API, see [Client API Reference](host-protocol.md). For internal module architecture, see [src/alohamini/agents/README.md](../src/alohamini/agents/README.md).

## Native Host

[Start the Raspberry Pi Host](alohamini.md#4-start-the-raspberry-pi-host) with `forward` enabled, then replace `PI_IP` and `--robot_model` with your robot settings.

### Operating & safety contract

- **Read-only by default**: omit `--allow-motion` (`allow_motion=False`) to inspect state, cameras, and `dry_run=True` previews safely.
- **One-time on-site authorization**: passing `--allow-motion` (`allow_motion=True`) enables whole-body control (arms, grippers, lift, and base) under on-site operator supervision. Proceed in small checked steps using fresh visual feedback (`look`) without pausing for per-step confirmation; the Raspberry Pi Host continuously enforces joint soft limits, current/torque protection, and a 2 s watchdog, while the PC-side `HostControlSession` enforces per-command step clamps (exact defaults in [Client API Reference](host-protocol.md#coordinate-frame-runtime-primitives-and-default-limits)).
- **Optional calibration YAML**: state inspection, camera observation, and whole-body motion work directly with Host reference calibration; camera and table YAML is needed only for 3D projection (`to_world`, `measure`). Returning `home` preserves gripper openings.
- **Cameras**: repeat `--camera ROLE=NAME` to attach additional views enabled on the Host (`head` is required).

### Single-step MCP server

Start a persistent stdio MCP server for external agents:

```bash
alohamini agent mcp --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --allow-motion
```

The server exposes single-step tools (`get_robot_info`, `get_state`, `look` with inline JPEG images, `move_arm`, `move_arms`, `set_gripper`, `set_lift`, `move_base`, `home`, `wait`, plus optional `run_policy` with `--skills`) and serves session-aware instructions via `initialize` and `prompts/get` (`alohamini_control_guide`). Omit `--allow-motion` for read-only Host inspection, or switch to `--backend embodichain --task reach` to run with motion enabled in simulation.

### Direct Python backend

Call the same whole-body backend directly from Python:

```python
from alohamini.agents.backends.host import Backend

with Backend("PI_IP", "alohamini2pro", cameras={"head": "forward"}, allow_motion=True) as robot:
    state = robot.state()
    views = robot.cameras()
    x, y, z = state["left"]["xyz"]
    pitch, yaw, roll = state["left"]["angles"]
    robot.goto("left", [x, y, z + 0.03], pitch=pitch, yaw=yaw, roll=roll, dry_run=True)
    robot.set_lift(state["lift_m"])
    robot.move_base(0.1, 0.0, 0.0, duration_s=0.4)
```

`Backend.goto()` defaults to a downward orientation (`pitch=90.0, yaw=0.0, roll=0.0`) and raises `ValueError` if IK is unreachable; passing `state["left"]["angles"]` preserves the current orientation. Wrap `robot` in `RobotTools(robot, Vision(), instruction=...)` when you want automatic orientation preservation, relative `by=[dx, dy, dz]` offsets, `dry_run=True` `{"reachable": False}` results instead of `ValueError`, image grid overlays, or SAM3/3D projection helpers. For lower-level ZMQ state reads, raw `*.pos` streaming, or custom `HostControlSession` loops, see `HostClient` and `alohamini.runtime.host_motion` in [Client API Reference](host-protocol.md).

### Tool and MCP error semantics

Agent backends, sandbox cells (`Cells`/`LocalCells`), and `alohamini agent mcp` distinguish pre-motion refusals from in-flight faults:

| Exception | Meaning | Handling |
| --- | --- | --- |
| `ValueError`, `TypeError` | Invalid argument, out-of-range target, or unsolvable IK detected **before** any command is queued | No motion occurred; adjust parameters and retry |
| `PermissionError` | Motion requested on a read-only Host session (`allow_motion=False`) | No motion occurred; restart with `--allow-motion` when authorized |
| `NotExecuted`, `NotFound`, `Blocked`, `Dropped`, `RobotError` | Recoverable robot or vision tool failures (defined in `alohamini.agents._cell_robot`, re-exported by `cells.py`) | Inspect the error and fresh image, then adjust |
| `TimeoutError` | Host did not confirm a queued command or idle handoff within timeout | `HostControlSession` stops owned motion; inspect state/link before continuing |
| `RuntimeError` | Stale feedback, Host session/calibration/lift-reference change, tracking failure, or post-command validation fault | `HostControlSession` stops owned motion; stop and report hardware/session faults |

In `alohamini agent mcp`, these exceptions are returned as structured MCP tool errors (`{"isError": true, "content": [{"type": "text", "text": "{\"error\": ..., \"error_type\": ...}"}]}`) without closing the JSON-RPC stdio stream.

### Model inference on Host

Run Fast-RUA on physical Host (replace `--local-model 27B-Real` with `--api-base` and `--model` for a remote gateway):

```bash
alohamini agent run --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --allow-motion --task tabletop --local-model 27B-Real \
  --instruction "Pick up the blue block."
```

### Camera calibration (optional)

Pass `--calibration calibration.yaml` when 3D projection (`to_world`, `measure`) is needed. Paths are relative to the YAML file.

```yaml
robot_model: alohamini2pro
table_z_m: 0.75
cameras:
  forward:
    intrinsics: intrinsics/forward.yaml
    extrinsics: extrinsics/forward.yaml
```

- `cameras`: calibrated Host camera intrinsics and extrinsics. For `forward_d435i`, enable Host RGB-D streaming and provide `extrinsics` only.
- `table_z_m`: optional measured table height in `base_link` (metres) for RGB plane projection.

### Policy skills (optional)

With `--backend host --allow-motion`, MCP, ORA and Neso support `--skills skills.json` to invoke trained native checkpoints (including whole-body actions) via `run_policy`:

```json
{"pick":{"path":"checkpoints/pick","task":"Pick the blue block","duration_s":3,"max_calls":1}}
```

Checkpoint paths are relative to the JSON file. Execution uses the checkpoint FPS and validates robot calibration.

## EmbodiChain simulation and models

`alohamini agent run` defaults to `--backend embodichain --agent fast_rua` at 30 Hz (`reach` / `push`: 2400 steps, `color-sort`: 4800 steps, `tangram`: 7200 steps). Fast-RUA defaults to `head`, `left_wrist` and `right_wrist` RGB-D views (`--camera head` for single view); ORA and Neso default to `head`. Pass `--viewer` to display the simulator window.

### Start SAM3

`robot.find` requires SAM3; `robot.measure` also requires calibrated RGB-D depth. After [installation and download](install.md#sam3-segmentation-service-optional), run SAM3 in its environment (listens on localhost only):

```bash
alohamini perception sam3
```

Pass `--sam3-url http://127.0.0.1:18300` to `agent run` or `agent mcp`. For a remote server, forward the port with `ssh -N -L 18300:127.0.0.1:18300 USER@SERVER`.

### Local Fast-RUA inference

Both local and gateway Fast-RUA runs require [RuaHarness](install.md#robot-agents). Default settings: `--max-turns 40`, up to 8192 generated tokens per turn; `--temperature` / `--top-p` default to `1.0 / 0.95` on EmbodiChain and `0.35 / 0.9` on Host (`--temperature 0` for greedy decoding). Control point is TCP on Host and `reach`, or finger pad midpoint on other EmbodiChain tasks.

`--local-model` accepts a checkpoint directory or preset name from `~/Alohamini_workspace/pretrained/`:

| `--local-model` | Checkpoint directory | Type |
|---|---|---|
| `4B`, `9B`, `27B` | `Fast-RUA-4B-SFT`, `Fast-RUA-9B-SFT`, `Fast-RUA-27B-SFT` | Supervised fine-tuning |
| `27B-RL` | `Fast-RUA-27B-RL` | Reinforcement learning |
| `27B-Real` | `Fast-RUA-27B-Real` | Real-robot tasks |

Full variant names such as `9B-SFT` also work; use `./9B` for a local directory named `9B`.

```bash
alohamini agent run --task reach --seed 7 --local-model 4B \
  --sam3-url http://127.0.0.1:18300
```

For `tangram`, [prepare the printed parts](simulation.md) first and run with `--task tangram --seed 100 --viewer`.

- `--lora PATH`: load a trained adapter (incompatible with `--load-in-4bit`; match training cameras and tools).
- `--load-in-4bit` / `--vision-on-cpu`: lower GPU memory use. For CPU model inference, omit both and pass `--device cpu` (EmbodiChain rendering still requires CUDA).
- `--model-python PATH`: specify a separate Python environment for model loading.

### Model gateway

The gateway must support OpenAI-compatible Chat Completions with images and tool calls. Set `ALOHAMINI_AGENT_API_KEY` when authentication is required. Add `--no-chat-template-kwargs` if the server rejects `chat_template_kwargs`.

```bash
alohamini agent run --task reach \
  --agent fast_rua --api-base http://127.0.0.1:48710/v1 --model MODEL \
  --sam3-url http://127.0.0.1:18300
```

| `--agent` | Action interface |
|---|---|
| `fast_rua` | One `python` or `finish` call per turn using the dual-arm API |
| `ora` | Direct TCP pose/translation (xyzw quaternions), grippers, home, wait and finish |
| `neso` | Dual-arm absolute/relative TCP moves (fixed-axis XYZ degrees) and grippers |

### Monocular depth

[Install Metric3D v2](install.md#metric3d-v2) and start the local depth service:

```bash
alohamini perception depth --model metric3d
```

Pass `--metric3d-url http://127.0.0.1:18644` with ORA or Neso in simulation or read-only Host sessions (requires calibrated cameras; mutually exclusive with `--allow-motion`). Estimates carry `source="metric3d"` and `estimated=True`, are intended for inspection only, and are never used by `depth()`, `measure()` or `to_world()`.

## Episode records

Episodes are saved under `~/Alohamini_workspace/runs/agents/` (override with `--output-dir`). The printed `record` path contains the transcript, images, sensor frames, tool calls, states and `result.json`.

Simulation scores episodes automatically. On Host, `finish(status="done", ...)` ends the session for operator review; record the outcome once (`success` or `failure`, control episodes only):

```bash
alohamini agent score EPISODE --outcome success
```

## Fast-RUA training and evaluation

For [single-GPU LoRA](../src/alohamini/agents/fast_rua/README.md#single-gpu-lora) (BF16 CUDA GPU + local 4B model), collect at least two successful episodes under `--output-dir ~/Alohamini_workspace/runs/agents/teacher` with distinct seeds and reserve seed 1000 for evaluation:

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

Use `alohamini evaluate fast_rua` for [official benchmarks](../src/alohamini/agents/fast_rua/README.md#official-benchmarks). See [SFT](../src/alohamini/agents/fast_rua/README.md#supervised-fine-tuning) and [online GRPO](../src/alohamini/agents/fast_rua/README.md#online-grpo) for additional training workflows.

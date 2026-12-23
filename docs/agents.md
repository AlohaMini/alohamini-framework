# Robot agents

**English** | [简体中文](zh-CN/agents.md)

[Install the agent dependencies](install.md#robot-agents) and activate `alohamini` on the PC. `alohamini agent` provides a model-agnostic control and perception layer so external MCP/coding agents, custom Python agents, and built-in reference agents can operate physical AlohaMini hardware (`host`) or EmbodiChain simulation (`embodichain`).

| Entry mode | Interface | Intended callers |
|---|---|---|
| Single-step MCP server | `alohamini agent mcp` | Any external multimodal or coding agent over stdio (Claude, Codex, Skydive, custom MCP clients) |
| Direct Python API | `alohamini.agents.backends.host.Backend` / `RobotTools` | Developers writing custom agent loops or scripts in Python |
| Built-in reference agents | `alohamini agent run` | Ready-to-run `ora`, `neso`, and `fast_rua` loops over OpenAI-compatible gateways or local weights |

All native platform interfaces use the REP-103 **`base_link`** frame on Host (`world` in EmbodiChain; both +X forward, +Y left, +Z up; metres and degrees).

For the wire protocol, Host runtime limits/tolerances, and low-level `HostClient` API, see [Client API Reference](host-protocol.md). For internal module layout and algorithm-specific guides (such as Fast-RUA checkpoints and training), see [src/alohamini/agents/README.md](../src/alohamini/agents/README.md) and [src/alohamini/agents/fast_rua/README.md](../src/alohamini/agents/fast_rua/README.md).

## Operating & safety contract

[Start the Raspberry Pi Host](alohamini.md#4-start-the-raspberry-pi-host) with `forward` enabled, then replace `PI_IP` and `--robot_model` with your robot settings.

- **Read-only by default**: omit `--allow-motion` (`allow_motion=False`) to inspect state, cameras, and `dry_run=True` IK previews safely without sending any motion command.
- **One-time on-site authorization**: passing `--allow-motion` (`allow_motion=True`) enables whole-body control (arms, grippers, lift, and base) under on-site operator supervision. Agents can proceed in small checked steps using fresh camera views (`look`) without pausing for per-step confirmation; the Raspberry Pi Host continuously enforces joint soft limits, current/torque protection, and a 2 s communication watchdog, while PC-side `HostControlSession` enforces per-command step clamps (defaults in [Client API Reference](host-protocol.md#coordinate-frame-runtime-primitives-and-default-limits)).
- **Optional calibration YAML**: state inspection, camera observation, and whole-body motion work directly with Host reference calibration; camera/table YAML is needed only for 3D projection (`to_world`, `measure`). `home` returns arms to the starting posture while preserving gripper openings.
- **Cameras**: repeat `--camera ROLE=NAME` to attach additional views enabled on the Host (`head` is required).

## Single-step MCP server

`alohamini agent mcp` runs a persistent JSON-RPC 2.0 stdio MCP server with zero extra framework lock-in. It serves session-aware control instructions via `initialize` and `prompts/get` (`alohamini_control_guide`).

### Launch commands

```bash
# Physical Host (whole-body motion enabled)
alohamini agent mcp --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --allow-motion

# Physical Host (read-only state, cameras, and dry_run previews)
alohamini agent mcp --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward

# EmbodiChain simulation (motion enabled, no hardware required)
alohamini agent mcp --backend embodichain --task reach
```

### Example MCP client configuration

Register the server in any stdio-capable MCP client (replace `PI_IP` and the conda environment path):

```json
{
  "mcpServers": {
    "alohamini": {
      "command": "/path/to/envs/alohamini/bin/alohamini",
      "args": [
        "agent", "mcp",
        "--backend", "host",
        "--host", "PI_IP",
        "--robot_model", "alohamini2pro",
        "--camera", "head=forward",
        "--allow-motion"
      ]
    }
  }
}
```

### Exposed MCP tools

| Tool | Key arguments | Behavior |
|---|---|---|
| `get_robot_info` | — | Backend summary, frame (`base_link`/`world`), camera roles, motion mode, and skills |
| `get_state` | — | Live arm TCP `xyz`/`angles`, joint angles, gripper openings, lift height, and base velocity |
| `look` | `cams="all"`, `grid=False`, `tile=False` | Capture fresh camera image(s) and return inline JPEG content |
| `move_arm` | `arm`, `xyz` or `by=[dx,dy,dz]`, `pitch`/`yaw`/`roll`, `dry_run=False` | Single-arm TCP move (omitted angles preserve current orientation; `dry_run=True` previews IK without moving) |
| `move_arms` | `left`/`right` pose dicts, `seconds`, `dry_run=False` | Synchronized bimanual TCP move (Host & EmbodiChain; `dry_run` on Host) |
| `set_gripper` | `left`, `right`, `seconds` | Open/close gripper (`"open"`, `"close"`, or `0.0` closed .. `1.0` open) |
| `set_lift` | `height_m`, `seconds`, `dry_run=False` | Move vertical lift column within Host soft limits (Host backend) |
| `move_base` | `vx=0.0`, `vy=0.0`, `vtheta_deg=0.0`, `duration_s=0.5`, `dry_run=False` | Timed holonomic base velocity pulse; stops automatically after `duration_s` (Host backend) |
| `home` | `arm="both"` | Return arm(s) to starting posture while preserving gripper openings |
| `wait` | `ticks` (`1..200`, `1/30 s` each) | Hold still and return fresh state |
| `find` | `text`, `cam="head"` | Locate objects in a camera view (requires `--sam3-url`) |
| `to_world` | `xy`, `cam="head"`, `z` | Project pixel coordinates to 3D `base_link`/`world` coordinates (requires `--calibration` on Host) |
| `run_policy` | `name` | Execute a registered native policy checkpoint (exposed only with `--backend host --allow-motion --skills`; duration is configured in `skills.json`) |

### Troubleshooting MCP startup

- **`ResponseTimeoutError` / camera wait timeout**: verify the camera mapped by `--camera head=...` is enabled on the Raspberry Pi Host and check Wi-Fi signal quality (`Backend.cameras()` retries transient image poll timeouts up to 2 s).
- **`PC/Host control code mismatch`**: warning on stderr indicating PC and Pi are on different control-code revisions; sync both sides and restart Host.
- **`PermissionError`**: motion was requested without `--allow-motion`.
- **`ValueError` or `NotExecuted` on `move_arm` / `set_lift`**: normal pre-motion IK or range rejection (no motion occurred); adjust target coordinates, height, or orientation and retry.

## Direct Python API

Call the whole-body Host backend directly from Python:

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

## Tool and MCP error semantics

Agent backends, sandbox cells (`Cells`/`LocalCells`), and `alohamini agent mcp` distinguish pre-motion refusals from in-flight faults:

| Exception | Meaning | Handling |
| --- | --- | --- |
| `ValueError`, `TypeError` | Invalid argument, out-of-range target, or unsolvable IK detected **before** any command is queued | No motion occurred; adjust parameters and retry |
| `PermissionError` | Motion requested on a read-only Host session (`allow_motion=False`) | No motion occurred; restart with `--allow-motion` when authorized |
| `NotExecuted`, `NotFound`, `Blocked`, `Dropped`, `RobotError` | Recoverable robot or vision tool failures (defined in `alohamini.agents._cell_robot`, re-exported by `cells.py`) | Inspect the error and fresh image, then adjust |
| `TimeoutError` | Host did not confirm a queued command or idle handoff within timeout | `HostControlSession` stops owned motion; inspect state/link before continuing |
| `RuntimeError` | Stale feedback, Host session/calibration/lift-reference change, tracking failure, or post-command validation fault | `HostControlSession` stops owned motion; stop and report hardware/session faults |

In `alohamini agent mcp`, these exceptions are returned as structured MCP tool errors (`{"isError": true, "content": [{"type": "text", "text": "{\"error\": ..., \"error_type\": ...}"}]}`) without closing the JSON-RPC stdio stream.

## Optional capabilities

### Camera calibration (optional)

Pass `--calibration default` to use local calibration under `~/Alohamini_workspace/calibration/cameras/` with automatic fallback to the shared bundled 5-camera defaults (`models/cameras/`), or pass `--calibration calibration.yaml` when custom paths or `table_z_m` are needed. Paths inside a YAML file are relative to the YAML file.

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

With `--backend host --allow-motion`, MCP, ORA, and Neso support `--skills skills.json` to invoke trained native checkpoints (including whole-body actions) via `run_policy`:

```json
{"pick":{"path":"checkpoints/pick","task":"Pick the blue block","duration_s":3,"max_calls":1}}
```

Checkpoint paths are relative to the JSON file. Execution uses the checkpoint FPS and validates robot calibration.

### Start SAM3

`robot.find` requires SAM3; `robot.measure` also requires calibrated RGB-D depth. After [installation and download](install.md#sam3-segmentation-service-optional), run SAM3 in its environment (listens on localhost only):

```bash
alohamini perception sam3
```

Pass `--sam3-url http://127.0.0.1:18300` to `agent run` or `agent mcp`. For a remote server, forward the port with `ssh -N -L 18300:127.0.0.1:18300 USER@SERVER`.

### Monocular depth

[Install Metric3D v2](install.md#metric3d-v2) and start the local depth service:

```bash
alohamini perception depth --model metric3d
```

Pass `--metric3d-url http://127.0.0.1:18644` with ORA or Neso in simulation or read-only Host sessions (requires calibrated cameras; mutually exclusive with `--allow-motion`). Estimates carry `source="metric3d"` and `estimated=True`, are intended for inspection only, and are never used by `depth()`, `measure()`, or `to_world()`.

## Built-in reference agents

`alohamini agent run` ships three reference agent loops that work over any OpenAI-compatible Chat Completions gateway supporting image input and tool calling (set `ALOHAMINI_AGENT_API_KEY` when authentication is required):

| `--agent` | Action interface | Notes |
|---|---|---|
| `ora` | Direct TCP pose/translation (xyzw quaternions), grippers, home, wait, finish | Default single `head` view; works on Host and EmbodiChain |
| `neso` | Dual-arm absolute/relative TCP moves (fixed-axis XYZ degrees) and grippers | Default single `head` view; works on Host and EmbodiChain |
| `fast_rua` | One sandboxed `python` or `finish` call per turn using dual-arm `RobotTools` | Supports local weights and LoRA/SFT/GRPO — see [src/alohamini/agents/fast_rua/README.md](../src/alohamini/agents/fast_rua/README.md) |

```bash
# Generic OpenAI-compatible model gateway on physical Host
alohamini agent run --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --allow-motion --task tabletop --agent ora \
  --api-base http://127.0.0.1:48710/v1 --model MODEL \
  --instruction "Pick up the blue block."

# EmbodiChain simulation (pass --viewer to display the simulator window)
alohamini agent run --backend embodichain --task reach --viewer \
  --agent ora --api-base http://127.0.0.1:48710/v1 --model MODEL
```

For Fast-RUA local checkpoints (`4B`/`9B`/`27B`/`27B-RL`/`27B-Real`), `RuaHarness` configuration, and LoRA/SFT/GRPO training, see [src/alohamini/agents/fast_rua/README.md](../src/alohamini/agents/fast_rua/README.md).

## Episode records

Episodes are saved under `~/Alohamini_workspace/runs/agents/` (override with `--output-dir`). The printed `record` path contains the transcript, images, sensor frames, tool calls, states, and `result.json`.

Simulation scores episodes automatically. On Host, `finish(status="done", ...)` ends the session for operator review; record the outcome once (`success` or `failure`, control episodes only):

```bash
alohamini agent score EPISODE --outcome success
```

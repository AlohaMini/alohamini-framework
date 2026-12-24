# Robot agents

[English](../../../docs/agents.md) · [简体中文](../../../docs/zh-CN/agents.md) · [Installation](../../../docs/install.md#robot-agents)

Unified Robot-Use Agent (RUA) layer connecting built-in model adapters (`fast_rua`, `ora`, `neso`) and persistent single-step MCP servers (`alohamini agent mcp`) to physical AlohaMini Host hardware and EmbodiChain simulation.

## Control stack

```text
alohamini.runtime (control_defaults, host_motion)
  -> alohamini.agents.backends.host.Backend
  -> alohamini.agents.tools.RobotTools
  -> mcp_server / structured (ORA, Neso) / fast_rua
```

## Code layout

| Area | Responsibility |
|---|---|
| [CLI](cli.py) and [registry](registry.py) | Select a backend and dispatch built-in RUA adapters, the stdio MCP server, or developer `--program` / `--expert` scripts. |
| [Host prompt](host_prompt.py) | Shared physical-Host safety, authorization, and recovery prompt constants plus session-aware MCP instruction assembly for physical Host and simulation backends. |
| [MCP server](mcp_server.py) | Stdio JSON-RPC 2.0 server forwarding single-step tool calls directly to `RobotTools`. |
| [Tools](tools.py), [skills](skills.py) and [backends](backends/) | Read cameras and robot state, validate commands, delegate Host whole-body motion (`goto`, `move_arms`, `gripper`, `set_grippers`, `set_lift`, `move_base`, `home`) to `alohamini.runtime.host_motion`, and invoke native policy checkpoints. |
| [Shared loop](runtime.py) and [cells](cells.py) | Run structured agents and developer `--program` scripts (`Cells` with Linux Landlock/seccomp, or `LocalCells` fallback / `--no-sandbox` for trusted local scripts). |
| [Fast-RUA](fast_rua/) | Bind RuaHarness to the same backends. `episode.py` owns the model transport, `adapter.py` dispatches robot calls, and `motion.py` and `scene.py` translate poses (`base_link` ↔ Fast-RUA frame) and camera observations. |
| [Fast-RUA training](fast_rua/training/) | Export teacher episodes and train adapters or full models. GRPO passes model replies to the same Fast-RUA session. |

Developer debug scripts (`examples/agents/observe.py`, `examples/agents/host_move.py`) and simulation demonstrations (`--expert`) remain available via `alohamini agent run --program` / `--expert` for local verification without models.

Keep prompt templates in [prompts/](fast_rua/prompts/) and build task cards from observations in [card.py](fast_rua/card.py). Evaluators own object poses and success criteria. See [Fast-RUA training and evaluation](fast_rua/README.md) and [evaluation.py](fast_rua/evaluation.py) for training and benchmark commands.

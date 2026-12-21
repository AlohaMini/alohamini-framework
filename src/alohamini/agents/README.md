# Robot agents

[English](../../../docs/agents.md) · [简体中文](../../../docs/zh-CN/agents.md) · [Installation](../../../docs/install.md#robot-agents)

## Code layout

| Area | Responsibility |
|---|---|
| [CLI](cli.py) and [registry](registry.py) | Select a backend and dispatch the requested agent or script. |
| [Tools](tools.py) and [backends](backends/) | Read cameras and robot state, validate commands and execute motion. |
| [Shared loop](runtime.py) | Run structured agents and scripts. Only scripts use the platform [Python worker](cells.py). |
| [Fast-RUA](fast_rua/) | Bind RuaHarness to the same backends. `episode.py` owns the model transport, `adapter.py` dispatches robot calls, and `motion.py` and `scene.py` translate poses and camera observations. |
| [Fast-RUA training](fast_rua/training/) | Export teacher episodes and train adapters or full models. GRPO passes model replies to the same Fast-RUA session. |

Keep the prompt templates in [prompts/](fast_rua/prompts/). Build each task card from observations in [card.py](fast_rua/card.py). The evaluator owns object poses and success criteria.

See [Fast-RUA training and evaluation](fast_rua/README.md) for commands and [evaluation.py](fast_rua/evaluation.py) for the official benchmark launcher.

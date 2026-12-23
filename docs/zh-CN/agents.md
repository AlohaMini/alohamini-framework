# 机器人智能体

[English](../agents.md) | **简体中文**

[安装智能体依赖](install.md#机器人智能体)后，在 PC 激活 `alohamini` 环境。`alohamini agent` 提供模型无关的通用控制与感知接入层，支持外部 MCP／编程智能体、自定义 Python 智能体以及内置参考智能体统一接入 AlohaMini 真机（`host`）或 EmbodiChain 仿真（`embodichain`）。

| 接入方式 | 接口 | 适用对象 |
|---|---|---|
| 单步 MCP 服务 | `alohamini agent mcp` | 任意通过 stdio 接入的外部多模态／编程智能体（Claude、Codex、Skydive 或自研 MCP 客户端） |
| 直接 Python API | `alohamini.agents.backends.host.Backend` / `RobotTools` | 直接在 Python 中编写自定义控制循环或智能体脚本的开发者 |
| 内置参考智能体 | `alohamini agent run` | 开箱即用的 `ora`、`neso`、`fast_rua` 循环（支持 OpenAI 兼容网关或本地权重） |

全部平台原生接口在 Host 上使用 REP-103 **`base_link`** 坐标系（EmbodiChain 为 `world`，均为 +X 向前、+Y 向左、+Z 向上；单位为米和度）。

底层通信协议、Host 运行时默认限值与低层 `HostClient` 接口见[客户端接口参考](host-protocol.md)；内部模块结构与特定算法细则（如 Fast-RUA 本地权重与训练）见 [src/alohamini/agents/README.md](../../src/alohamini/agents/README.md) 与 [src/alohamini/agents/fast_rua/README.md](../../src/alohamini/agents/fast_rua/README.md)。

## 运行与安全契约

在树莓派上[启动 Host](alohamini.md#4-启动树莓派-host) 并启用 `forward`，将命令中的 `PI_IP` 和 `--robot_model` 替换为实际配置。

- **默认只读**：不加 `--allow-motion`（`allow_motion=False`）时仅允许读取状态、看图与 `dry_run=True` 预检，不会下发物理运动指令。
- **一次性现场授权**：在操作员现场监护下传入 `--allow-motion`（`allow_motion=True`）即开启全身控制（双臂、夹爪、升降与底盘）。智能体可结合 `look` 最新画面小步闭环推进，无需每步停下确认；树莓派 Host 底层持续执行关节软限位、过流／力矩保护与 2 s 看门狗，PC 侧 `HostControlSession` 同时执行单拍步长保护（默认值见[客户端接口参考](host-protocol.md#坐标系运行时原语与默认限值)）。
- **相机与桌面标定 YAML 可选**：依托 Host 参考标定即可直接读取状态、看图并执行全身运动；仅在需要三维投影（`to_world`、`measure`）时提供标定 YAML。回位（`home`）保持夹爪开度不变。
- **多路相机**：`--camera 角色=相机名` 可重复指定 Host 已开启的多路相机（必含 `head`）。

## 单步 MCP 服务

`alohamini agent mcp` 启动持久的 JSON-RPC 2.0 stdio MCP 服务，不绑定特定框架，并通过 `initialize` 与 `prompts/get`（`alohamini_control_guide`）自动向外部模型下发随会话模式适配的控制说明。

### 启动命令

```bash
# 真机 Host（开启全身运动控制）
alohamini agent mcp --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --allow-motion

# 真机 Host（只读模式：看状态、看图与 dry_run 预检）
alohamini agent mcp --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward

# EmbodiChain 仿真（默认开启运动，无需硬件）
alohamini agent mcp --backend embodichain --task reach
```

### MCP 客户端配置示例

可在任意支持 stdio MCP 的客户端中直接注册（将 `PI_IP` 与 conda 环境路径替换为本机值）：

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

### 暴露的 MCP 工具一览

| 工具名 | 主要参数 | 说明 |
|---|---|---|
| `get_robot_info` | — | 读取后端说明、坐标系（`base_link`/`world`）、相机角色、运动模式与可用技能 |
| `get_state` | — | 读取实时双臂末端 `xyz`/`angles`、关节角、夹爪开度、升降高度与底盘速度 |
| `look` | `cams="all"`, `grid=False`, `tile=False` | 采集一路或多路最新画面并以 inline JPEG 返回 |
| `move_arm` | `arm`, `xyz` 或 `by=[dx,dy,dz]`, `pitch`/`yaw`/`roll`, `dry_run=False` | 单臂末端移动（未指定姿态角时自动保持当前姿态；`dry_run=True` 仅预检 IK 不运动） |
| `move_arms` | `left`/`right` 目标字典, `seconds`, `dry_run=False` | 双臂同步末端移动（Host 与 EmbodiChain 均支持；`dry_run` 仅 Host 支持） |
| `set_gripper` | `left`, `right`, `seconds` | 控制左右夹爪开合（`"open"`、`"close"` 或 `0.0` 闭合 .. `1.0` 张开） |
| `set_lift` | `height_m`, `seconds`, `dry_run=False` | 控制升降柱高度，受 Host 软限位约束（Host 后端） |
| `move_base` | `vx=0.0`, `vy=0.0`, `vtheta_deg=0.0`, `duration_s=0.5`, `dry_run=False` | 定时全向底盘速度运动，到期自动停止（Host 后端） |
| `home` | `arm="both"` | 手臂回到会话起始姿态，保持夹爪开度不变 |
| `wait` | `ticks`（`1..200`，每拍 `1/30 s`） | 原地保持指定拍数并返回最新状态 |
| `find` | `text`, `cam="head"` | 在相机画面中定位目标物体（需配合 `--sam3-url`） |
| `to_world` | `xy`, `cam="head"`, `z` | 将像素坐标投影到 `base_link`/`world` 三维坐标（Host 需配合 `--calibration`） |
| `run_policy` | `name` | 调用已注册的原生策略 checkpoint（仅在 `--backend host --allow-motion --skills` 下暴露，时长由 `skills.json` 配置） |

### MCP 启动与运行排查

- **`ResponseTimeoutError`／相机等待超时**：检查 `--camera head=...` 指定的相机已在树莓派 Host 上启用，并确认 Wi-Fi 链路质量（`Backend.cameras()` 已支持在 2 s 预算内自动续等跨拍图像包）。
- **`PC/Host control code mismatch`**：`stderr` 提示 PC 与树莓派控制代码版本不一致，建议两边同步后重启 Host。
- **`PermissionError`**：未传 `--allow-motion` 却请求运动，确认现场监护后加上该参数重启。
- **`move_arm`／`set_lift` 返回 `ValueError` 或 `NotExecuted`**：属于运动前的正常 IK 或范围拒绝（未发生物理运动），调整目标位置、高度或姿态后重试即可。

## 直接 Python 调用

在 Python 中直接调用同一套全身控制后端：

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

`Backend.goto()` 默认采用竖直向下姿态（`pitch=90.0, yaw=0.0, roll=0.0`），且在 IK 无解时直接抛出 `ValueError`；显式传入 `state["left"]["angles"]` 可保持当前末端姿态。如需自动保持当前姿态、相对增量 `by=[dx, dy, dz]`、`dry_run=True` 返回 `{"reachable": False}` 而非抛 `ValueError`、网格叠加图像或 SAM3／三维投影辅助方法，可将 `robot` 包装为 `RobotTools(robot, Vision(), instruction=...)`。如需更底层的 ZMQ 状态读取、原始 `*.pos` 流式控制或自定义 `HostControlSession` 循环，见[客户端接口参考](host-protocol.md)中的 `HostClient` 与 `alohamini.runtime.host_motion`。

## 工具与 MCP 错误语义

智能体后端、沙箱代码单元（`Cells`／`LocalCells`）与 `alohamini agent mcp` 严格区分“未动即拒”与“运动中断”：

| 异常类型 | 含义 | 处理语义 |
| --- | --- | --- |
| `ValueError`、`TypeError` | 参数无效、目标越界或 IK 无解（**尚未排队发送任何命令**） | 未发生物理运动，调整参数后即可重试 |
| `PermissionError` | 在只读 Host 会话（`allow_motion=False`）下请求运动 | 未发生物理运动；确认现场授权后加 `--allow-motion` 启动 |
| `NotExecuted`、`NotFound`、`Blocked`、`Dropped`、`RobotError` | 可恢复的机器人或视觉工具失败（定义于 `alohamini.agents._cell_robot`，由 `cells.py` 重导出） | 结合报错信息与最新画面小步纠偏 |
| `TimeoutError` | 已排队命令或空闲移交未在超时内得到 Host 确认 | `HostControlSession` 自动下发停机保护；继续前须重新检查状态与链路 |
| `RuntimeError` | 反馈过期、Host 会话／标定／升降参考变化、跟踪失败或命令下发后的校验失败 | `HostControlSession` 自动下发停机保护；硬件或会话故障时停止并上报 |

在 `alohamini agent mcp` 中，上述异常统一封装为结构化 MCP 工具错误（`{"isError": true, "content": [{"type": "text", "text": "{\"error\": ..., \"error_type\": ...}"}]}`），不会关闭 JSON-RPC stdio 连接。

## 可选扩展能力

### 相机标定（可选）

需要三维投影（`to_world`、`measure`）时，可传 `--calibration default` 自动优先读取本机 `~/Alohamini_workspace/calibration/cameras/` 并在缺失时回退到仓库随附的共享 5 路默认标定（`models/cameras/`），或传 `--calibration calibration.yaml` 指定自定义路径与 `table_z_m`（文件中路径相对于 YAML 文件）：

```yaml
robot_model: alohamini2pro
table_z_m: 0.75
cameras:
  forward:
    intrinsics: intrinsics/forward.yaml
    extrinsics: extrinsics/forward.yaml
```

- `cameras`：已验收的相机内参与外参；使用 `forward_d435i` 时开启 Host RGB-D 流并仅填写 `extrinsics`。
- `table_z_m`：可选，`base_link` 下的实测桌面高度（米），用于纯 RGB 平面投影。

### 策略技能（可选）

在 `--backend host --allow-motion` 下，MCP、ORA 与 Neso 支持通过 `--skills skills.json` 调用已训练的原生策略 checkpoint（支持全身动作）：

```json
{"pick":{"path":"checkpoints/pick","task":"Pick the blue block","duration_s":3,"max_calls":1}}
```

checkpoint 路径相对于 JSON 文件，执行时沿用其 FPS 并校验标定。

### 启动 SAM3

`robot.find` 需要 SAM3，`robot.measure` 还需标定后的 RGB-D 深度。[安装并下载权重](install.md#sam3-分割服务可选)后在 SAM3 环境运行（仅监听本机）：

```bash
alohamini perception sam3
```

运行 `agent run` 或 `agent mcp` 时加 `--sam3-url http://127.0.0.1:18300`。跨机使用时在 PC 保持 `ssh -N -L 18300:127.0.0.1:18300 USER@SERVER`。

### 单目深度估计

[安装 Metric3D v2](install.md#metric3d-v2) 后启动本地深度服务：

```bash
alohamini perception depth --model metric3d
```

ORA 与 Neso 可在仿真或只读 Host 会话中加 `--metric3d-url http://127.0.0.1:18644`（需相机标定，与 `--allow-motion` 互斥）。结果带有 `source="metric3d"` 与 `estimated=True`，仅供观察，不进入 `depth()`、`measure()` 或 `to_world()`。

## 内置参考智能体

`alohamini agent run` 内置三套参考智能体循环，可对接任意支持图像输入与工具调用的 OpenAI 兼容 Chat Completions 网关（需鉴权时设置 `ALOHAMINI_AGENT_API_KEY`）：

| `--agent` | 动作接口 | 说明 |
|---|---|---|
| `ora` | 直接 TCP 位姿／平移（xyzw 四元数）、夹爪、回位、等待与结束 | 默认单路 `head` 视角；支持 Host 与 EmbodiChain |
| `neso` | 双臂绝对／相对 TCP 运动（固定轴 XYZ 欧拉角）与夹爪控制 | 默认单路 `head` 视角；支持 Host 与 EmbodiChain |
| `fast_rua` | 每轮一次沙箱 `python` 或 `finish` 调用，使用双臂 `RobotTools` | 支持本地权重与 LoRA／SFT／GRPO，详见 [src/alohamini/agents/fast_rua/README.md](../../src/alohamini/agents/fast_rua/README.md) |

```bash
# 通过通用 OpenAI 兼容网关控制真机 Host
alohamini agent run --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --allow-motion --task tabletop --agent ora \
  --api-base http://127.0.0.1:48710/v1 --model MODEL \
  --instruction "Pick up the blue block."

# EmbodiChain 仿真（加 --viewer 显示仿真窗口）
alohamini agent run --backend embodichain --task reach --viewer \
  --agent ora --api-base http://127.0.0.1:48710/v1 --model MODEL
```

Fast-RUA 本地模型权重（`4B`／`9B`／`27B`／`27B-RL`／`27B-Real`）、`RuaHarness` 配置以及 LoRA／SFT／GRPO 训练请见 [src/alohamini/agents/fast_rua/README.md](../../src/alohamini/agents/fast_rua/README.md)。

## 回合记录

默认保存至 `~/Alohamini_workspace/runs/agents/`（可用 `--output-dir` 修改）。输出的 `record` 目录包含对话、图像、传感器帧、工具调用、状态与 `result.json`。

仿真自动判定成败。Host 上 `finish(status="done", ...)` 仅结束会话，由操作员对已完成的控制回合评分一次（`success` 或 `failure`，只读回合不可评分）：

```bash
alohamini agent score EPISODE --outcome success
```

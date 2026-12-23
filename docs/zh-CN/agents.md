# 机器人智能体

[English](../agents.md) | **简体中文**

[安装智能体依赖](install.md#机器人智能体)后，在 PC 激活 `alohamini` 环境。`alohamini agent` 通过**同一套底层控制栈**将各类 RUA、外部编程／MCP 智能体以及 Python 脚本接入 AlohaMini 真机（`host`）或 EmbodiChain 仿真（`embodichain`）：

`alohamini.runtime`（`control_defaults`、`host_motion`）→ `alohamini.agents.backends.host.Backend` → `alohamini.agents.tools.RobotTools`

| 接入方式 | 接口 | 适用对象 |
|---|---|---|
| 单步 MCP 插座 | `alohamini agent mcp` | 通过 stdio 接入的外部多模态／编程智能体（纯薄透传到 `RobotTools`，不另写控制逻辑） |
| 直接 Python 后端 | `alohamini.agents.backends.host.Backend` + `RobotTools` | 在仓库内直接写 Python 的开发者与编程智能体 |
| 模型网关推理 | `alohamini agent run --api-base --model` | `fast_rua`、`ora`、`neso` |
| 本地模型推理 | `alohamini agent run --local-model` | `fast_rua` |

全部平台原生接口（Python 后端、`RobotTools`、ORA、Neso 与 MCP）统一使用 REP-103 **`base_link`** 坐标系（+X 向前、+Y 向左、+Z 向上；单位为米和度）。`fast_rua` 内部自动转换到其预训练坐标系（+X 向右、+Y 向前、+Z 向上）。

底层协议、坐标系细节、共享限速／容差默认值及完整错误语义以[客户端接口参考](host-protocol.md)为单一真值。

## 真机运行（Host）

在树莓派上[启动 Host](alohamini.md#4-启动树莓派-host) 并启用 `forward`，将命令中的 `PI_IP` 和 `--robot_model` 替换为实际配置。

### 运行与安全契约

- **默认只读**：不加 `--allow-motion`（`allow_motion=False`）时仅允许读取状态、看图与 `dry_run=True` 预检。
- **一次性现场授权**：在操作员现场监护下传入 `--allow-motion`（`allow_motion=True`）即开启全身控制（双臂、夹爪、升降与底盘）。可结合 `look` 最新画面小步闭环推进，无需每步停下确认；树莓派 Host 底层持续执行关节软限位、过流／力矩保护、步长保护与 2 s 看门狗（具体限值与错误码见[客户端接口参考](host-protocol.md#坐标系运行时原语与默认限值)）。
- **零强制 YAML**：看图与全身运动均不需要桌面高度或相机标定 YAML。回位（`home`）保持夹爪开度不变。
- **多路相机**：`--camera 角色=相机名` 可重复指定 Host 已开启的多路相机（必含 `head`）。

### 单步 MCP 服务

面向需要持久连接、按步看图并下发动作的外部智能体，将 `RobotTools` 暴露为标准 stdio MCP 插座：

```bash
alohamini agent mcp --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --allow-motion
```

服务全部透传至 `RobotTools`（`get_robot_info`、`get_state`、返回内联 JPEG 图像的 `look`、`move_arm`、`move_arms`、`set_gripper`、`set_lift`、`move_base`、`home`、`wait`、配合 `--skills` 的可选 `run_policy`），并通过 `alohamini_control_guide` 提供由 `alohamini.agents.host_prompt` 统一组装的真机控制契约。去掉 `--allow-motion` 为只读模式；改为 `--backend embodichain --task reach` 可在仿真中调试。

### 直接 Python 调用

人类开发者或在仓库内直接写代码的外部智能体可直接复用同一套 `Backend` + `RobotTools`（同样无需桌面 YAML）：

```python
from alohamini.agents.backends.host import Backend
from alohamini.agents.tools import RobotTools
from alohamini.agents.vision import Vision

with Backend("PI_IP", "alohamini2pro", cameras={"head": "forward"}, allow_motion=True) as robot:
    tools = RobotTools(robot, Vision(), instruction="Inspect and nudge")
    state = tools.dispatch("state", [], {})
    tools.dispatch("look", ["all"], {})
    tools.dispatch("goto", ["left"], {"by": [0.0, 0.0, 0.03], "dry_run": True})
    tools.dispatch("set_lift", [state["lift_m"]], {})
    tools.dispatch("move_base", [0.1, 0.0, 0.0], {"duration_s": 0.4})
```

如需更底层的 ZMQ 状态读取、原始 `*.pos` 流式控制或自定义 `HostControlSession` 循环，见[客户端接口参考](host-protocol.md)中的 `HostClient` 与 `alohamini.runtime.host_motion`。

### 真机模型推理

在真机运行 Fast-RUA（接远程网关时将 `--local-model 27B-Real` 换成 `--api-base` 与 `--model`）：

```bash
alohamini agent run --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --allow-motion --task tabletop --local-model 27B-Real \
  --instruction "Pick up the blue block."
```

### 相机标定（可选）

需要三维投影（`to_world`、`measure`）时附加 `--calibration calibration.yaml`，文件中路径相对于 YAML 文件：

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

## 仿真运行与模型配置

`alohamini agent run` 默认使用 `--backend embodichain --agent fast_rua`，以 30 Hz 计步（`reach`／`push` 上限 2400 步，`color-sort` 4800 步，`tangram` 7200 步）。Fast-RUA 默认启用 `head`、`left_wrist`、`right_wrist` 三路 RGB-D（单路用 `--camera head`）；ORA 与 Neso 默认仅用 `head`。加 `--viewer` 显示仿真窗口。

### 启动 SAM3

`robot.find` 需要 SAM3，`robot.measure` 还需标定后的 RGB-D 深度。[安装并下载权重](install.md#sam3-分割服务可选)后在 SAM3 环境运行（仅监听本机）：

```bash
alohamini perception sam3
```

运行时加 `--sam3-url http://127.0.0.1:18300`。跨机使用时在 PC 保持 `ssh -N -L 18300:127.0.0.1:18300 USER@SERVER`。

### Fast-RUA 本地推理

本地与网关运行 Fast-RUA 均需[安装 RuaHarness](install.md#机器人智能体)。默认 `--max-turns 40`，每轮最多生成 8192 token；`--temperature`／`--top-p` 在 EmbodiChain 默认 `1.0 / 0.95`，在 Host 默认 `0.35 / 0.9`（`--temperature 0` 为贪心解码）。`robot.goto` 控制点在 Host 与 `reach` 为 TCP，其余仿真任务为两指垫中点。

`--local-model` 接受本地权重目录或 `~/Alohamini_workspace/pretrained/` 下的预设名：

| `--local-model` | 权重目录 | 类型 |
|---|---|---|
| `4B`、`9B`、`27B` | `Fast-RUA-4B-SFT`、`Fast-RUA-9B-SFT`、`Fast-RUA-27B-SFT` | 监督微调模型 |
| `27B-RL` | `Fast-RUA-27B-RL` | 强化学习模型 |
| `27B-Real` | `Fast-RUA-27B-Real` | 真机任务模型 |

也支持完整名称（如 `9B-SFT`）；同名本地目录需写成 `./9B`。

```bash
alohamini agent run --task reach --seed 7 --local-model 4B \
  --sam3-url http://127.0.0.1:18300
```

运行 `tangram` 需先[准备打印件](simulation.md)，加 `--task tangram --seed 100 --viewer`。

- `--lora 路径`：加载微调适配器（不可与 `--load-in-4bit` 同用，相机和工具配置须与训练一致）。
- `--load-in-4bit`／`--vision-on-cpu`：降低显存占用；仅 CPU 推理时去掉两者并加 `--device cpu`（EmbodiChain 渲染仍需 CUDA）。
- `--model-python 路径`：指定独立的模型推理 Python 环境。

### 模型网关

网关需支持 OpenAI Chat Completions 图像输入与工具调用；需鉴权时设置 `ALOHAMINI_AGENT_API_KEY`。服务端拒绝 `chat_template_kwargs` 时加 `--no-chat-template-kwargs`。

```bash
alohamini agent run --task reach \
  --agent fast_rua --api-base http://127.0.0.1:48710/v1 --model MODEL \
  --sam3-url http://127.0.0.1:18300
```

| `--agent` | 动作接口 |
|---|---|
| `fast_rua` | 每轮一次 `python` 或 `finish` 调用，使用双臂接口 |
| `ora` | 直接 TCP 位姿／平移（xyzw 四元数）、夹爪、回位、等待与结束 |
| `neso` | 双臂绝对／相对 TCP 运动（固定轴 XYZ 欧拉角）与夹爪控制 |

### 单目深度估计

[安装 Metric3D v2](install.md#metric3d-v2) 后启动本地深度服务：

```bash
alohamini perception depth --model metric3d
```

ORA 与 Neso 可在仿真或只读 Host 会话中加 `--metric3d-url http://127.0.0.1:18644`（需相机标定，与 `--allow-motion` 互斥）。结果带有 `source="metric3d"` 与 `estimated=True`，仅供观察，不进入 `depth()`、`measure()` 或 `to_world()`。

## 回合记录

默认保存至 `~/Alohamini_workspace/runs/agents/`（可用 `--output-dir` 修改）。输出的 `record` 目录包含对话、图像、传感器帧、工具调用、状态与 `result.json`。

仿真自动判定成败。Host 上 `finish(status="done", ...)` 仅结束会话，由操作员对已完成的控制回合评分一次（`success` 或 `failure`，只读回合不可评分）：

```bash
alohamini agent score EPISODE --outcome success
```

## Fast-RUA 训练与评估

[单卡 LoRA 微调](../../src/alohamini/agents/fast_rua/README.md#single-gpu-lora)需 BF16 CUDA 显卡与本地 4B 模型。使用不同种子在 `--output-dir ~/Alohamini_workspace/runs/agents/teacher` 采集至少两个成功回合，预留种子 1000 用于评估：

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

[官方基准评估](../../src/alohamini/agents/fast_rua/README.md#official-benchmarks)使用 `alohamini evaluate fast_rua`；其他训练方式见 [SFT](../../src/alohamini/agents/fast_rua/README.md#supervised-fine-tuning) 与 [在线 GRPO](../../src/alohamini/agents/fast_rua/README.md#online-grpo)。

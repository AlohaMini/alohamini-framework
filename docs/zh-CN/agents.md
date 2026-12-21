# 机器人智能体

[English](../agents.md) | **简体中文**

[安装智能体依赖](install.md#机器人智能体)后，在 PC 激活 `alohamini` 环境。默认使用 Fast-RUA 和 EmbodiChain，每次记录一个回合。

| 运行方式 | 参数 | 适用范围 |
|---|---|---|
| 运行自定义脚本 | `--program` | EmbodiChain 或 Host，无需模型或 API |
| 运行内置示范 | `--expert` | EmbodiChain，无需模型或 API |
| 本地模型推理 | `--local-model` | Fast-RUA，无需 API |
| 调用模型网关 | `--api-base` 和 `--model` | Fast-RUA、ORA、Neso |

## EmbodiChain 仿真

Fast-RUA 仿真以 30 Hz 计步。`reach` 和 `push` 每回合上限 2400 步，`color-sort` 4800 步，`tangram` 7200 步。

Fast-RUA 模型默认使用 `head`、`left_wrist` 和 `right_wrist` 三路 RGB-D，单路用 `--camera head`。脚本、内置示范、ORA 和 Neso 默认仅用 `head`。指定 `--camera left_wrist` 或 `--camera right_wrist` 可选腕部相机，始终保留 `head`。

### 内置示范

`--expert` 支持以下三个任务，无需模型或 API。颜色分拣需先[准备打印件](simulation.md)。任选一条命令运行，回合结束后关闭窗口。

```bash
alohamini agent run --task reach --expert --seed 42 --viewer
alohamini agent run --task push --expert --seed 42 --viewer
alohamini agent run --task color-sort --expert --seed 42 --viewer
```

### 脚本抓取工具（仅限 `--program`）

- `robot.measure(target).protrusion` 返回圆形凸起的中心 `center` 和宽度 `width_m`（米）。RGB-D 证据不足时返回 `None`。
- `robot.goto(arm, xyz)` 默认定位 TCP。加 `grasp_width_m=w` 后，`xyz` 指定两指接触中心，支持 0.012–0.060 m。用 `dry_run=True` 试算，不可达时可查看 `reachable_alternative`。
- 用 `robot.gripper(arm, "close", grasp_width_m=w)` 按宽度闭合。等待夹爪稳定，确认 `robot.state()[arm].holding` 为 `True` 后，用 `robot.goto(..., require_holding=True)` 搬运。

### 批量运行内置示范

去掉 `--viewer` 可无窗口运行。`--episodes` 指定从 `--seed` 开始连续尝试的回合数，最后一行显示成功数。

```bash
alohamini agent run --task reach --expert --seed 42 --episodes 10 \
  --output-dir ~/Alohamini_workspace/runs/agents/reach
```

## Fast-RUA 运行参数

本地和网关推理都需要[安装 RuaHarness](install.md#机器人智能体)。

| 后端 | `robot.goto` 控制点 | `--temperature` | `--top-p` |
|---|---|---|---|
| EmbodiChain | `reach` 用 TCP，其余任务用两指垫中点 | 1.0 | 0.95 |
| Host | TCP | 0.35 | 0.9 |

双臂接口的 X 轴向右、Y 轴向前、Z 轴向上。距离用米，角度用度。默认 `--max-turns 40`，每轮最多生成 8192 个 token。`--temperature 0` 使用贪心解码。

`robot.find` 需要 [SAM3](#启动-sam3)，`robot.measure` 还需要标定后的 RGB-D 实测深度。未传 `--sam3-url` 时可用 `robot.look()` 查看图像。

### 启动 SAM3

[安装并下载权重](install.md#sam3-分割服务可选)后，在 SAM3 环境中运行。服务仅监听本机，按 Ctrl+C 停止。

```bash
alohamini perception sam3
```

另开终端，激活 `alohamini`，在 `agent run` 后加 `--sam3-url http://127.0.0.1:18300`。跨机使用时，在 PC 保持 `ssh -N -L 18300:127.0.0.1:18300 USER@SERVER` 连接。

## Fast-RUA 本地推理

`--local-model` 接受本地权重目录或下表中的名称。按名称选择时，从工作区的 `pretrained/` 读取[已下载的权重](install.md#机器人智能体)。

| `--local-model` | 权重目录 | 用途 |
|---|---|---|
| `4B`、`9B`、`27B` | `Fast-RUA-4B-SFT`、`Fast-RUA-9B-SFT`、`Fast-RUA-27B-SFT` | 监督微调模型 |
| `27B-RL` | `Fast-RUA-27B-RL` | 强化学习模型 |
| `27B-Real` | `Fast-RUA-27B-Real` | 真机任务模型 |

也可写完整版本名，如 `9B-SFT`。同名本地目录需写成 `./9B`。`27B-Real` 不会切换后端或使能真机。

[启动 SAM3](#启动-sam3) 后，用 4B 模型将右臂 TCP 悬停在蓝色方块顶面中心上方 7 cm。

```bash
alohamini agent run --task reach --seed 7 --local-model 4B \
  --sam3-url http://127.0.0.1:18300
```

加载[微调适配器](#fast-rua-训练与评估)时加 `--lora 路径`，相机和工具配置须与训练保持一致。不可与 `--load-in-4bit` 同用。

默认使用 `alohamini` 运行模型。仅在使用独立模型环境时指定 `--model-python`。`--load-in-4bit` 和 `--vision-on-cpu` 可降低显存占用，后者把视觉编码器放到 CPU。模型仅用 CPU 时，去掉这两个参数并加 `--device cpu`。EmbodiChain 的 RGB 渲染仍需要 CUDA。

### 七巧板零样本推理

[准备打印件](simulation.md)并[启动 SAM3](#启动-sam3) 后运行。

```bash
alohamini agent run --task tangram --seed 100 --local-model 4B \
  --sam3-url http://127.0.0.1:18300 --viewer
```

## 模型网关

网关需支持 OpenAI Chat Completions 的图像输入和工具调用。需要鉴权时设置 `ALOHAMINI_AGENT_API_KEY`。指令、图像和机器人状态会发送至网关。

以下示例需要[启动 SAM3](#启动-sam3)。将 `MODEL` 换成服务端模型名。网关拒绝 `chat_template_kwargs` 时，加 `--no-chat-template-kwargs`，由服务端控制思考模式。

```bash
alohamini agent run --task reach \
  --agent fast_rua --api-base http://127.0.0.1:48710/v1 --model MODEL \
  --sam3-url http://127.0.0.1:18300
```

| `--agent` | 可用操作 |
|---|---|
| `fast_rua` | 每轮调用一次 `python` 或 `finish`，使用[双臂接口](#fast-rua-运行参数)。 |
| `ora` | 观测、位姿、平移、夹爪、回位、等待和结束。使用 AlohaMini TCP 位姿和 xyzw 四元数，不含 ORA 运动规划器。 |
| `neso` | 双臂观测、绝对或相对运动和夹爪控制。使用固定轴 XYZ 角度和世界坐标系增量，无需启动 Codex 或 MCP 服务。 |

## 原生 Host

在树莓派上[启动 Host](alohamini.md#4-启动树莓派-host) 并启用 `forward`。将 `PI_IP` 和型号换成实际值。在仓库根目录运行以下命令，以只读模式查看状态和图像。

```bash
alohamini agent run --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --task inspect --program examples/agents/observe.py
```

`--camera 角色=相机名` 可重复指定，必须包含 `head`。额外相机需先在 Host 启用。用 Fast-RUA 只读观察时，将 `--program examples/agents/observe.py` 换成 `--local-model 4B --instruction "Describe the scene."`。

### 相机标定与策略调用

三维定位时加 `--calibration calibration.yaml`。文件中使用 Host 相机名，路径相对于 YAML 文件。普通 RGB 相机可用已知平面高度投影，或用两路已标定相机的对应像素三角定位。使用 `forward_d435i` 时，启用 Host RGB-D 流，相机项只填 `extrinsics`。

```yaml
robot_model: alohamini2pro
cameras:
  forward:
    intrinsics: intrinsics/forward.yaml
    extrinsics: extrinsics/forward.yaml
```

`--allow-motion` 仅开放手臂控制。需完成 Host 参考标定，并在 YAML 顶层填入实测的 `table_z_m`、`workspace_min_m`、`workspace_max_m`。后两项是 `base_link` 下的 XYZ 边界，单位为米。双臂均须在范围内。控制器检查关节和 TCP 限位，不提供碰撞规划。回位时保持夹爪开度。

仅脚本、ORA 和 Neso 支持 `--skills skills.json`。启用 Host 控制后，脚本可调用 `robot.run_policy("pick")`。checkpoint 路径相对于 JSON 文件，执行时沿用其 FPS 并校验标定。以下配置每回合限调用一次。

```json
{"pick":{"path":"checkpoints/pick","task":"Pick the blue block","duration_s":3,"max_calls":1}}
```

## 单目深度估计

[安装 Metric3D v2](install.md#metric3d-v2) 后，在 PC 启动服务。

```bash
alohamini perception depth --model metric3d
```

仅脚本、ORA 和 Neso 支持 `--metric3d-url http://127.0.0.1:18644`，可用于仿真或只读 Host。Host 相机需标定。脚本可按像素或目标估计三维位置。

```python
robot.estimate_3d("head", xy=[160, 120])
robot.estimate_3d("head", target="blue")
```

结果带有 `source="metric3d"` 和 `estimated=True`。绝对尺度可能有较大误差，仅供观察。此选项与 `--allow-motion` 互斥。`depth()`、`measure()` 和 `to_world()` 不使用估计深度。

## 回合记录

默认保存到 `~/Alohamini_workspace/runs/agents/`，可用 `--output-dir` 修改。输出的 `record` 指向本次回合目录，包含对话、图像、传感器帧、工具调用、状态和 `result.json`。

仿真自动判定结果。Host 上的 `finish(status="done", ...)` 仅表示模型已结束操作。由操作员对已完成的控制回合评分一次，将 `EPISODE` 换成回合目录，结果选 `success` 或 `failure`。只读回合不能评分。

```bash
alohamini agent score EPISODE --outcome success
```

## Fast-RUA 训练与评估

[单卡 LoRA 微调](../../src/alohamini/agents/fast_rua/README.md#single-gpu-lora)需支持 BF16 的 CUDA 显卡和本地 4B 模型。在 [reach 示例](#fast-rua-本地推理)中加 `--output-dir ~/Alohamini_workspace/runs/agents/teacher`，更换种子采集至少两个成功回合。预留种子 1000 用于评估。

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

[官方基准评估](../../src/alohamini/agents/fast_rua/README.md#official-benchmarks)使用 `alohamini evaluate fast_rua`。其他训练方式见 [SFT](../../src/alohamini/agents/fast_rua/README.md#supervised-fine-tuning) 和 [在线 GRPO](../../src/alohamini/agents/fast_rua/README.md#online-grpo)。

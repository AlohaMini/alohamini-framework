# 机器人智能体

[English](../agents.md) | **简体中文**

[安装智能体依赖](install.md#机器人智能体)后，在 PC 激活 `alohamini`，从仓库根目录运行。默认使用 Fast-RUA 和 EmbodiChain，每次记录一个回合。

| 运行方式 | 参数 | 适用范围 |
|---|---|---|
| 执行示例脚本 | `--program` | EmbodiChain 或 Host，无需模型或 API |
| 采集七巧板示范 | `--expert` | EmbodiChain，无需模型或 API |
| 本地模型推理 | `--local-model` | Fast-RUA，无需 API |
| 调用模型网关 | `--api-base` 和 `--model` | Fast-RUA、ORA、Neso |

如已在其他目录安装 Fast-RUA，加 `--source 目录` 指定源码路径。

## EmbodiChain 仿真

### 脚本演示

`--program` 用仿真画面和深度执行预写脚本，无需加载模型或调用 API。颜色分拣需先[准备积木和收纳框](simulation.md)。

```bash
alohamini agent run --task reach --program examples/agents/reach.py --seed 42 --viewer
alohamini agent run --task push --program examples/agents/push.py --seed 42 --viewer
alohamini agent run --task color-sort --program examples/agents/color_sort.py --seed 42 --viewer
```

任选一条命令运行，回合结束后关闭窗口。去掉 `--viewer` 可无窗口运行。

### 七巧板示范采集

先[准备七巧板打印件](simulation.md)。`--expert` 从指定种子开始，逐个生成并回放示范。`--episodes` 是尝试次数，结束时输出成功数。

```bash
alohamini agent run --task tangram --expert --seed 42 --episodes 10 \
  --output-dir ~/Alohamini_workspace/runs/agents/tangram
```

### 七巧板模型推理

按回合导出并[训练 LoRA](../../src/alohamini/rl/fast_rua/README.md#single-gpu-lora) 后，用原始基座加载适配器。省略 `--lora` 可单独评估基座。

```bash
alohamini agent run --task tangram --seed 100 --local-model 4B \
  --lora ~/Alohamini_workspace/runs/fast_rua/tangram-lora --viewer
```

## Fast-RUA 本地推理

`--local-model` 接受本地权重目录或下表中的名称。按名称选择时，从工作区的 `pretrained/` 读取[已下载的权重](install.md#机器人智能体)。

| `--local-model` | 权重目录 | 用途 |
|---|---|---|
| `4B`、`9B`、`27B` | `Fast-RUA-4B-SFT`、`Fast-RUA-9B-SFT`、`Fast-RUA-27B-SFT` | 监督微调模型 |
| `27B-RL` | `Fast-RUA-27B-RL` | 强化学习模型 |
| `27B-Real` | `Fast-RUA-27B-Real` | 真机任务模型 |

也可写完整版本名，如 `9B-SFT`。同名本地目录需写成 `./9B`。`27B-Real` 不会切换后端或使能真机。

用 4B 模型将右臂末端移到蓝色方块顶面中心上方 7 cm。

```bash
alohamini agent run --task reach --seed 7 \
  --local-model 4B \
  --load-in-4bit --vision-on-cpu --max-turns 5 \
  --instruction "Measure the blue block with robot.measure('blue'). Move the right TCP 7 cm above its top centre with pitch=0, yaw=-90, roll=180. Wait 8 ticks."
```

默认使用 `alohamini` 运行模型。仅在使用独立模型环境时指定 `--model-python`。`--load-in-4bit` 和 `--vision-on-cpu` 可降低显存占用，后者把视觉编码器放到 CPU。模型仅用 CPU 时，去掉这两个参数并加 `--device cpu`。EmbodiChain 的 RGB 渲染仍需要 CUDA。

## 模型网关

将 `MODEL` 替换为网关提供的模型名。网关需兼容 OpenAI Chat Completions 的图像输入和工具调用。需要鉴权时设置 `ALOHAMINI_AGENT_API_KEY`。任务指令、图像和机器人状态会发送至网关。

```bash
alohamini agent run --task reach \
  --agent fast_rua --api-base http://127.0.0.1:48710/v1 --model MODEL
```

| `--agent` | 可用操作 |
|---|---|
| `fast_rua` | 每轮执行一段 Python 或结束回合。可按颜色、像素或框选取目标，使用 [SAM3](https://github.com/roboterax/Fast-RUA/tree/ff50c03655fc18ed111396f810a199d93b56a0b9/examples/eval) 时加 `--sam3-url URL`。 |
| `ora` | 观测、位姿、平移、夹爪、回位、等待和结束。使用 AlohaMini TCP 位姿和 xyzw 四元数，不含 ORA 运动规划器。 |
| `neso` | 双臂观测、绝对或相对运动和夹爪控制。使用固定轴 XYZ 角度和世界坐标系增量，无需启动 Codex 或 MCP 服务。 |

## 原生 Host

在树莓派上[启动 Host](alohamini.md#4-启动树莓派-host) 并启用 `forward`。将 `PI_IP` 和型号换成实际值。默认只读，以下命令查看状态和图像。

```bash
alohamini agent run --backend host \
  --host PI_IP --robot_model alohamini2pro --camera head=forward \
  --task inspect --program examples/agents/observe.py
```

`--camera 角色=相机名` 可重复指定，必须包含 `head`。额外相机需先在 Host 启用。

### 相机标定与策略调用

三维定位时加 `--calibration calibration.yaml`。文件中使用 Host 相机名，路径相对于 YAML 文件。普通 RGB 相机可用已知平面高度投影，或用两路已标定相机的对应像素三角定位。使用 `forward_d435i` 时，启用 Host RGB-D 流，相机项只填 `extrinsics`。

```yaml
robot_model: alohamini2pro
cameras:
  forward:
    intrinsics: intrinsics/forward.yaml
    extrinsics: extrinsics/forward.yaml
```

`--allow-motion` 仅开放手臂控制。需完成 Host 参考标定，并在 YAML 顶层填入实测的 `table_z_m`、`workspace_min_m`、`workspace_max_m`。后两项是 `base_link` 下的 XYZ 边界，单位为米。双臂均须在范围内。控制器检查关节和 TCP 限位，不提供碰撞规划。回位时 Host 保持夹爪开度，仿真会重置夹爪。

在已启用控制的 Host 回合中，加 `--skills skills.json` 可允许 Fast-RUA 调用 `robot.run_policy("pick")`。checkpoint 路径相对于 JSON 文件，执行时沿用其 FPS 并严格校验标定。以下配置每回合限调用一次。

```json
{"pick":{"path":"checkpoints/pick","task":"Pick the blue block","duration_s":3,"max_calls":1}}
```

## 单目深度估计

[安装 Metric3D v2](install.md#metric3d-v2) 后，在 PC 启动服务。

```bash
alohamini perception depth --model metric3d
```

在仿真或只读 Host 的 `agent run` 命令中加 `--metric3d-url http://127.0.0.1:18644`。Host 相机需标定。Fast-RUA 可按像素或目标估计三维位置。

```python
robot.estimate_3d("head", xy=[160, 120])
robot.estimate_3d("head", target="blue")
```

结果带有 `source="metric3d"` 和 `estimated=True`。绝对尺度可能有较大误差，仅供观察。此选项与 `--allow-motion` 互斥。`depth()`、`measure()` 和 `to_world()` 不使用估计深度。

## 回合记录

默认保存到 `~/Alohamini_workspace/runs/agents/`，可用 `--output-dir` 修改。输出的 `record` 指向本次回合目录，包含对话、图像、传感器帧、工具调用、状态和 `result.json`。

仿真自动判定结果。已完成的 Host 控制回合由操作员评分一次，将 `EPISODE` 换成回合目录，结果选 `success` 或 `failure`。只读回合不能评分。

```bash
alohamini agent score EPISODE --outcome success
```

监督微调至少需要两个成功的 Fast-RUA 回合，使用同一后端并核对 `action_contract` 中的夹爪范围等设置一致。导出、SFT、在线 GRPO 和基准评估见 [Fast-RUA 训练与评估](../../src/alohamini/rl/fast_rua/README.md)。

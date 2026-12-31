# AlohaMini-Bench 基准评测（`benchmark2pro`）

[English](../benchmark.md) | **简体中文**

激活 `alohamini` 环境。本基准与具体算法无关，支持任意 AlohaMini 原生 checkpoint（`--policy.path`）或外部自定义 Python 策略（`--policy module:factory`）。真机评测需要已标定并启动的机器人 Host（`<PI_IP>`）；离线评分、白板视觉验收与报表合并可在无硬件时运行。

| 目标 | 命令 | 产出 |
|---|---|---|
| 交互式向导启动（推荐） | `alohamini evaluate --host <PI_IP> --robot_model alohamini2pro --benchmark2pro` | 按步选任务/权重/档位/轮数 + 数据集与汇总表 |
| 查看题卡清单 | `alohamini benchmark list` | 题卡编号、档位、变化轴、时限与布置 |
| 查看内置示范基线 | `alohamini benchmark refs` | 内置 `T_demo`、`L_demo` 与 18 维初始姿态 |
| 导出题卡配置 | `alohamini benchmark export-suite --output cards.yaml` | 独立 YAML / JSON 题卡文件 |
| 计算 T2 白板清除率 | `alohamini benchmark clearance --before a.png --after b.png` | 清除率 `r` 与可选对比图 |
| 离线评分真机/仿真数据集 | `alohamini benchmark score-dataset DATASET --annotations ANN.jsonl --output OUT` | 合并更新 `results.jsonl` + 汇总表 |
| 单卡补录或修正 | `alohamini benchmark add-result OUT --model-name M --card ID --stage S4 ...` | 幂等更新记录并刷新汇总 |
| 合并多模型主表 | `alohamini benchmark report A/results.jsonl B/results.jsonl --xlsx-output all.xlsx` | Markdown、JSON 与三表 Excel |

## 评测套件（`benchmark2pro-v1`）

`benchmark2pro-v1` 包含 6 大任务共 **36 张通用题卡**（每任务 `L0=3` 分布内、`L1=2` 轻度 OOD、`L2=1` 强 OOD）与 **4 张语言语义（`S`）题卡**（`T1-S-01`、`T1-S-02`、`T5-S-01`、`T5-S-02`）。各任务的 `T_demo`、活跃关节 `L_demo` 与 18 维初始姿态内置在 `src/alohamini/benchmark/assets/demo_refs_v1.json`，运行时自动加载。

| 任务 | 名称 | 核心能力 | 活跃关节组（DoF） | `T_demo` | `H_max` | `L_demo` | 初始升降 | 题卡 |
|---|---|---|---|---:|---:|---:|---:|---|
| `T1` | pickup（桌面抓放） | 基础能力 | `arm_left`, `arm_right`（7） | 5.6 s | 45 s | 4.0453 | `569.8 mm` | 6 + 2 `S` |
| `T2` | 白板擦除 | 主动感知 | `arm_left`, `arm_right`, `lift_axis`（8） | 29.0 s | 60 s | 9.1332 | `0.0 mm` | 6 |
| `T3` | 七巧板插装 | 精细操作 | `arm_left`, `arm_right`（7） | 48.4 s | 90 s | 20.3860 | `592.6 mm` | 6 |
| `T4` | 移动抓取 | 移动与环境变化 | `arm_left`, `arm_right`, `base`（16） | 46.9 s | 90 s | 14.9468 | `0.0 mm` | 6 |
| `T5` | 双臂积木 | 任务理解 | `arm_left`, `arm_right`（14） | 17.8 s | 90 s | 19.8740 | `599.6 mm` | 6 + 2 `S` |
| `T6` | 杯架挂杯 | 空间感知 | `arm_left`, `arm_right`, `lift_axis`（8） | 20.5 s | 60 s | 5.7963 | `299.8 mm` | 6 |

路程指标第 2 版优先使用状态字段的单位，缺失时读取 `meta/alohamini.json` 中的 `state_units`。在 Host 坐标下，双臂和夹爪的变化量除以 100，包括两侧的 `shoulder_lift`。独立升降轴的毫米位移除以 600。逐帧计算活跃关节组的欧氏范数并累加，汇总后再舍入。

`L_actual` 和 `L_demo` 须使用同一版本。重算历史轨迹时，从标注副本中移除这两个字段，保留原计时和判定，用 `score-dataset` 输出到独立目录。使用 `--refs` 前，先用 `calibrate-demo` 重标自定义基准。

支持按单个任务、单个档位或指定题卡分次评测，随时按 `q` 保存退出，指向同一输出目录自动合并或续测。

## 真机交互式评测（推荐）

启动交互式向导：

```bash
alohamini evaluate --host <PI_IP> --robot_model alohamini2pro --benchmark2pro
```

启动向导在加载权重和连接机器人前按步引导（命令行已传入的参数会自动跳过）：

1. **任务范围**：单选或多选 `T1`–`T6`、`d`（桌面 3 任务）或 `a`（全部 6 任务）。
2. **策略 / 权重**：扫描 `~/Alohamini_workspace/runs/` 下的本地权重（含 `checkpoint-ema` 及算法/数据集/动作维标识）与 `~/Alohamini_workspace/logs/` 下的已保存清单，并按所选任务自动匹配对应数据集权重；支持 `d` 按数据集筛选、`/关键词` 过滤、`all` 展开全部，或多任务时输 `m` 按任务逐一选权重（自动保存 `<输出目录>/run_manifest.json`）。
3. **难度档位**：可选 `all`、`std`（仅通用 `L0`/`L1`/`L2`，供无语言输入策略跳过 `S` 卡）或任意组合（如 `L0`、`L0 L1`）。
4. **重复轮数 `K`**：筛选回车默认 `1`，正式评测 `Mean ± SD` 可填 `2` 或 `3`。

随后自动推导默认策略名与输出目录（`~/Alohamini_workspace/logs/bench_<策略名>`；若目录已有同模型完成记录会自动询问续测），并展示【本次评测计划】（含生效推理参数与训练词表提示）：直接回车启动，输入 `e` 可现场修改策略名、输出目录或推理参数覆盖（如 `n_action_steps` / `te` / `fixed` / `fixed_current`），输入 `n`/`q` 取消。

**运行与现场判定：**

- **18 维自动复位与计时**：`--auto-reset`（默认开启，`--no-auto-reset` 关闭）在**每回合推理开始前**平滑归位整机 18 维（双臂、升降与底盘速度 `x.vel/y.vel/theta.vel = 0.0`）至当前任务内置初始姿态（可用 `--benchmark-init-pose` 覆盖）。静态 `--fixed-dimensions` 覆盖对应复位轴，`--fixed-current` 在复位完成后绑定。回合耗时 `T_actual` 仅统计策略控制循环。
- **快捷键与逐项判定**：回合中按 `Enter` / `Space`（或 `Ctrl+C`）完赛停表，按 `x` / `Esc` 安全急停。回合结束后按向导逐项回车确认：阶段（`0`–`4`、`x` 安全事故、`redo` 作废重跑）、完成件数（仅多目标 `T3`/`T4`/`T5` 在 `S2`/`S3` 时询问）、任务违约次数（回车=`0`）及本回合抓滑重抓次数（回车=夹爪自动检测值）。

| 任务 | `S1`（10 分） | `S2`（25 分） | `S3`（50 分） | `S4`（70–100 分） |
|---|---|---|---|---|
| `T1` | 末端进入抓取区域 | 稳妥抓起并抬升 `>= 3 cm` | 转运至白盘正上方 | 稳妥放入白盘静置 `>= 2 s` |
| `T2` | 升降对准笔迹 `+/- 5 cm` | 板擦稳定贴合白板 | 贴板擦拭且 CV `< 85%` | CV 字迹清除率 `>= 85%` |
| `T3` | 接近第一枚待插拼块 | 稳妥抓起拼块 | 至少 1 枚齐平入槽（`k/K`） | 全部拼块入槽且零碰脱 |
| `T4` | 底盘驶入目标 `35 cm` 内 | 下探并稳妥抓起地面物 | 转运至收纳盒上方（`k/K`） | 全部目标物稳妥入盒 |
| `T5` | 对应臂接近目标积木 | 稳妥抓起目标积木 | 至少 50% 正确入篮（`k/K`） | 全部按指令入对篮且零误放 |
| `T6` | 升降对准目标挂杆高度 | 夹持杯柄并提起 | 杯柄对准并套入挂杆 | 松爪撤回后稳挂 `>= 2 s` |

所有任务 `S0`（`0` 分）表示未有效启动或远离目标。

## 命令行直跑与多权重清单

需要固定参数复跑或脚本调用时，可直接传入参数（省略项仍由向导补问）：

```bash
alohamini evaluate --host <PI_IP> --robot_model alohamini2pro \
  --policy.path ~/Alohamini_workspace/runs/my_policy/checkpoint \
  --device cuda --fps 30 --benchmark2pro \
  --model-name MyPolicy --benchmark-tasks T1 T2 T3 --benchmark-tiers L0 L1 L2 \
  --benchmark-repeats 1 --benchmark-output ~/Alohamini_workspace/logs/bench_MyPolicy
```

- **常用参数**：`--policy module:factory`（外部策略）、`--benchmark-tasks`、`--benchmark-tiers`、`--benchmark-cards`、`--benchmark-desktop-only`、`--benchmark-no-semantic`（无语言策略跳过 `S` 卡）、`--benchmark-order card|round`、`--benchmark-resume`（跳过已完成轮次）。
- **单任务独立权重**：分任务运行并共用同一 `--benchmark-output` 与 `--model-name` 会自动合并；如需一条命令跨任务切换权重（或按任务定制 `fixed_dimensions` / `fixed_current` / `initial_pose`），使用 `--benchmark-manifest <file>` 传入多任务清单（交互模式 `m` 自动生成同格式 `run_manifest.json`）：

```json
{
  "model_name": "MyPolicy",
  "defaults": { "device": "cuda", "n_action_steps": 1 },
  "tasks": {
    "T1": { "checkpoint": "~/Alohamini_workspace/runs/t1/checkpoint", "fixed_dimensions": ["lift_axis"] },
    "T6": { "checkpoint": "~/Alohamini_workspace/runs/t6/checkpoint" }
  }
}
```

## 非交互模式与离线计分

启用 `--benchmark-non-interactive` 时必须显式传入 `--policy`、`--policy.path` 或 `--benchmark-manifest`。安全急停记 `0` 分，`T2` 在退臂后实拍清除率 `>= 85%` 且有有效运动时记 `S4`，其余无自动验收器的回合写入 `<output_dir>/pending_annotations.jsonl`（`"stage": null`）并保留完整轨迹与计时指标。

复核后补填 `"stage": "S0"`–`"S4"`（或对已保存的真机/EmbodiChain 仿真数据集计分）：

```bash
alohamini benchmark score-dataset ~/Alohamini_workspace/datasets/<dataset_name> \
  --annotations ~/Alohamini_workspace/logs/bench_out/pending_annotations.jsonl \
  --output ~/Alohamini_workspace/logs/bench_out --source real
```

结果会与 `<output_dir>/results.jsonl` 中已有任务记录合并，不覆盖旧数据。

## 计分规则

- **干净成功（`S4` 且 `v = 0`）**：`SR = 1`，`Score = 70 + 20 * E_time + 10 * E_path ∈ [70, 100]`，其中 `E_time = clip((H_max - T_actual) / (H_max - T_demo), 0, 1)`，`E_path = min(1, L_demo / L_actual)`。
- **干净失败（`S0`–`S3` 且 `v = 0`）**：`SR = 0`，`Score = Prog% = P_fail ∈ [0, 55]`（`S0=0`、`S1=10`、`S2=25`、`S3=50`；多目标 `S2+` 按 `min(55, 25 + 30 * k / K)`；`T2` 视觉 `S2+` 按 `max(25, min(55, 60 * r))`）。
- **Level-1 任务违约（`v >= 1`）**：`SR = 0`，`Score = min(35, max(0, P_fail - 20 * v))`（`S4` 扣分前基础分 `P_fail = 55`）。
- **Level-2 安全事故（`x`）**：`SR = 0`，`Score = 0`，`Prog% = 0%`。
- **汇总统计**：`EPH = 3600 * N_success / sum(T_actual)`；`K = 1` 报告总 `SR%` 的 95% Wilson 置信区间，`K >= 2` 报告 `Mean ± SD`。

## 白板视觉验收、补录与报表

真机运行 `T2` 会在开跑前与退臂后（安全急停跳过）各抓取一帧无遮挡白板图（相机优先级 `forward`、`head`、`front`、`top`、`cam_high`、`overhead`，可用 `--whiteboard-camera` / `--whiteboard-roi` 指定），对比图存入 `whiteboard_debug/`。

```bash
alohamini benchmark clearance --before start.png --after end.png --debug diff.png

alohamini benchmark add-result ~/Alohamini_workspace/logs/bench_out \
  --model-name MyPolicy --card T1-L0-01 --round 1 --stage S4 --time 12.4

alohamini benchmark report run_a/results.jsonl run_b/results.jsonl \
  --output leaderboard.md --xlsx-output leaderboard.xlsx --json-output leaderboard.json
```

`--benchmark-output` 目录产出：`results.jsonl`、`pending_annotations.jsonl`（如有）、`run_manifest.json`（多权重交互模式自动保存）、`summary.csv`、`summary.md`、`summary.xlsx`（工作表：`题卡`、`实验记录`、`结果汇总`）与 `whiteboard_debug/`。录制轨迹按 LeRobot v3 保存在 `~/Alohamini_workspace/datasets/<dataset_name>/`，题卡映射写入 `meta/benchmark2pro.json`。

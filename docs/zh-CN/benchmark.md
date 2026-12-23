# AlohaMini-Bench 基准评测（`benchmark2pro`）

[English](../benchmark.md) | **简体中文**

运行前先激活 `alohamini` 环境。真机评测需要已标定并启动的机器人 Host 与原生策略 checkpoint（或自定义 `--policy module:factory`）。离线数据集评分、白板视觉验收与多模型汇总导出不依赖机器人硬件。

| 目标 | 命令入口 | 产出 |
|---|---|---|
| 真机逐卡运行标准化评测 | `alohamini evaluate --benchmark2pro ...` | LeRobot v3 评估数据集 + `results.jsonl` / `summary.{csv,md,xlsx}` |
| 查看冻结的 36+4 题卡清单 | `alohamini benchmark list` | 题卡编号、难度档位、变化轴、时限与布置要求 |
| 查看内置官方 `T_demo` / `L_demo` | `alohamini benchmark refs` | 仓库内置示范参考表（`assets/demo_refs_v1.json`） |
| 导出题卡到 YAML / JSON | `alohamini benchmark export-suite --output cards.yaml` | 可便携复用的题卡配置文件 |
| 单独计算 T2 白板字迹清除率 | `alohamini benchmark clearance ...` | 清除率 `r` 与可选可视化对比图 |
| 对已录制真机/仿真数据集离线评分 | `alohamini benchmark score-dataset DATASET --annotations ANN.jsonl --output OUT` | 合并更新 `results.jsonl` + `summary.{csv,md,xlsx}` |
| 单卡补录或修正一条评测记录 | `alohamini benchmark add-result OUT --model-name M --card ID --stage S4 ...` | 幂等更新记录并自动刷新汇总表与 Excel |
| 合并多个模型生成对比主表 | `alohamini benchmark report A/results.jsonl B/results.jsonl --xlsx-output all.xlsx` | 汇总 Markdown、JSON 与三表标准 Excel |

## 套件结构（`benchmark2pro-v1`）

`benchmark2pro-v1` 冻结了 6 大任务共 **36 张通用题卡**（每任务固定 `L0=3` 分布内、`L1=2` 轻度 OOD、`L2=1` 强 OOD），另配 **4 张语言语义（`S`）题卡**（`T1-S-01`、`T1-S-02`、`T5-S-01`、`T5-S-02`）用于 VLA / WAM 等语言条件策略，合计 **40 张题卡**。

6 个任务的官方示范基线（`T_demo` 与无量纲活跃关节路径长度 `L_demo`，已从 682 条 30 Hz 官方真机示范轨迹标定）直接固化在 `src/alohamini/benchmark/assets/demo_refs_v1.json` 中，评测与离线计分时自动加载，**使用者无需手动运行 `calibrate-demo`**。

| 任务 | 名称 | 核心考察能力 | 活跃关节组（DoF） | `T_demo` | `H_max` | 内置 `L_demo` | 初始升降 | 题卡配额 |
|---|---|---|---|---:|---:|---:|---:|---|
| `T1` | pickup（桌面抓放） | 基础能力 | `arm_left`, `arm_right`（7） | 5.6 s | 45 s | 3.1473 | `569.8 mm` | 6 + 2 `S` |
| `T2` | 白板擦除 | 主动感知 | `arm_left`, `arm_right`, `lift_axis`（8） | 29.0 s | 60 s | 8.2993 | `0.0 mm` | 6 |
| `T3` | 七巧板插装 | 精细操作 | `arm_left`, `arm_right`（7） | 48.4 s | 90 s | 16.5359 | `592.6 mm` | 6 |
| `T4` | 移动抓取 | 移动与环境变化 | `arm_left`, `arm_right`, `base`（16） | 46.9 s | 90 s | 11.8122 | `0.0 mm` | 6 |
| `T5` | 双臂积木 | 任务理解 | `arm_left`, `arm_right`（14） | 17.8 s | 90 s | 16.2136 | `599.6 mm` | 6 + 2 `S` |
| `T6` | 杯架挂杯 | 空间感知 | `arm_left`, `arm_right`, `lift_axis`（8） | 20.5 s | 60 s | 4.9210 | `299.8 mm` | 6 |

- 仅测桌面 3 任务（`T1`、`T3`、`T5`，18 张通用 + 4 张语义）时加 `--benchmark-desktop-only`。
- 评测无语言条件的策略（如 ACT）时加 `--benchmark-no-semantic` 自动跳过 `S` 语义卡。

## 真机在线评测流程

### 单任务快速筛选（`K = 1`）

```bash
alohamini evaluate \
  --host 192.168.2.2 \
  --robot_model alohamini2pro \
  --policy.path ~/Alohamini_workspace/runs/act_pickup/checkpoint \
  --device cuda --fps 30 \
  --benchmark2pro \
  --model-name ACT \
  --benchmark-tasks T1 \
  --benchmark-no-semantic \
  --benchmark-output ~/Alohamini_workspace/logs/bench_ACT
```

### 正式多轮重复评测（`K = 2` 或 `3`，输出 `Mean ± SD`）

```bash
alohamini evaluate \
  --host 192.168.2.2 \
  --robot_model alohamini2pro \
  --policy.path ~/Alohamini_workspace/runs/smolvla_all/checkpoint \
  --device cuda --fps 30 \
  --benchmark2pro \
  --model-name SmolVLA \
  --benchmark-tasks T1 T2 T3 \
  --benchmark-repeats 3 \
  --benchmark-order card \
  --benchmark-output ~/Alohamini_workspace/logs/bench_SmolVLA
```

- `--benchmark-repeats K` 控制每张题卡重复测试轮数（`round_index = 1..K`）。
- `--benchmark-order card`（默认）会把当前题卡连续测完 `K` 轮再换下一张卡，减少频繁更换桌面道具；`--benchmark-order round` 为整轮交错顺序。
- 交互模式下如果未传 `--benchmark-tasks`、`--benchmark-cards`、`--benchmark-desktop-only` 或 `--benchmark-suite`，启动后会弹出任务范围选择器，不会盲目从 T1 一直跑到 T6。

### 多任务与多模型切换方式

- **多任务统一权重（SmolVLA / π0.5 / OpenWAM）**：一次启动只加载一次模型，每切换题卡自动更新 `policy.task`、自动切换至对应任务的内置数据集初始姿态，并在跨越物理任务（如 `T1 -> T3`）时暂停提示换工位。
- **单任务独立权重（如 ACT 每任务一个 checkpoint）**：支持两种方式：
  1. **单命令清单切换（`--benchmark-manifest run.json`）**：在一份 JSON 里为 `T1`–`T6` 分别声明 `checkpoint`、`fixed_dimensions`、`fixed_current`、`n_action_steps` 或自定义 `initial_pose`。切任务时自动关闭旧模型释放显存、加载新任务 checkpoint、校验标定并归位到新任务数据集初始姿态：
     ```json
     {
       "model_name": "ACT",
       "defaults": { "device": "cuda", "n_action_steps": 1, "temporal_ensemble_coeff": 0.01 },
       "tasks": {
         "T1": {
           "checkpoint": "~/Alohamini_workspace/runs/act_pickup/checkpoint",
           "fixed_dimensions": ["lift_axis"],
           "fixed_current": ["arm_right", "base"]
         },
         "T6": {
           "checkpoint": "~/Alohamini_workspace/runs/act_mugrack/checkpoint",
           "fixed_current": ["arm_right", "base"]
         }
       }
     }
     ```
     ```bash
     alohamini evaluate --host 192.168.2.2 --robot_model alohamini2pro \
       --benchmark2pro --benchmark-manifest run.json \
       --benchmark-no-semantic \
       --benchmark-output ~/Alohamini_workspace/logs/bench_ACT
     ```
  2. **分任务运行并合并**：每个任务单独执行一条命令，指向**同一个 `--benchmark-output` 和相同的 `--model-name`**，程序自动按 `(model_name, round_index, card_id)` 幂等合并，不覆盖旧任务。
- **跨模型对比排行榜**：各模型可使用不同 `--model-name` 写入同一个 `--benchmark-output`，或分别评测后用 `alohamini benchmark report` 一键合并出多模型总表。

### `alohamini evaluate` 基准参数一览

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--benchmark2pro` | 关闭 | 启用 benchmark2pro 逐卡评测、轨迹指标提取与自动汇总 |
| `--model-name NAME` | checkpoint 目录名 | 报告与 Excel 主表中的策略名称 |
| `--benchmark-tasks T1 ...` | 交互选择 | 指定评测任务（`T1`–`T6`） |
| `--benchmark-tiers L0 ...` | 全部 | 指定难度档位（`L0`、`L1`、`L2`、`S`） |
| `--benchmark-cards ID ...` | 全部 | 仅测指定题卡（如 `T1-L0-01 T1-L0-02`） |
| `--benchmark-no-semantic` | 关闭 | 跳过语言语义 `S` 题卡（无语言模型推荐开启） |
| `--benchmark-desktop-only` | 关闭 | 仅测桌面 3 任务（`T1`、`T3`、`T5`） |
| `--benchmark-repeats K` | 交互启动询问（非交互默认 `1`） | 每卡重复轮数（`K >= 2` 自动统计 `Mean ± SD`）；交互模式未传参时启动会直接询问 |
| `--benchmark-order` | `card` | 重复顺序：`card`（逐卡连测）或 `round`（整轮交错） |
| `--auto-reset` / `--no-auto-reset` | `--auto-reset` | **每回合（含第 1 轮）**推理启动前调用 `alohamini.fixed.restore()` 平滑复位双臂与升降轴至本任务数据集初始姿态，确保先复位再开推理 |
| `--benchmark-init-pose FILE/JSON` | 内置数据集姿态 | 可选自定义初始复位姿态（按任务 `T1`–`T6` 或扁平关节字典），覆盖内置第 0 帧初始姿态 |
| `--benchmark-manifest FILE` | 无 | 可选多任务多 checkpoint 清单 JSON，一条命令自动切换任务权重与固定维度 |
| `--benchmark-resume` | 关闭 | 断点续测：自动跳过 `results.jsonl` 与 `pending_annotations.jsonl` 中已记录的 `(model_name, round_index, card_id)` |
| `--benchmark-non-interactive` | 关闭 | 非交互模式；绝不伪造 `S4` 或 `S2` 分数（详见下文） |
| `--benchmark-output DIR` | 工作区日志目录 | 评测结果与白板调试图输出目录 |
| `--benchmark-suite FILE` | 内置 40 卡 | 自定义题卡 YAML/JSON |
| `--benchmark-refs FILE` | 内置基线 | 可选覆盖 `demo_refs.json` |
| `--whiteboard-camera NAME` | 自动（优先 `forward`） | T2 白板视觉判定所用相机 |
| `--whiteboard-roi x,y,w,h` | 全图 | T2 白板可选裁剪区域 |

### 现场快捷键与回合判定语法

#### 回合运行中
- **`Enter` / `Space`（或 `Ctrl+C`）**：任务完成后立即提前停表，确保 `T_actual`、`E_time` 与 `EPH` 反映真实完赛速度，不必干等到 `H_max`。
- **`x` 或 `Esc`**：触发安全急停，判定默认提示为 Level-2 安全事故 `x`。

#### 回合结束后（逐项填入式向导）
每回合结束后，终端会先打印**当前任务专属的 `0`–`4` 阶段含义表**，然后逐项按 Enter 确认（所有可选项均带默认值，直接回车即可）：

1. **阶段（`①`）**：输入 `0`、`1`、`2`、`3`、`4`（或 `s0`–`s4`）；遇安全事故输入 `x`（立即结束记 0 分）；道具摆错等无效回合输入 `redo`（立即作废重跑）。`T2` 若 CV 已测出 `>= 85%`，直接回车即确认 `4`。
2. **完成目标件数（仅多目标任务 `T3`/`T4`/`T5` 且阶段为 `2` 或 `3` 时出现）**：填 `0`–`K`，或直接回车跳过。
3. **任务违约次数**：抓错颜色/碰翻无关干扰物的次数，无违约直接回车（默认 `0`）。
4. **本回合内抓滑重抓次数（`S0` 与 `T2` 自动跳过）**：直接回车沿用夹爪周期自动检测值，或手动填整数覆盖。该项统计的是**本回合内抓滑重抓次数，不是重复测几轮**（重复多轮请在启动提示输入轮数或加 `--benchmark-repeats K`）。

熟悉老式单行写法的用户仍可在第 ① 步直接输入 `s4 v=1`、`4 v=1`、`s3 k=2/3` 一行完成判定。

#### 六大任务 `S0`–`S4` 判定对照表（所有任务 `S0 = 0 分` 表示未有效启动或远离目标）

| 任务 | `S1`（10 分） | `S2`（25 分） | `S3`（50 分） | `S4`（70–100 分） |
|---|---|---|---|---|
| `T1` | 末端进入目标碗/物体抓取区域 | 稳妥抓起目标物体并抬升 `>= 3 cm` | 平稳转运至白盘正上方 | 稳妥释放于白盘内并静置 `>= 2 s` |
| `T2` | 躯干升降对准笔迹区域 `+/- 5 cm` | 板擦与白板表面持续稳定贴合 | 贴板擦拭但 CV 清除率 `< 85%` | CV 判定全部目标字迹清除率 `>= 85%` |
| `T3` | 末端接近第一枚待插拼块 | 稳妥抓起并提起目标拼块 | 至少 1 枚拼块齐平入槽（按 `k/K` 计分） | 全部剩余拼块齐平入槽且未碰脱预放件 |
| `T4` | 全向底盘驶入目标 `35 cm` 内 | 机械臂下探并稳妥抓起地面物体 | 转运物体至收纳盒上方（按 `k/K` 计分） | 全部目标物体稳妥落入指定收纳盒 |
| `T5` | 对应臂/双臂接近有效目标积木 | 稳妥抓起目标积木 | 至少 50% 积木正确入篮（按 `k/K` 计分） | 全部积木按指令规则入对篮且零误放 |
| `T6` | 躯干升降对准目标挂杆高度 | 稳妥夹持杯柄并将杯子提起 | 杯柄准确对准并套入目标挂杆 | 松爪撤回后杯子稳固悬挂 `>= 2 s` |

### 自动归位与「先复位、后推理」执行顺序

- 默认开启 `--auto-reset`。6 大官方任务的 **18 维整机第 0 帧中位数初始姿态**（`arm_left` 7 维 + `arm_right` 7 维 + 底盘速度 `x.vel/y.vel/theta.vel = 0.0` + `lift_axis.height_mm` 1 维，且 `T2` 负偏移已安全钳位至 `0.0 mm`）已内置在 `assets/demo_refs_v1.json`。
- **从第 1 轮开始，每一回合（含重复轮、`redo`、跨任务首轮）**在确认安全按 Enter 后，严格按如下顺序执行：
  1. `_reset_robot_to_initial()` 调用 `alohamini.fixed.restore(..., timeout_s=60.0)` 平滑归位双臂与升降并将底盘速度归零稳态保持（`stop_owned_robot()`）；
  2. 复位完全结束后，才绑定 `--fixed-current`（确保锁定在归位后的本任务初始姿态而非上电/上一任务的残留姿态）、拍摄 T2 开始前无遮挡白板图、调用 `dataset.begin_episode()` 并启动 `run_evaluation()`（`policy.reset()` 与 `select_action()`）；
  3. 推理启动后，底盘在移动任务（`T4`）中正常自由行驶，除非显式通过 `--fixed-dimensions`/`--fixed-current` 锁定；
  4. 回合计时 `T_actual` 精确框定在 `run_evaluation()` 控制循环首尾（`on_episode_start` 至 `on_episode_end`），绝不把预备归位或收尾耗时混入 `real_time`、`E_time` 或 `EPH`。
- 若自动复位失败：非交互模式直接中止并报错（绝不在未验证姿态下盲开推理）；交互模式会提示选择重试（`r`）、手动归位后继续、跳过（`s`）或退出（`q`）。`T2` 触发安全急停（`x` / `Esc`）后会自动跳过退臂动作以保安全。
- 可用 `--benchmark-init-pose` 覆盖内置初始姿态，或用 `--no-auto-reset` 关闭自动归位。

## 非交互模式与离线复核计分

传入 `--benchmark-non-interactive` 时遵循严格客观原则：

1. 若由仿真或外部脚本提供 `judge_fn`，直接使用其客观判定结果计分；
2. 触发安全急停时自动记为 Level-2 安全违约（`SR=0, Score=0`）；
3. `T2` 白板任务在退臂后实时拍照测得 `clearance >= 0.85` **且**活跃关节存在真实运动（`L_actual > 1e-3`）时，客观自动记为 `S4`；
4. **其余所有无客观验收器的回合**（包括无物理验收器的 `T1`/`T3`–`T6`，以及 `T2` 中 `clearance < 0.85` 或零动作回合）**绝不伪造 `S4` 或 `S2` 分数**，而是将真实轨迹耗时、路径长度、夹爪重试与 `clearance_ratio` 写入 `<output_dir>/pending_annotations.jsonl`（`"stage": null, "status": "pending_judgment"`）。

人工复核视频/现场后（或对 EmbodiChain 仿真数据集统一计分）：

1. 在 `pending_annotations.jsonl`（或新建标注 JSONL）中补填 `"stage": "S0"`–`"S4"`（以及可选违约数/完成件数）；
2. 运行离线计分命令：

```bash
alohamini benchmark score-dataset ~/Alohamini_workspace/datasets/<dataset_name> \
  --annotations ~/Alohamini_workspace/logs/bench_out/pending_annotations.jsonl \
  --output ~/Alohamini_workspace/logs/bench_out \
  --source real
```

- 仍为 `"stage": null` 的条目会显式报错拒绝，绝不会默认填成 `S4`；
- 可选字段（`t_actual_s`、`l_actual`、`l_demo`、`retries` 等）若为 JSON `null`，会自动安全回退至 Parquet 轨迹实测指标与内置参考基线；
- 写入 `<output_dir>/results.jsonl` 时会保留并合并同目录下已有的其他任务评分记录（例如自动计分通过的 `T2` 记录），不会覆盖丢失。

## 计分公式与统计指标

- **干净成功（`S4` 且 `v = 0`）**：
  - `SR = 1`，`Prog% = 100%`
  - `E_time = clip((H_max - T_actual) / (H_max - T_demo), 0, 1)`
  - `E_path = min(1, L_demo / L_actual)`（按活跃关节归一化轨迹路程计算）
  - `Score = 70 + 20 * E_time + 10 * E_path ∈ [70, 100]`
- **干净失败（`S0`–`S3` 且 `v = 0`）**：
  - `SR = 0`，`Score = Prog% = P_fail ∈ [0, 55]`
  - 单目标基础分：`S0 = 0`、`S1 = 10`、`S2 = 25`、`S3 = 50`（`S4` 违约扣分前基础分 `55`）
  - 多目标（`T3`/`T4`/`T5`，`S2+` 且填 `k`）：`min(55, 25 + 30 * k / K)`
  - 白板（`T2`，`S2+` 且有清除率 `r`）：`max(25, min(55, 60 * r))`
- **Level-1 任务违约（`v >= 1` 且无安全事故）**：
  - `SR = 0`，`Score = min(35, max(0, P_fail - 20 * v))`（严格低于干净 `S3` 与干净 `S4`）
- **Level-2 安全事故（`x`）**：
  - `SR = 0`，`Score = 0`，`Prog% = 0%`
- **吞吐率与区间估计**：
  - `EPH = 3600 * N_success / sum(T_actual)`（每小时有效完成次数）
  - 单轮（`K = 1`）：报告 `SR%` 的 95% Wilson 置信区间
  - 多轮（`K >= 2`）：按轮次与逐题卡自动报告 `Mean ± SD`

## T2 白板视觉清除率验收

真机运行 `T2` 时会在回合启动前（待机无遮挡）与回合结束退臂后分别抓取实时画面（通过 `_pick_camera_name` 按 `forward` / `head` / `front` / `top` / `cam_high` / `overhead` 优先级选相机），使用 CIE Lab 亮度与色度差加自适应阈值计算抗光照偏移的字迹清除率（`r >= 0.85` 达标 `S4`），并将前后对比图保存至 `<output_dir>/whiteboard_debug/`。

也可独立调用命令行验证：

```bash
# 直接对比两张前后图像（适用任意数据集或实时抓拍）
alohamini benchmark clearance --before start.png --after end.png --debug diff.png

# 从旧版 alohamini-episodes 回合目录读取首末帧（LeRobot v3 数据集请直接使用 score-dataset）
alohamini benchmark clearance --episode-dir ~/Alohamini_workspace/datasets/t2_eval/episodes/episode_000000 --debug diff.png
```

## 单卡补录、多模型汇总与输出目录结构

### 单卡补录或修正记录

```bash
alohamini benchmark add-result ~/Alohamini_workspace/logs/bench_out \
  --model-name ACT --card T1-L0-01 --round 1 --stage S4 \
  --time 12.4 --path-length 3.6 --retries 0
```

### 合并多模型输出 Markdown 与三表 Excel

```bash
alohamini benchmark report \
  ~/Alohamini_workspace/logs/bench_ACT/results.jsonl \
  ~/Alohamini_workspace/logs/bench_SmolVLA/results.jsonl \
  --output ~/Alohamini_workspace/logs/leaderboard.md \
  --xlsx-output ~/Alohamini_workspace/logs/leaderboard.xlsx \
  --json-output ~/Alohamini_workspace/logs/leaderboard.json
```

### `--benchmark-output` 目录产出说明

| 文件 / 目录 | 内容 |
|---|---|
| `results.jsonl` | 真值级逐回合评分记录（按 `(model_name, round_index, card_id)` 唯一） |
| `pending_annotations.jsonl` | 非交互模式尚未人工复核的待标注回合（`stage: null`） |
| `summary.csv` | 扁平化逐回合数据表，方便脚本二次分析 |
| `summary.md` | 论文与看板可直接复用的 Markdown 汇总主表（SR%、Score、Prog%、EPH、CI / Mean ± SD） |
| `summary.xlsx` | 零外部依赖生成的三工作表标准 Excel（`题卡`、`实验记录`、`结果汇总`） |
| `whiteboard_debug/` | T2 白板前后帧与字迹掩码对比图 |

同时，评测过程录制的完整真机轨迹与视频会以 LeRobot v3 格式保存在 `~/Alohamini_workspace/datasets/<dataset_name>/`，并在 `meta/benchmark2pro.json` 中记录每个回合对应的题卡编号与轮次溯源。

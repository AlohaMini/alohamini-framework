# 仿真

[English](../simulation.md) | **简体中文**

以下命令均在仓库根目录的 `alohamini` 环境中执行（`alohamini-robotwin` 使用 `alohamini_robotwin`）。环境安装见[仿真环境安装](install.md#4-仿真)，策略训练见[训练手册](training.md)。所有输出目录和 `.mp4` 录屏路径须为新建路径。

## EmbodiChain

`alohamini sim` 基于固定底盘的 `alohamini2pro` 运行桌面任务（物理 300 Hz，控制 30 Hz）。

### 任务与打印件套件

| 任务 | 目标 |
| --- | --- |
| `reach` | 右爪保持起始开度，将 TCP 移到蓝色方块顶面上方 7 cm，方块位移不超过 6 mm。 |
| `push` | 将蓝色方块完整推入橙色目标区。 |
| `color-sort` | 按筐内样例颜色分拣 1–4 块积木，支持单臂、双臂和桌面交接。 |
| `mug-tree` | 在降高桌面夹持红杯壁，按需升起升降轴（内置脚本演示 `300 → 450 mm`），将杯耳挂到杯架挂钩上后归位。 |
| `tangram` | 左臂依次将圆形、五边形、方形拼块旋转并放入对应凹槽。 |

按需准备 3MF 打印件，默认存放在 `$ALOHAMINI_WORKSPACE/simulation/embodichain/printed-assets`（可用 `--asset-dir` 指定；`mug-tree` 已内嵌资产，也可用 `--mug-tree` + `--mug` 覆盖）：

| 参数 | 作品 | 打印规格 |
| --- | --- | --- |
| `--tangram` | [蒙特梭利宝宝形状配对盒](https://makerworld.com.cn/zh/models/2762435-meng-te-suo-li-bao-bao-xing-zhuang-pei-dui-he#profileId-3211362) | 0.2 mm 层高、2 层墙、15% 填充，底板长 235 mm |
| `--blocks` | [早教益智积木](https://makerworld.com.cn/zh/models/856263-zao-jiao-yi-zhi-ji-mu#profileId-859550) | 12 款积木 |
| `--basket` | [可堆叠收纳框（国际站）](https://makerworld.com/en/models/2207164-stackable-box-flat-bottom-with-cutouts-more-practi#profileId-3701453) | 大号 230 × 150 × 85 mm（80 mm 不兼容） |
| `--mug-tree` + `--mug` | 仓库内置（`assets/mug_tree/`，可选自定义覆盖） | 杯架 `150 × 150 × 312 mm`，杯子 `122 × 82 × 95.5 mm` |

```bash
# 首次准备打印件（仅 color-sort / tangram 需要）
alohamini sim prepare-assets --tangram Shape_shorter_Coloured.3mf \
  --blocks 早教益智大块积木.3mf --basket 收纳框v大号.3mf

# 最简启动（适用于 reach / push / color-sort / mug-tree / tangram）
alohamini sim demo color-sort
alohamini sim collect color-sort --episodes 7 --output ~/Alohamini_workspace/datasets/sim_color_sort
alohamini sim collect --recipe examples/simulation/color_sort.json \
  --output ~/Alohamini_workspace/datasets/sim_color_batch

# 一键复现任意已采集数据集中的指定回合（传数据集目录或 meta/simulation.json）
alohamini sim demo --from-dataset ~/Alohamini_workspace/datasets/sim_color_sort --episode 3
```

其余任务均使用相同的 `demo` / `collect` / `generate` 子命令（加 `--headless` 可无窗口运行）。窗口操作：左键或中键拖动旋转，右键拖动平移，滚轮缩放。

**`color-sort` 可选布局参数**（适用于 `demo` / `collect` / `generate`；需要固定随机摆放时可传 `--seed` / `--ordinal`）：

| 参数 | 默认值 | 可选值 |
| --- | --- | --- |
| `--regime` | `mix` | `mix`（每 7 回合轮换全部 7 种）、`same_side_pair`、`multi_round`、`single_side`、`handover_r2l`、`handover_l2r`、`single_cross`、`crossed_swap` |
| `--prefill` | `mixed` | `mixed`（每筐 2–4 块样例）或 `single`（每筐 1 块） |
| `--basket-order` | `fixed` | `fixed`（左绿右蓝）、`swapped` 或 `random` |
| `--handover-blocks` | `3` | `handover_r2l`/`handover_l2r` 的积木数：`3` 或 `2`（同侧长条 + 异色楔块） |
| `--vary-handover` | 关闭 | 交接点沿桌面两轴各偏移 ±2 cm |

### 渲染、录屏与回放

打印件任务在 `BlackStudioBooth` 中渲染，通过 `ALOHAMINI_STUDIO_RENDER_MODE` 切换：
- `baked_fastrt`（默认）：FastRT + DLSS，烘焙 GI 光照贴图与实时阴影。
- `pbr`：OfflineRT + OptiX，全 PBR 材质与四盏柔光箱。
- `baked_rt`：OfflineRT + OptiX，自发光光照贴图。

```bash
alohamini sim demo color-sort --regime handover_r2l --headless --record handover.mp4 --camera front_oblique_3p
ALOHAMINI_STUDIO_RENDER_MODE=pbr alohamini sim demo tangram --headless --record tangram.mp4
alohamini sim demo tangram --replay
```

- `--record FILE.mp4` 录制 30 FPS 物理演示，`--camera` 可选 `front_oblique_3p`（默认）、`behind_3p`、`head`、`left_wrist`、`right_wrist`。
- `--replay`（或 `--recording 目录`）按标定位姿回放与当前机型及资产版本匹配的 v2 实录包。

### 数据采集与批量配方

`collect` 仅保存通过物理校验的成功回合为 LeRobot v3 数据集（30 Hz 动作前观测与本周期目标；可加 `--max-attempts N` 失败重试）。训练时附加 `--dataset.allow_unannotated=true --state=auto`。

| 任务组 | 默认 `--coordinates` | 默认 `--cameras` | 保存字段 |
| --- | --- | --- | --- |
| `color-sort`、`mug-tree` | `host` | `alohamini4` | 18 维 Host `action`/`observation.state`（14 归一化臂爪 + 3 固定底盘速度 + 升降轴：`color-sort` 固定 `600 mm`、`mug-tree` 动态 `300–450 mm`）、15 维 `simulation.qpos`/`simulation.target`，以及四路 640×480 MP4（`forward`、`chest`、`wrist_left`、`wrist_right`） |
| `reach`、`push`、`tangram` | `urdf` | `workspace` | 15 维 URDF `action`/`observation.state`（rad、m）与单路 `workspace` RGB 图像 |

- **Host 坐标（`--coordinates host`）**：指令按参考编码器刻度量化并在 10 个物理子步间线性插值，肩抬与肘屈距折叠限位至少留 2°。插值方式与驱动上限记录在 `meta/simulation.json`。
- **相机标定（`alohamini4` 的 `--camera-rig`）**：
  - 省略：使用随仓库附带的模型默认标定（`models/cameras/`）。
  - `default`：优先加载 `~/Alohamini_workspace/calibration/cameras/`，缺失相机回退到 `models/cameras/`。
  - 目录路径：加载该目录下全部四路已验收的 `intrinsics/<name>.yaml` 与 `extrinsics/<name>.yaml`。
  - 场景 JSON 路径：加载绑定至 `front_camera`、`chest_camera`、`left_camera`、`right_camera` 的标定定义。
- **批量配方（`--recipe`）**：参考 [examples/simulation/color_sort.json](../../examples/simulation/color_sort.json)。每个 `job` 独立落盘，根目录 `manifest.json` 记录 `split`、`weight` 以及可选 `real_sources`（`name`、`path`、左闭右开 `episode_range`）。

### 生成视觉道具与轨迹对照

```bash
alohamini sim gensim services validate
alohamini sim gensim scene generate --image table.png --output generated
alohamini sim scene generated/scene_package.zip --translate 0 0 0 --yaw-deg 0
alohamini sim demo push --visual-usd generated/scene_usd/scene.usda --visual-prim /World/cup
alohamini sim compare-trace samples.csv --phase pulse_12 --output comparison.json
```

- `--visual-usd` 与 `--visual-prim` 可将对齐后的 USD 视觉道具加入物理演示或采集，任务接触仍由内置场景承担。
- `compare-trace` 离线回放一段连续有效真机轨迹（含 `phase`、`elapsed_s`、`frame_fault`、`<关节>.target_rad`、`<关节>.actual_rad`），输出角度误差（度）。

## MuJoCo

### 查看器与交互

```bash
alohamini-mujoco view --window-egl-device 0 --appearance studio \
  --initial-positions '{"vertical_move":0.5}' --paused
alohamini-mujoco view --window-egl-device 0 --scene-config examples/simulation/research.json --paused
```

- 省略 `--window-egl-device 0` 使用桌面默认 OpenGL 设备。`--initial-positions` 使用 URDF 关节名（rad，`vertical_move` 为 `0–0.6` m）。
- `--appearance studio` 为 `alohamini2pro` 启用分部件材质与双灯照明。
- 窗口内的 `Print data`、模型导出与截图保存到 `$ALOHAMINI_WORKSPACE/simulation/viewer/`。

| 操作 | 效果 |
| --- | --- |
| 空格 / 右方向键 / F9 | 播放暂停 / 步进一帧 / 复位 |
| F8 / T / F6 / Tab / Shift+Tab | 碰撞体 / 半透明 / 坐标系 / 显隐左右面板 |
| 左键 / 右键 / Shift+右键拖动 / 滚轮 | 旋转 / 竖直平移 / 水平平移 / 缩放 |
| 右键双击 / 左键双击 | 重设观察中心 / 选中连杆 |
| Ctrl+右键 / Ctrl+Shift+右键 / Ctrl+左键拖动 | 施加空间外力 / 水平外力 / 转矩 |

### 舵机模型与前馈

```bash
alohamini-mujoco view --paused --actuator-profile models/alohamini2pro/config/actuators/arm_stock.json
```

`alohamini-actuators-v1` 按 URDF 关节名配置舵机参数（`kp_Nm_per_rad`、`kd_Nm_s_per_rad`、`friction_Nm`、`peak_effort_Nm`、`velocity_rad_s`、`acceleration_rad_s2`，可选 `delay_s`、`reference_velocity_gain_Nm_s_per_rad`、`gravity_position_gain_rad_per_Nm`、`ki_Nm_per_rad_s`、`integral_effort_limit_Nm`、`integral_deadband_rad`、`integral_period_s`）。

- `--feedforward`：`auto`（默认：实测关节用舵机模型，其余用仿真 PD + 重力/科氏前馈）、`gravity`、`bias`、`none`（动作 JSON 的 `controller.feedforward` 相同）。
- `peak_effort_Nm` 限制瞬时扭矩，URDF `effort` 校核连续负载；启用积分时 `integral_effort_limit_Nm` 须在 `(0, peak_effort_Nm]` 内。

### 自定义桌面场景

```bash
SCENE=examples/simulation/pick_place
EPISODE="$HOME/Alohamini_workspace/simulation/collections/tabletop_01"
alohamini-mujoco view --scene-config "$SCENE/tabletop.json" \
  --task-config "$SCENE/task.json" --trajectory "$SCENE/motion.json" --paused
MUJOCO_GL=egl alohamini-mujoco collect "$SCENE/motion.json" \
  --scene-config "$SCENE/tabletop.json" --task-config "$SCENE/task.json" --output "$EPISODE"
alohamini-mujoco replay "$EPISODE" --view --paused
```

- 场景 JSON 定义位姿（`T_world_object`、`T_world_base`，m/kg）、固定底盘 20 Hz 控制、可选自定义相机和 `mujoco_contact_time_constant_s`。更换布局须匹配轨迹（如 `tabletop_raised.json` + `motion_raised.json`）。
- **交互编辑**：`alohamini-mujoco edit --scene-config ... --task-config ... --output custom.json`——双击物体（`Ctrl+右键` / `Shift` 平移，`Ctrl+左键` 旋转，`F12` 锁轴），在 `Free` 视角按 `F11` 保存 `--camera-name`（默认 `workspace`），按 `F10` 校验并保存。
- **素材目录与无窗口预览**：物体可通过 `"asset": {"id": "blue_cube", "version": 1}` 引用 [catalog.json](../../examples/simulation/pick_place/assets/catalog.json)（可选 `sha256` 锁定，支持 OBJ、贴图、几何/凸包碰撞体与国际单位物性）：

```bash
MUJOCO_GL=egl alohamini-mujoco inspect-scene \
  --scene-config examples/simulation/pick_place/tabletop_asset.json \
  --asset-catalog examples/simulation/pick_place/assets/catalog.json \
  --task-config examples/simulation/pick_place/task.json \
  --camera workspace --preview "$HOME/Alohamini_workspace/simulation/workspace.png"
```

加 `--collisions` 渲染碰撞体，省略 `--preview` 仅校验。

### LIBERO 场景、回放与采集

按[安装文档](install.md#libero-场景与参考数据)解压资产包并设置路径：

```bash
export SIM_ASSETS="$HOME/Alohamini_workspace/simulation/alohamini-mujoco-assets-v1"
export LIBERO_BUNDLE="$SIM_ASSETS/libero_spatial"
export REFERENCE_DATASET="$SIM_ASSETS/reference/task8"
export COLLISION_BUNDLE="$SIM_ASSETS/robot/collision"
export INERTIAL_BUNDLE="$SIM_ASSETS/robot/inertia.json"

# 查看（--task-index 0–9，--reset-index 0–49）与回放（省略 --view 仅校验）
alohamini-mujoco view --window-egl-device 0 --libero-bundle "$LIBERO_BUNDLE" \
  --scene-config examples/simulation/libero_spatial_near.json --task-index 8 --reset-index 0 --paused
alohamini-mujoco replay "$REFERENCE_DATASET" --view --window-egl-device 0 --paused

# 单回合采集（默认三路 128×128、20 Hz，可用 --cameras / --image-size H W 调整）
MUJOCO_GL=egl alohamini-mujoco collect "$REFERENCE_DATASET/trajectory.json" \
  --libero-bundle "$LIBERO_BUNDLE" --scene-config examples/simulation/libero_spatial_near.json \
  --collision-bundle "$COLLISION_BUNDLE" --inertial-bundle "$INERTIAL_BUNDLE" \
  --task-index 8 --reset-index 0 --output "$HOME/Alohamini_workspace/simulation/collections/task8_demo_01"

# 批量采集（0–39 训练，40–49 评估；中断后加 --resume 续跑）
MUJOCO_GL=egl alohamini-mujoco collect --reference "$REFERENCE_DATASET" \
  --recipe examples/simulation/libero_motion_forward.json --reset-indices {0..39} --task-index 8 \
  --libero-bundle "$LIBERO_BUNDLE" --scene-config examples/simulation/libero_spatial_near.json \
  --collision-bundle "$COLLISION_BUNDLE" --inertial-bundle "$INERTIAL_BUNDLE" \
  --output "$HOME/Alohamini_workspace/simulation/collections/task8_batch_01"
```

## ManiSkill 与 RoboTwin

两者均在单 CPU 物理环境下使用同一套场景 JSON：

```bash
alohamini-maniskill view --scene-config examples/simulation/research.json --render-fps 30

conda activate alohamini_robotwin
alohamini-robotwin view --source /path/to/RoboTwin --scene-config examples/simulation/research.json
```

- ManiSkill 默认 60 FPS，Linux X11 混合显卡默认启用隔离窗口（`--window-mode native|isolated`）。
- 两者均支持 `--headless --steps 1000`（默认步长 1 ms）。

## 视频场景重建

`alohamini-video2sim` 使用 LingBot-Map 2.0 从视频重建静态场景，安装、碰撞网格与 Isaac Sim NuRec 预览见 [simulation/video2sim/README.zh-CN.md](../../simulation/video2sim/README.zh-CN.md)。

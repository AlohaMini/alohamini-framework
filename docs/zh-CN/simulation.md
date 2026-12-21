# 仿真

[English](../simulation.md) | **简体中文**

以下命令在仓库根目录执行。默认后端 EmbodiChain 和其他仿真环境的安装步骤见[仿真环境安装](install.md#4-仿真)。

## EmbodiChain 桌面任务

`alohamini sim` 默认使用 EmbodiChain 和平台的 AlohaMini2Pro 模型。在 `alohamini` 环境中运行演示，或无窗口采集成功回合。

```bash
conda activate alohamini
alohamini sim demo reach
alohamini sim demo push
alohamini sim collect push --seed 42 --episodes 2 --output ~/Alohamini_workspace/datasets/sim_push
```

`reach` 保持右爪的起始开度，将工具中心移到蓝色方块顶面上方 7 cm。方块相对起点移动超过 6 mm 即判定失败。`push` 要求整个方块停进橙色目标区。演示加 `--headless` 可无窗口执行同一判定。

**打印件任务。** 从原始 3MF 准备打印件，默认存放在 `$ALOHAMINI_WORKSPACE/simulation/embodichain/printed-assets`。可用 `--asset-dir` 指定其他目录。

| 任务 | 操作 |
| --- | --- |
| `color-sort` | 双臂同步抓起两块积木，按筐内样例的颜色分拣。 |
| `color-sort-handover` | 双臂同步分拣两根长条。右臂把绿色楔形块放到桌面中央，左臂再抓起放进绿筐。 |
| `tangram` | 左臂依次将圆形、五边形、方形拼块放入对应槽位，按需旋转。 |

从下表的 MakerWorld 链接下载 3MF。`tangram` 需要三槽底板和配套拼块，两个分拣任务共用积木和收纳框。已有套件缺少 `wedge.obj` 时，用同一组 `--blocks` 和 `--basket` 重新运行 `prepare-assets`。将命令中的文件名替换为下载路径。

| 参数 | 作品与作者 | 打印配置 |
| --- | --- | --- |
| `--tangram` | [蒙特梭利宝宝形状配对盒](https://makerworld.com.cn/zh/models/2762435-meng-te-suo-li-bao-bao-xing-zhuang-pei-dui-he#profileId-3211362)，Invent Daily | 0.2 mm 层高、2 层墙、15% 填充，底板长 235 mm |
| `--blocks` | [早教益智积木](https://makerworld.com.cn/zh/models/856263-zao-jiao-yi-zhi-ji-mu#profileId-859550)，缪佳波 | 12 款积木 |
| `--basket` | [可堆叠收纳框（国际站）](https://makerworld.com/en/models/2207164-stackable-box-flat-bottom-with-cutouts-more-practi#profileId-3701453)，比个赞 | 大号，230 × 150 × 85 mm。80 mm 高的版本不兼容。 |

```bash
alohamini sim prepare-assets --tangram Shape_shorter_Coloured.3mf \
  --blocks 早教益智大块积木.3mf --basket 收纳框v大号.3mf
alohamini sim demo color-sort
alohamini sim demo color-sort-handover
alohamini sim demo tangram
alohamini sim collect tangram --seed 42 --episodes 2 --output ~/Alohamini_workspace/datasets/sim_tangram
alohamini sim collect color-sort --seed 42 --episodes 2 --output ~/Alohamini_workspace/datasets/sim_color_sort
```

`alohamini sim generate tangram --seed 42 --episodes 2` 可查看两个物理回合的起始布局。用相同的 `--seed` 和 `--ordinal` 可在演示或采集中复现指定布局。示范控制器读取仿真器中的物体位姿，引导抓取和放置。打印件任务均从机型标定规定的折叠姿态启动，双臂和夹爪收回、物体在目标位置稳定后才判定成功。

演示窗口支持左键或中键拖动旋转、右键拖动平移、滚轮缩放。动作完成后可继续检查摆放结果，关闭窗口即退出。采集相机的视角固定。

**渲染与录屏。** 打印件任务默认使用 `baked_fastrt`（FastRT + DLSS）。将 `ALOHAMINI_STUDIO_RENDER_MODE` 设为 `pbr` 或 `baked_rt` 可使用 OfflineRT + OptiX，后者使用预烘焙光照。

```bash
alohamini sim demo color-sort-handover --headless --record handover.mp4 --camera front_oblique_3p
ALOHAMINI_STUDIO_RENDER_MODE=pbr alohamini sim demo tangram --headless --record tangram.mp4
```

`--record` 只用于物理演示，输出到新的 MP4 文件（30 FPS）。`--camera` 可选 `front_oblique_3p`（默认）、`behind_3p`、`head`、`left_wrist` 或 `right_wrist`。

**实录回放。** `alohamini sim demo color-sort --replay` 读取 `$ALOHAMINI_WORKSPACE/simulation/embodichain/printed-assets/color-sort/recording/` 内的单回合包。用 `--recording 目录` 可选择同一任务的其他回合。该模式按记录的位姿播放。回放包须为 v2，机型和模型资源版本须与当前仿真一致。旧包需按原始升降零点重新导出。

采集输出到新的 LeRobot v3 目录。每帧保存动作前的工作区 RGB 图像、15 维实测关节位置、下一控制周期的位置目标。物理仿真频率为 300 Hz，控制与采集频率为 30 Hz。打印件任务的图像为 640×480，`reach` 和 `push` 为 320×240。双臂和夹爪使用弧度，升降使用米。平台训练时使用 `--dataset.allow_unannotated=true --state=auto`。回合种子、坐标定义和成功判定保存在 `meta/simulation.json`。

**生成场景。** 配好上游 GenSim 的模型服务和 Blender 环境后，可从桌面照片生成场景，与 AlohaMini 一起查看。支持 USD、USDZ 与 GenSim 场景包。可用 `--translate X Y Z`（米）和 `--yaw-deg` 对齐场景。

```bash
alohamini sim gensim services validate
alohamini sim gensim scene generate --image table.png --output generated
alohamini sim scene generated/scene_package.zip
```

要把已对齐场景中的物品加入物理示范或采集画面，在物理演示命令或 `collect` 后加 `--visual-usd generated/scene_usd/scene.usda --visual-prim /World/cup`，将 prim 替换为该物品在 USD 中的实际路径。物品使用场景中原有的位姿和外观，任务接触由内置桌面和方块承担。

**仿真与真机对照。** 离线回放真机关节目标，输出仿真位置与实测反馈的角度误差。

```bash
alohamini sim compare-trace samples.csv --phase pulse_12 --output comparison.json
```

选择反馈有效的一段连续动作。CSV 需要 `phase`、`elapsed_s`、`frame_fault`，以及每个关节的 `<URDF 关节名>.target_rad` 与 `<URDF 关节名>.actual_rad`。回放从实测姿态启动，每个目标保持至下一次采样。对照使用固定底盘和默认仿真驱动，结果对应所选关节运动。

## 视频场景重建

`alohamini-video2sim` 使用 LingBot-Map 2.0 从视频重建静态场景。安装、生成碰撞网格和在 Isaac Sim 中查看 NuRec 场景的步骤见[视频场景重建指南](../../simulation/video2sim/README.zh-CN.md)。

## MuJoCo

打开整机并使用 EGL 设备 0 渲染：

```bash
conda activate alohamini
alohamini-mujoco view --window-egl-device 0
```

省略 `--window-egl-device 0` 使用桌面默认 OpenGL 设备。机器人资产随平台安装，默认固定底盘。

默认使用 URDF 配色。AlohaMini2 Pro 可加 `--appearance studio` 启用分部件材质和双灯照明。参考回合采集和策略评估需与源数据使用相同的外观。

指定升降初值并暂停启动：

```bash
alohamini-mujoco view --window-egl-device 0 \
  --initial-positions '{"vertical_move":0.5}' --paused
```

`--initial-positions` 使用 URDF 关节名。旋转关节用 rad，升降范围为 0～0.6 m。

打开黑色桌面与方块场景；修改 JSON 可调整物体和机器人初态：

```bash
alohamini-mujoco view --window-egl-device 0 \
  --scene-config examples/simulation/research.json --paused
```

## 窗口操作

展开右侧 `Control`，拖动滑块设置关节目标。暂停时保存目标，按空格播放后模型开始跟随。`Joint` 显示当前关节位置；拖动它也会设置对应目标。运动受关节限位、速度和电机力限制。

| 操作 | 效果 |
| --- | --- |
| 空格 | 开始或暂停仿真 |
| 右方向键 | 暂停时推进一个物理步 |
| F9 | 复位并暂停 |
| F8 | 切换视觉模型与碰撞几何 |
| T | 切换半透明显示 |
| F6 | 切换坐标系显示 |
| Tab／Shift + Tab | 显示或隐藏左／右面板 |
| 左键拖动 | 旋转视角 |
| 右键拖动／Shift + 右键拖动 | 在竖直面／水平面平移视角 |
| 滚轮 | 缩放视角 |
| 右键双击 | 将观察中心移到点击位置 |

普通 `view` 中，左键双击选中连杆，Ctrl + 右键拖动施加平移外力，Ctrl + 左键拖动施加转矩；Ctrl + Shift + 右键拖动在水平面施力。

`alohamini-mujoco` 窗口的 `Print data`、模型导出和截图默认保存到 `~/Alohamini_workspace/simulation/viewer/`；自定义工作区使用 `ALOHAMINI_WORKSPACE`。命令中的相对路径按启动目录解析。

## 舵机模型与补偿

加载随资产附带的 AlohaMini2Pro 双臂舵机响应：

```bash
alohamini-mujoco view --paused \
  --actuator-profile models/alohamini2pro/config/actuators/arm_stock.json
```

双臂按对应关节复用右臂空载、低速、小角度实测的响应。参考轨迹按 Host 默认速度和加速度生成，臂关节为 `2400` 和 `120`，夹爪为 `2000` 和 `100`。关节行程沿用 URDF 限位。其他工况可用 `--actuator-profile` 加载自定义 JSON。

参数文件使用 `alohamini-actuators-v1` 格式，包含 `robot_model`、按 URDF 关节名索引的 `joints` 和记录测量条件、适用范围的 `provenance`。

| 字段 | 单位 |
| --- | --- |
| `kp_Nm_per_rad`、`kd_Nm_s_per_rad` | N·m/rad、N·m·s/rad |
| `friction_Nm`、`peak_effort_Nm` | N·m |
| `velocity_rad_s`、`acceleration_rad_s2` | rad/s、rad/s² |
| `delay_s`（默认 0） | s |
| `reference_velocity_gain_Nm_s_per_rad`（默认 0） | N·m·s/rad |
| `gravity_position_gain_rad_per_Nm`（可选） | rad/(N·m) |
| `ki_Nm_per_rad_s`（默认 0） | N·m/(rad·s) |
| `integral_effort_limit_Nm`、`integral_deadband_rad` | N·m、rad |
| `integral_period_s`（默认每个物理步更新） | s |

启用 I 时，积分扭矩限幅须大于 0 且不超过峰值扭矩。

`--feedforward auto` 为默认设置：实测关节使用参数文件中的舵机响应，其余关节使用仿真 PD 与重力／科里奥利前馈。`--feedforward gravity` 仅补偿重力；实测关节使用标定的位置前馈增益，省略时使用 `1/kp_Nm_per_rad`。位置前馈受关节行程、速度、加速度和峰值扭矩限制。`none` 关闭全部外部前馈，`bias` 补偿完整动力学偏置。动作 JSON 的 `controller.feedforward` 使用相同取值。

`peak_effort_Nm` 控制瞬时扭矩上限，URDF 的 `effort` 用于连续负载校核。参数须对应实际舵机、PID、供电与安装条件；真机补偿通过实测验证后部署。

## ManiSkill 与 RoboTwin

在 ManiSkill 环境查看同一场景：

```bash
conda activate alohamini
alohamini-maniskill view --scene-config examples/simulation/research.json
```

窗口目标刷新率为 60 FPS，使用 `--render-fps 30` 可调整。控制频率由场景的 `control_frequency_hz` 设置，物理步长由 `timestep_s` 设置。

Linux X11 混合显卡默认使用隔离窗口，保留原生查看器。`--window-mode native` 使用直接窗口，`--window-mode isolated` 强制隔离窗口。

在 RoboTwin 环境查看，`--source` 指向其源码目录：

```bash
conda activate alohamini_robotwin
alohamini-robotwin view --source /path/to/RoboTwin \
  --scene-config examples/simulation/research.json
```

添加 `--headless --steps 1000` 可关闭渲染并推进 1000 个物理步；默认步长为 1 ms。两者当前支持单个 CPU 物理环境。

## 自定义桌面场景

示例使用独立的 JSON 文件定义场景、任务和配套关节轨迹。

```bash
SCENE=examples/simulation/pick_place
EPISODE="$HOME/Alohamini_workspace/simulation/collections/tabletop_01"
alohamini-mujoco view --scene-config "$SCENE/tabletop.json" \
  --task-config "$SCENE/task.json" --trajectory "$SCENE/motion.json" --paused
MUJOCO_GL=egl alohamini-mujoco collect "$SCENE/motion.json" \
  --scene-config "$SCENE/tabletop.json" --task-config "$SCENE/task.json" --output "$EPISODE"
alohamini-mujoco replay "$EPISODE" --view --paused
```

输出目录须为新目录，采集保存 RGB 帧、关节状态与命令，以及供回放使用的模型。要试用加高桌面和另一组物体位置，使用 `tabletop_raised.json` 和 `motion_raised.json`，并换一个输出目录。

用 `T_world_object` 设置物体位姿，用 `T_world_base` 设置底盘位姿。位置和尺寸用 m，质量用 kg。`pick_place` 任务指定可移动的 `source` 和水平放置的固定方盒 `target`，底盘固定，控制频率为 20 Hz。更换物体或机器人位置后，使用与新布局匹配的轨迹。示例使用虚拟工作区相机和腕部相机。自定义场景相机与 `mujoco_contact_time_constant_s` 由 MuJoCo 后端支持。

### 在窗口摆放物体与取景

```bash
alohamini-mujoco edit --scene-config examples/simulation/pick_place/tabletop.json \
  --task-config examples/simulation/pick_place/task.json \
  --output "$HOME/Alohamini_workspace/simulation/tabletop_custom.json"
```

- 双击场景物体。Ctrl + 右键拖动平移，加 Shift 沿水平面移动。Ctrl + 左键拖动旋转。F12 在自由移动和世界 X、Y、Z 单轴移动间切换。
- 在 `Rendering → Camera → Free` 调整视角，按 F11 记录为 `workspace`。用 `--camera-name` 指定另一个相机名。
- 按 F10 校验并保存到新 JSON。添加 `--task-config` 同时检查任务初态。随后将新 JSON 传给 `view` 或 `collect`；采集使用与该布局匹配的轨迹。

### 素材引用与无窗口预览

场景物体可用 `"asset": {"id": "blue_cube", "version": 1}` 引用[目录中的素材](../../examples/simulation/pick_place/assets/catalog.json)，实例位姿仍用 `T_world_object`。目录文件记录三角面 OBJ、可选 UV 对应的 PNG 贴图、显式碰撞体和文件 SHA-256。碰撞体支持盒子、球体、圆柱和凸 OBJ。可移动资产声明质量、质心和中心惯性张量，单位为 kg、m、kg·m²；省略物性表示固定物体。

资源路径相对于目录 JSON；OBJ 默认用 m，毫米网格用 `"scale": 0.001`。实例的 `asset.sha256` 可选，取校验结果中对应 `object_assets` 条目的 `sha256`，用于固定定义内容。

```bash
SCENE=examples/simulation/pick_place
MUJOCO_GL=egl alohamini-mujoco inspect-scene \
  --scene-config "$SCENE/tabletop_asset.json" --asset-catalog "$SCENE/assets/catalog.json" \
  --task-config "$SCENE/task.json" --camera workspace \
  --preview "$HOME/Alohamini_workspace/simulation/workspace.png"
```

命令输出 JSON，并在校验失败时返回退出码 1。省略 `--preview` 只校验；用 `--collisions` 预览碰撞几何。`view`、`edit`、`collect` 使用相同的 `--scene-config` 和 `--asset-catalog`。回放从回合目录读取模型和资源。当前素材实例由 MuJoCo 后端加载。

## LIBERO 场景与回放

按[安装文档](install.md#libero-场景与参考数据)解压配套资产包后，在当前终端设置路径：

```bash
export SIM_ASSETS="$HOME/Alohamini_workspace/simulation/alohamini-mujoco-assets-v1"
export LIBERO_BUNDLE="$SIM_ASSETS/libero_spatial"
export REFERENCE_DATASET="$SIM_ASSETS/reference/task8"
export COLLISION_BUNDLE="$SIM_ASSETS/robot/collision"
export INERTIAL_BUNDLE="$SIM_ASSETS/robot/inertia.json"
```

打开 LIBERO Spatial 任务，`--task-index` 为 0–9，`--reset-index` 为 0–49：

```bash
alohamini-mujoco view --window-egl-device 0 \
  --libero-bundle "$LIBERO_BUNDLE" \
  --scene-config examples/simulation/libero_spatial_near.json \
  --task-index 8 --reset-index 0 --paused
```

回放参考回合，或将路径替换为自己的回合目录：

```bash
alohamini-mujoco replay "$REFERENCE_DATASET" \
  --view --window-egl-device 0 --paused
```

回放使用该回合保存的模型与初态，动作结束自动暂停；省略 `--view` 只验证回放。

## 采集数据

使用参考轨迹与配套机器人资产采集一个回合：

```bash
DATASET="$HOME/Alohamini_workspace/simulation/collections/task8_demo_01"
MUJOCO_GL=egl alohamini-mujoco collect "$REFERENCE_DATASET/trajectory.json" \
  --libero-bundle "$LIBERO_BUNDLE" \
  --scene-config examples/simulation/libero_spatial_near.json \
  --collision-bundle "$COLLISION_BUNDLE" --inertial-bundle "$INERTIAL_BUNDLE" \
  --task-index 8 --reset-index 0 --output "$DATASET"
```

输出目录须为新目录。`--cameras` 选择相机，`--image-size 480 640` 设置图像高和宽；默认使用三路 128×128 图像、20 Hz 控制。更换布局或初态后需生成匹配轨迹。

从参考回合批量采集：

```bash
DATASET="$HOME/Alohamini_workspace/simulation/collections/task8_batch_01"
MUJOCO_GL=egl alohamini-mujoco collect \
  --reference "$REFERENCE_DATASET" \
  --recipe examples/simulation/libero_motion_forward.json \
  --reset-indices {0..39} --task-index 8 \
  --libero-bundle "$LIBERO_BUNDLE" \
  --scene-config examples/simulation/libero_spatial_near.json \
  --collision-bundle "$COLLISION_BUNDLE" --inertial-bundle "$INERTIAL_BUNDLE" \
  --output "$DATASET"
```

中断后用原命令加 `--resume`。初态 0–39 用于训练，40–49 用于评估；更换参考回合须使用匹配配方。批次结果写入 `index.json`，训练只读取已收录的训练组回合。训练参数见[训练手册](training.md)。

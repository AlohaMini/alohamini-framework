# AlohaMini 使用手册

[English](../alohamini.md) | **简体中文**

先完成[安装](install.md)，将 PC 与树莓派连接到同一局域网。下文将 `<型号>` 替换为实际型号，`<树莓派_IP>` 替换为树莓派地址。

## 1. 型号与接线

| 型号 | 单侧从臂 | 主臂标定 ID |
| --- | --- | --- |
| `alohamini1` | SO-ARM，5 自由度 + 夹爪 | `so101_leader_bi` |
| `alohamini2` | AM-ARM，6 自由度 + 夹爪 | `am_leader_bi` |
| `alohamini2pro` | AM-ARM Pro，6 自由度 + 夹爪 | `am_leader_bi` |
| `alohamini2edu` | AM-ARM Pro，6 自由度 + 夹爪 | `am_leader_bi` |

EDU 沿用 Pro 主从臂与电机，增加 C1 雷达和幻尔 USB IMU；双前视版本使用独立的左右前视相机。

AM-ARM 主臂使用 5 V、从臂使用 12 V。

| 设备 | 连接位置 | 默认设备名 |
| --- | --- | --- |
| 左、右主臂 | PC USB | `/dev/am_arm_leader_left`、`/dev/am_arm_leader_right` |
| 左从臂、底盘、升降 | 树莓派 USB | `/dev/am_arm_follower_left` |
| 右从臂 | 树莓派 USB | `/dev/am_arm_follower_right` |
| 前视、右腕相机 | 树莓派 USB | `/dev/am_camera_forward`、`/dev/am_camera_wrist_right` |
| 双前视相机（EDU） | 树莓派 USB | `/dev/am_camera_forward_left`、`/dev/am_camera_forward_right` |
| C1 雷达（EDU） | 树莓派 USB | `/dev/lidar_c1` |
| USB IMU（EDU） | 树莓派 USB | `/dev/imu_usb` |

EDU 的传感器设备名配置、驱动启动和建图导航见 [EDU 传感器、建图与导航](ros2-navigation.md)。

### 有线直连（Linux / NetworkManager）

用网线直接连接 PC 和树莓派。在两端各自的终端执行对应命令。两端都需要由 NetworkManager 管理有线网卡。

```bash
# PC，使用 alohamini 环境
alohamini network wired --role pc

# 树莓派，使用 alohamini_host 环境
alohamini network wired --role pi
```

默认 PC 使用 `192.168.40.6/24`，树莓派使用 `192.168.40.4/24`。命令保存并启用 `alohamini-wired-<网卡名>` 配置，系统可能会要求输入 sudo 密码。配置在重启后保留。启用时会切换选中网口的连接。经 SSH 配置时，请通过 Wi-Fi 登录。

- 加 `--dry-run` 可先查看选中的网口和地址。
- 有多个可用网口时，用 `--interface` 指定接网线的网卡，例如 `--interface eth0`。
- 网段冲突时，两端都加同一个空闲 `--subnet`，例如 `--subnet 192.168.54.0/24`。这个例子中 PC 使用 `192.168.54.6`，树莓派使用 `192.168.54.4`。

在 PC 上测试树莓派的有线地址。`ip route get` 的 `dev` 应显示有线网卡。

```bash
ip route get 192.168.40.4
ping -c 3 192.168.40.4
```

在 PC 上运行遥操、录制或评估时，使用树莓派的有线地址 `--host 192.168.40.4`。

## 2. 主从臂标定

AM-ARM（`alohamini2`、`alohamini2pro`、`alohamini2edu`）按以下 Home 流程标定。先停止 Host、遥操和其他串口程序，确认双臂稳固、升降已支撑。

已有标定时按 Enter 复用，输入 `c` 重做。标定掉电保留，正常开机无需重新置零。

首次使用设置设备访问组，并重新登录：

```bash
sudo usermod -aG dialout,video "$USER"
```

当前终端仍提示串口权限不足时，执行 `newgrp dialout` 后重新激活 Conda 环境。

Home 摆位：

| 舵机 | 摆位 |
| --- | --- |
| 1：肩部转向、5：腕部偏转、6：腕部旋转 | 对齐中位 |
| 2：肩部抬升、3：肘部弯曲、4：腕部弯曲 | 蜷缩，轻靠对应的连杆或外壳接触面 |
| 夹爪 | 合拢 |

### 主臂标定与序列号记录（PC）

```bash
conda activate alohamini
alohamini calibrate leader --robot_model <型号> --teleop.id am_leader_bi
```

首次按提示记录左右主臂 USB 控制板序列号并绑定设备名：拔下左右主臂 USB，按 Enter；先插左臂，识别后保持连接，再插右臂。按提示输入系统 `sudo` 密码。

同一 PC 可保存多套主臂：新主臂执行上述命令登记并标定，已登记主臂接回后自动使用各自的记录。同一时间只连接一套主臂。

换电脑时，若双主臂的舵机标定与当前型号规格匹配，绑定 USB 后会直接从舵机恢复本地标定，无需原文件或摆 Home。未匹配或主动重标时，按提示将双主臂摆到 Home，保持静止并按 Enter。更换配对机器人无需重标主臂。

### 从臂标定与序列号记录（树莓派）

```bash
conda activate alohamini_host
alohamini calibrate robot --robot_model <型号>
```

首次按提示记录左右从臂 USB 控制板序列号并绑定设备名：拔下左右从臂 USB，按 Enter；先插左臂，识别后保持连接，再插右臂。按提示输入系统 `sudo` 密码，生成 `/dev/am_arm_follower_left`、`/dev/am_arm_follower_right`。

绑定保存在树莓派工作区的 `calibration/devices/follower.json`，udev 规则安装到 `/etc/udev/rules.d/`。以后按序列号复用绑定，换 USB 插口或重启不需要重新确认左右；两块控制板都换成同类型的新板时，再次运行标定命令会提示按左右顺序重新登记，备份原标定并进入 Home 标定。仅缺一块时，按提示接回原板。

USB 绑定完成后才进入 Home 标定。首次或重做时，将双从臂一起摆到 Home，保持静止，按一次 Enter 完成。

串口查询用 `alohamini find-port`；自定义串口须同时传入 `--left_port`、`--right_port`。

### PC 直连单臂

二代、Pro 和 EDU 从臂可直接连接 PC。关闭占用串口的程序，托稳机械臂，保持供电并关闭扭矩。首次标定指定名称和机型。

```bash
alohamini arm calibrate bench --robot_model alohamini2pro
```

程序自动识别控制板并按序列号保存绑定。连接多块板时，按提示拔插目标板一次。将机械臂摆到 Home，轻合夹爪，保持静止并按 Enter 写入标定。重新标定用 `alohamini arm calibrate bench`。

运行 `alohamini arm jog bench`，确认周围净空后输入 `ENABLE`。数字键选关节，`+` / `-` 点动 1°，托稳后按 `q` 卸力退出。

## 3. 相机

D435i 按 [安装指南](install.md#2-树莓派) 查询 SDK 序列号，无需绑定 `/dev/am_camera_*`。

查找 V4L2 相机前，先停止树莓派上的 Host。

```bash
conda activate alohamini_host
alohamini find-cameras opencv
```

加 `--record-time-s 0` 只列出设备，不保存预览。

### 相机找不到或缺少固定名称

先停止 Host 和其他占用相机的程序，在树莓派执行：

```bash
ls -l /dev/video* /dev/am_camera*
alohamini find-cameras opencv --record-time-s 0
```

- 没有对应的 `/dev/video*`：检查供电、USB 线和集线器，重新插拔后再查。
- 有设备但无法打开：用 `fuser -v /dev/videoX` 检查占用，并确认当前用户属于 `video` 组。
- 能找到相机，但没有 `/dev/am_camera_<名称>`：需要补充设备命名规则；`videoX` 编号可能随开机或插拔变化。

逐个插拔或查看预览，确认每颗相机的安装位置和能出图的 `/dev/videoX`，再查询身份：

```bash
udevadm info --query=property --name=/dev/videoX
cat /sys/class/video4linux/videoX/index
sudoedit /etc/udev/rules.d/70-alohamini-cameras.rules
```

每颗相机写一条规则，将 `<VID>`、`<PID>`、`<序列号>` 分别替换为查询到的 `ID_VENDOR_ID`、`ID_MODEL_ID`、`ID_SERIAL_SHORT`，`<索引>` 使用上一步输出，`<名称>` 使用下文 Host 支持的相机名：

```text
SUBSYSTEM=="video4linux", ATTRS{idVendor}=="<VID>", ATTRS{idProduct}=="<PID>", ATTRS{serial}=="<序列号>", ATTR{index}=="<索引>", SYMLINK+="am_camera_<名称>", GROUP="video", MODE="0660"
```

没有唯一序列号时，将 `ATTRS{serial}=="<序列号>"` 换成 `ENV{ID_PATH}=="<查询到的 ID_PATH>"`，并保持相机连接在同一 USB 插口。不要只用相同型号的 VID/PID 区分多颗相机，也不要让多条规则给不同相机分配同一个名称。

保存后加载规则，重新插拔对应相机并检查：

```bash
sudo udevadm control --reload-rules
# 重新插入相机 USB 后执行：
ls -l /dev/am_camera*
alohamini find-cameras opencv
```

核对预览与固定名称对应的实际位置，再启动 Host。固定设备名只解决设备识别，相机内参和外参另行标定。

## 4. 启动树莓派 Host

> 启动会使能舵机并执行升降触底回零。

```bash
conda activate alohamini_host
alohamini host --robot_model <型号>
```
Host 控制频率为 50 Hz。相机默认以 640×480、30 fps 采集。

V4L2 相机名称可选 `forward`、`forward_left`、`forward_right`、`backward`、`chest`、`wrist_left`、`wrist_right`，对应 `/dev/am_camera_<名称>`。EDU 默认开启双前视与右腕（`forward_left forward_right wrist_right`），其他机型默认开启单前视与右腕。用 `--cameras` 覆盖机型默认配置，多个名称用空格分隔。

ROS2 等客户端可订阅已开启的相机，见 [ROS2](ros2.md)。

MJPG 预览（`5557`）最高 15 fps。图像请求（`5556`）使用全帧率，空闲后首次请求可能需要等待新帧。

| 需要调整的内容 | 启动命令后追加 |
| --- | --- |
| 仅开启前视相机 | `--cameras forward` |
| 仅开启 EDU 双前视相机 | `--cameras forward_left forward_right` |
| 前视 D435i 与右腕相机 | `--cameras forward_d435i wrist_right --realsense-serial <SDK序列号>` |
| D435i 三维定位 | `--realsense-depth`（默认 5 Hz）。可加 `--rgbd-fps 10` 或 `--realsense-imu` |
| 不开启相机 | `--cameras`，后面不填名称 |
| 旧相机兼容模式 | `--no-camera-mjpeg` |
| 查看实际 Hz 与耗时 | `--profile_timing` |
| 指定串口 | `--left_port /dev/ttyACM0 --right_port /dev/ttyACM1` |
| 指定整机标定文件 | `--calibration /绝对路径/AlohaMiniRobot.json` |
| 使用右肩和右肘的实测 PID | `--right-arm-pid tuned` |
| 启用右臂重力补偿 | `--right-arm-gravity` |

两个选项可单独或同时启用，适用于 AlohaMini2Pro 在平地上的空载低速测试。实测 PID 要求 STS3095 固件 3.10。重力补偿要求机器人 Home 标定配套的 `.reference.json` 文件。

## 5. PC 查询状态

保持 Host 运行，在 PC 执行：

```bash
conda activate alohamini
alohamini inspect --host <树莓派_IP> --model <型号>
```

只读取一次状态，不发送运动命令。连接失败时先确认 Host、IP、两端型号；字段单位与 Python 调用见[客户端接口](host-protocol.md)。

使用 D435i 三维定位时，在 Host 启用深度，同步两端时钟，并在装有 `ultralytics` 的 PC 上运行以下命令。

```bash
alohamini detect-3d --host <树莓派_IP> --weights <模型.pt> --class-id <类别编号>
```

默认输出相机光学系坐标。加载已验收的外参后输出 `base_link` 坐标（米），可用于 [MoveIt 离线验证](ros2.md#moveit)。

## 6. PC 遥操

保持 Host 运行，在 PC 执行：

```bash
conda activate alohamini
alohamini teleoperate \
  --host <树莓派_IP> \
  --robot_model <型号> \
  --teleop.id am_leader_bi
```

`--teleop.id` 与标定时一致。默认 50 Hz 控制、30 Hz 图像请求，开启 Rerun 预览。

| 按键 | 操作 |
| --- | --- |
| `w` / `s` | 底盘前进 / 后退 |
| `z` / `x` | 底盘左移 / 右移 |
| `a` / `d` | 底盘左转 / 右转 |
| `t` / `g` | 底盘升档 / 降档。遥操和录制默认二档，单轴平移 0.20 m/s，转向 60°/s |
| `u` / `j` | 升降上升 / 下降 |
| `h` → 输入高度 → Enter | 到达并保持指定的绝对高度（mm）。Backspace 修改，空格取消，`u` / `j` 接管 |
| `q`、Esc、Ctrl+C | 退出遥操 |

**键盘需要 X11 桌面。**

仅用主臂加 `--no_keyboard`；仅用键盘加 `--no_leader`；关闭预览加 `--no_preview`。

实时预览只显示每路相机的最新画面，时间轴仍可查看状态和动作曲线。

预览默认自动选择显卡。使用 Intel 显卡和 Mesa Vulkan 的 Linux PC 若遇到预览卡顿，可运行下面的命令设置一次，之后继续使用原遥操命令。

```bash
alohamini preview --intel
```

`alohamini preview` 查看本机设置，`alohamini preview --reset` 恢复自动选择。自定义驱动清单可用 `--vulkan-driver-file <绝对路径>`。

PC 终端显示遥操状态和跟踪信息，树莓派终端显示 Host 的 Hz、耗时与硬件故障。同一时间只运行一个运动控制客户端；**退出遥操后再启动数采**。

## 7. PC 本地数采

先在树莓派选择本次要录制的相机并启动 Host，数采期间保持 Host 运行：

```bash
conda activate alohamini_host
alohamini host --robot_model <型号> --cameras <相机列表>
```

`<相机列表>` 用空格分隔，例如 `forward_left wrist_right`；可选名称见 [Host 配置](#4-启动树莓派-host)。数采记录 Host 开启的全部相机，相机名分别写入数据字段和视频目录，不合并左右视角。

然后在 PC 启动数采：

```bash
conda activate alohamini
alohamini record \
  --host <树莓派_IP> \
  --robot_model <型号> \
  --teleop.id am_leader_bi \
  --dataset pickup_01 \
  --task "pick up the object" \
  --num_episodes 1 \
  --episode_time 8 \
  --reset_time 3
```

默认 30 Hz 数采，`--display_data` 开启预览。
`--profile_timing` 开启采集、保存分段和各相机视频处理计时；默认关闭，不采集详细视频计时。

| 参数 | 用途 |
| --- | --- |
| `--video-encoder nvenc` | 使用 NVIDIA GPU 编码 H.264，需驱动和 PyAV NVENC 支持；默认 `cpu` |
| `--no-background-video-encoding` | 关闭后台编码，默认开启 |
| `--video-encoding-workers 2` | 限制同时编码的相机数量，默认按启用相机数 |
| `--video-encoding-memory-mib 2048` | 编码子进程的内存限额（MiB）；不包含整个录制程序或 GPU 显存 |

NVENC 与 CPU 编码的图像像素和文件大小可能不同。

| 按键 | 操作 |
| --- | --- |
| 右方向键 | 提前结束当前阶段 |
| `R` / 左方向键 | 删除当前 episode 的临时数据并重录 |
| Esc、`q`、Ctrl+C | 结束数采 |

复位阶段可继续遥操，但不记录数据。退出时尝试保存已采到的有效帧。

数据默认保存到 `~/Alohamini_workspace/datasets/pickup_01/`。自定义位置用 `--root`；继续已有数据集用 `--resume`，型号、标定、相机、任务和帧率须一致。

保存回合时，以松开 `u` / `j` 后、下次按键或回合结束前最后记录的升降高度为准。上升段的目标不高于该高度，下降段的目标不低于该高度。没有松键反馈时保留原目标。续录沿用原数据集的记录方式。

数采时也可按 `h` 输入高度。确认后按指定高度记录升降 action，直到取消或手动接管。固定 `lift_axis` 时此键停用。

完整内容检查使用 `dataset check --decode-videos`。

### 选择录制动作

| 给 `alohamini record` 追加的参数 | 可控制的部分 |
| --- | --- |
| 新建时省略，或用 `--action all` | 双臂、夹爪、升降轴和底盘 |
| `--action arm_left` | 左臂和左夹爪 |
| `--action arm_left,lift_axis` | 左臂、左夹爪和升降轴 |

只控制左臂时，先遥操摆好右臂和升降轴，再退出遥操。录制时右臂和升降轴保持起始位置，底盘速度为零。只需连接左侧主臂。所有已启用的相机、整机动作和实测反馈都会保存。

`--action` 用逗号分隔动作组或字段名，如 `arm_left_gripper.pos`。只控制左臂也可写成 `--fixed-dimensions arm_right lift_axis base`。两种写法选一种。

`--resume` 沿用原数据集的选择和固定位置。新建数据集时，用 `--dataset pickup_02 --fixed-dataset pickup_01` 复用已有的固定位置。参考数据集可填工作区名称或绝对路径。机器人到位后开始采帧。

录制结果为 LeRobot v3 数据集。

| 文件 | 内容 |
| --- | --- |
| `meta/info.json`、`meta/alohamini.json` | 字段定义、型号、标定和单位 |
| `data/chunk-*/file-*.parquet` | state、action、索引、舵机反馈及有效掩码 |
| `videos/observation.images.*/chunk-*/file-*.mp4` | 各相机的视频，可直接播放 |
| `meta/episodes/`、`meta/tasks.parquet`、`meta/stats.json` | episode 索引、任务和统计 |
| `meta/safety/episode_*.jsonl` | 保护记录、命令标识与实际采样时间 |

### 检查与恢复

```bash
alohamini dataset check ~/Alohamini_workspace/datasets/pickup_01
```

加 `--decode-videos` 检查视频内容，`--output-json <新文件>` 保存报告。`VALID` 表示结构检查通过；训练前仍须检查缺帧和保护事件等警告。

保存中断时保留原目录，恢复到新目录：

```bash
alohamini dataset recover ~/Alohamini_workspace/datasets/pickup_01 \
  --output ~/Alohamini_workspace/datasets/pickup_01_recovered
```

仅恢复完整帧，不修改原数据。异常中断留下的 `*.pending/` 用于恢复，不要手动删除。
按 `R` 或左方向键重录会删除当前回合的临时图片和日志。

数据集的索引、媒体引用异常时，修复到新目录：

```bash
alohamini dataset repair ~/Alohamini_workspace/datasets/task_demo \
  --output ~/Alohamini_workspace/datasets/task_demo_repaired
```

保留原数据，重建可确定的索引与媒体引用；缺失图像或配对不明时拒绝修复。修复结果不用于追加录制，也不消除实际漏采与时间偏差。

评估记录的 Rerun 查看、训练示范对比和报告导出，见 [训练指南：对比评估与训练示范](training.md#8-对比评估与训练示范)。

### 导出与选择字段

需要另存或选择 state 字段时，在 `alohamini` 环境中执行：

```bash
alohamini dataset export ~/Alohamini_workspace/datasets/pickup_01 \
  --output ~/Alohamini_workspace/datasets/pickup_01_copy \
  --format lerobot-v3
```

默认 state 为双臂关节位置、底盘速度、升降高度（AM-ARM 共 18 维），action 不变，反馈保留。`--state` 选择输入字段；纯视觉副本及训练见 [训练与部署](training.md#导出与纯视觉副本)。

当前数据的视频在导出时原样复制，不重新编码。恢复与导出须使用新目录；`.pending-*` 表示导出未完成。

### 录制回放

在 PC 上用 Rerun 查看已保存的回合。

```bash
alohamini dataset view ~/Alohamini_workspace/datasets/pickup_01 --episode 0
```

时间轴同步显示已记录的相机画面、动作目标、实测关节位置和舵机电流。回放在本地运行，源数据集只读。回合编号从 0 开始。可用 `--cameras forward wrist_right` 选择相机，或用 `--time-range 5 15` 查看第 5 到 15 秒。

### 动作回放

`alohamini replay` 按回合中保存的整机动作驱动机器人。若示范中双臂都动，即使训练时只选左臂，回放仍会驱动双臂。

先退出遥操或数采，将机器人置于示教起始姿态，并清空运动区域。

```bash
alohamini replay --dataset pickup_01 \
  --host <PI_IP> --robot_model <型号> --episode 0
```

自定义目录用 `--root`。`--robot_model` 填目标 Host 型号。AlohaMini2Pro 与 AlohaMini2EDU 的标准 Home 标定数据可互相回放，关节坐标规格、执行器单位和升降标定须匹配。其他型号组合或缺少 Home 标定信息的数据不支持跨型号回放。

默认按数据集帧率回放；`--fps` 覆盖帧率，`--speed` 调整倍率。低频或跳帧可能漏掉关键动作，无法保证底盘路径精确复现。

## 8. 工作文件

默认工作目录为 `~/Alohamini_workspace/`，与源码分开：

| 子目录 | 内容 |
| --- | --- |
| `calibration/robots/`、`calibration/teleoperators/` | 整机与主臂标定 |
| `calibration/devices/` | 主从臂 USB 序列号绑定与规则副本 |
| `datasets/` | 本地数据集 |
| `runs/` | 训练与评估产物 |
| `incoming/` | 待检查的回流数据 |
| `logs/` | 运行日志与调试输出 |

执行 `alohamini paths` 查看路径。更换根目录时设置 `ALOHAMINI_WORKSPACE` 为绝对路径；已有文件不会自动移动，PC 与树莓派之间也不会自动同步。

## 9. 调试工具

查看舵机状态：

```bash
python examples/debug/motors.py get_motors_states --port /dev/ttyACM0
```

只读查询 ID 1–22，不改变力矩。`POS`、`OFF` 是原始刻度，`CURR(MA)` 是电流 mA；缺失项显示 `-`，`servo_error` 表示舵机故障位。

| 命令 | 用途 |
| --- | --- |
| `python examples/debug/test_cv.py --camera /dev/am_camera_forward` | 检查单路相机 |
| `python examples/debug/test_cuda.py` | 检查 PyTorch 与 GPU |
| `python examples/debug/test_input.py` | 检查键盘输入 |
| `python examples/debug/test_dataset.py /路径/frames.parquet` | 查看数据列与内容 |
| `python examples/debug/test_network.py --help` | 指定 HTTP(S) 地址进行连接检查 |
| `python examples/debug/test_mic.py` | 录音与音量检查，需额外安装 `audio-debug` 和系统 PortAudio |

相机预览、录音等调试输出默认位于工作目录的 `logs/debug/`。麦克风依赖见[可选扩展](install.md#3-可选扩展)。

<details>
<summary>舵机维护：卸力、改 ID、改相位</summary>

```bash
python examples/debug/motors.py reset_motors_torque --port /dev/ttyACM0 --id 1
python examples/debug/motors.py configure_motor_id --help
python examples/debug/motors.py configure_motor_phase --help
```

卸力命令省略 `--id` 时会处理该串口上 ID 1–22 内所有已识别舵机。改 ID 只连接待配置的一颗舵机，并同步检查设备配置与标定；相位值须对应具体型号。维护报错后先确认设备状态，不要直接启动运动。

</details>

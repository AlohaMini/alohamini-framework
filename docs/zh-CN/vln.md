# AlohaMini2 Pro 视觉语言导航

[English](../vln.md)

## 准备

[安装导航依赖和模型](install.md#视觉语言导航)后，在树莓派上启动 AlohaMini2 Pro 的硬件服务，开启前视和胸部相机。

```bash
conda activate alohamini_host
alohamini host --robot_model alohamini2pro --cameras forward chest
```

保持 Host 运行，收拢双臂，将升降轴停在测量相机外参时的高度。在运行导航的电脑上准备两路相机的标定文件，路径相对于 `ALOHAMINI_WORKSPACE`（默认 `~/Alohamini_workspace`）。

| 路径 | 所需文件 |
|---|---|
| `calibration/cameras/intrinsics/` | 两路相机已验收的 `<camera>.yaml`（640 × 480，`plumb_bob`）。可选 `<camera>_rectified.yaml`，默认使用原始内参中的投影矩阵 |
| `calibration/cameras/extrinsics/` | 两路相机已验收的 `<camera>.yaml`，父坐标系为 `base_link`，变换字段为 `T_parent_from_camera_optical.matrix` |

## 运行

在电脑上执行，将 `PI_IP` 替换为树莓派的 IP 地址。

```bash
alohamini navigate run --host PI_IP --instruction "Stop at the doorway." --dry-run
alohamini navigate run --host PI_IP --instruction "Stop at the doorway."
alohamini navigate follow --host PI_IP --instruction "Follow the person ahead."
```

`--dry-run` 只观察和记录。实车运行时，等静止预检通过，在同一终端输入 `GO` 启动底盘。跟随目标被遮挡后可能换人。

- 模型在其他环境中时，添加 `--services-env 环境路径`。连接已启动的服务用 `--external-services`，地址可用 `--lightnav-url` 和 `--depth-url` 指定。
- 按颜色停靠可用 `--color` 选择 `purple`、`blue` 或 `green`，用 `--no-color-arrival` 关闭颜色停靠。

### 分步运行

在同一台 Linux 电脑上执行。可以在一个终端依次运行，也可以另开终端接着操作。只有自定义了 `ALOHAMINI_WORKSPACE` 时，才需要在各终端设置相同的路径。

```bash
alohamini navigate start --host PI_IP --instruction "Stop at the doorway."
alohamini navigate preflight
alohamini navigate drive
alohamini navigate stop
```

`start` 在后台准备模型服务。`preflight` 只读检查一次。`drive` 重新预检，在当前终端输入 `GO` 后行驶。结束后可再次执行 `drive`；`stop` 结束整个会话并等待退出。每次预检、行驶的记录目录会打印到终端。

## 停车和回放

按 Ctrl+C 停车，也可在另一终端执行 `estop`。运行记录默认位于 `runs/navigation/`，服务日志位于 `logs/navigation/`。可用 `--output-dir` 指定新的记录目录。

```bash
alohamini navigate status
alohamini navigate estop
alohamini navigate replay /路径/本轮目录 --events control
```

`--events` 可选 `control`、`reference`、`grid`、`shutdown` 或 `all`。

## ROS 2（可选）

使用 ROS 话题或 rosbag 时，同步电脑与树莓派的系统时钟，并配置到树莓派的 SSH。各终端使用相同的 `--ros-domain`。分步命令也使用 `alohamini navigate ros` 前缀。环境准备见[安装手册](install.md#5-ros2-环境)。

```bash
source ros2/env.bash
alohamini navigate ros run --pi-host PI_IP --instruction "Stop at the doorway." --dry-run
alohamini navigate ros status
alohamini navigate ros estop
```

实车运行时去掉 `--dry-run`，按提示输入 `GO`。绕椅验收可加 `--chair`。rosbag 和话题计数清单保存在本轮目录。

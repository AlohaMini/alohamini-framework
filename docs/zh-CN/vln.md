# AlohaMini2 Pro 视觉语言导航

[English](../vln.md)

## 准备

启动树莓派上的 Pro Host，启用 640 × 480 的 `forward` 和 `chest` 相机。收拢双臂，将升降轴停在测量相机外参时的高度。

在运行导航的电脑上，从仓库根目录安装导航依赖并设置树莓派地址。

```bash
python -m pip install -e '.[navigation]'
export HOST=192.168.2.2  # 改为树莓派地址
```

在 GPU 环境中安装同一平台包、LightNav 的 `lightnav-serve` 和 Metric3D 的 CUDA 依赖。在 `ALOHAMINI_WORKSPACE`（默认 `~/Alohamini_workspace`）下准备以下文件。

| 路径 | 所需文件 |
|---|---|
| `pretrained/LightNav-0/` | LightNav 权重 |
| `pretrained/openvo/` | OpenVO 源码，含 `processor/Metric3D` 和 `weights/Metric3D/metric_depth_vit_large_800k.pth` |
| `calibration/cameras/intrinsics/` | 两路相机已验收的 `<camera>.yaml`（640 × 480，`plumb_bob`）。可选 `<camera>_rectified.yaml`，默认使用原始内参中的投影矩阵 |
| `calibration/cameras/extrinsics/` | 两路相机已验收的 `<camera>.yaml`，父坐标系为 `base_link`，变换字段为 `T_parent_from_camera_optical.matrix` |

## 运行

```bash
alohamini navigate run --host "$HOST" --instruction "Stop at the doorway." --dry-run
alohamini navigate run --host "$HOST" --instruction "Stop at the doorway."
alohamini navigate follow --host "$HOST" --instruction "Follow the person ahead."
```

`--dry-run` 只观察和记录。实车运行时，等静止预检通过，在同一终端输入 `GO` 启动底盘。跟随目标被遮挡后可能换人。

- 模型在其他环境中时，添加 `--services-env 环境路径`。连接已启动的服务用 `--external-services`，地址可用 `--lightnav-url` 和 `--depth-url` 指定。
- 按颜色停靠可用 `--color` 选择 `purple`、`blue` 或 `green`，用 `--no-color-arrival` 关闭颜色停靠。

### 分步运行

在 Linux 上，以下命令可从使用同一 `ALOHAMINI_WORKSPACE` 的不同终端执行。

```bash
alohamini navigate start --host "$HOST" --instruction "Stop at the doorway."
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

需要 ROS 话题或 rosbag 时，先[安装 ROS 环境](ros2.md)，同步电脑与树莓派的系统时钟，并配置到树莓派的 SSH。各终端使用相同的 `--ros-domain`。分步运行使用相同的四个命令，在 `navigate` 后加 `--backend ros`。

```bash
source ros2/env.bash
alohamini navigate ros run --pi-host "$HOST" --instruction "Stop at the doorway." --dry-run
alohamini navigate ros status
alohamini navigate ros estop
```

实车运行时去掉 `--dry-run`，按提示输入 `GO`。绕椅验收可加 `--chair`。rosbag 和话题计数清单保存在本轮目录。

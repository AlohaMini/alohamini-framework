# AlohaMini2 Pro 视觉语言导航

[English](../vln.md)

启动已标定的 Pro Host，启用 640 × 480 的 `forward` 和 `chest` 相机。LightNav 用前视图生成航点，两路相机生成近场米制障碍栅格，实测轮速提供局部里程计。双臂须收拢在配置的车体轮廓内。

工作站安装 `python -m pip install -e '.[navigation]'`。GPU 环境需要安装同一平台包、LightNav 的 `lightnav-serve` 及 Metric3D 所需的 CUDA 依赖。在 `ALOHAMINI_WORKSPACE` 下准备以下文件，默认根目录为 `~/Alohamini_workspace`。

| 路径 | 内容 |
|---|---|
| `pretrained/LightNav-0/` | 本地 LightNav 权重 |
| `pretrained/openvo/` | 含 `processor/Metric3D` 与 `weights/Metric3D/metric_depth_vit_large_800k.pth` 的 OpenVO 源码 |
| `calibration/cameras/` | `intrinsics/` 下的原始内参、可选的矫正内参，`extrinsics/` 下已验收的相机到底盘外参 |
| `runs/navigation/`、`logs/navigation/` | 运行记录及服务日志 |

相机需使用已验收的 640 × 480 `plumb_bob` 内参。默认从原始 CameraInfo 的投影矩阵生成矫正图；提供 `<camera>_rectified.yaml` 时使用该文件。外参使用升降参考位置下、以 `base_link` 为父坐标系的 `T_parent_from_camera_optical.matrix`。启动时将升降保持在测量该外参时的高度。

## 原生 Host

在 GPU 环境中启动，或用 `--services-env` 指定其环境路径。将 `HOST` 设为树莓派地址。轮速采样与相机曝光使用 Host 的同一单调时钟。

```bash
alohamini navigate run --host "$HOST" --instruction "Stop at the doorway." --dry-run
alohamini navigate run --host "$HOST" --instruction "Stop at the doorway."
alohamini navigate follow --host "$HOST" --instruction "Follow the person ahead."
```

`--dry-run` 只读取并记录观测。实车模式待静止预检通过后，在当前终端输入 `GO` 使能底盘。按 Ctrl-C 或在另一终端执行 `estop` 请求停车。程序核对 Host 停车应答和实测轮速。连续跟随依赖视觉指令判断目标，遮挡后可能换人。

```bash
alohamini navigate status
alohamini navigate estop
alohamini navigate replay /路径/本轮目录 --events control
```

`run` 可从指令中识别单一紫、蓝、绿色目标，用 `--color` 明确指定，或用 `--no-color-arrival` 关闭颜色停靠。`--external-services` 连接已有的 LightNav（WebSocket）和深度（HTTP）服务，可用 `--lightnav-url`、`--depth-url` 指定地址。

每轮保存实际配置、清单、带采集时间的 JPEG 与事件流。回放可选择 `control`、`reference`、`grid`、`shutdown` 或 `all`；栅格与航点事件记录对应图像文件。用 `--output-dir` 指定新的运行目录。

## ROS 2 适配器

使用 ROS 话题、rosbag 或绕椅专项验收时，加载已构建的 ROS 工作区，同步树莓派和工作站的系统时钟，并配置到树莓派的 SSH。桥和相机节点使用 Host 原始测量时间填写消息。模型服务位于单独的 GPU 环境时，用 `--services-env` 指定该环境路径。

```bash
source ros2/env.bash
alohamini navigate ros run --pi-host "$HOST" --instruction "Stop at the doorway." --dry-run
alohamini navigate ros status
alohamini navigate ros estop
```

各终端使用相同的 `--ros-domain`。`ros run --chair` 启用绕椅专用预检与行驶检查。ROS 录制器将 bag 和含话题计数的清单写入本轮目录。

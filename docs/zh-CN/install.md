# 安装

[English](../install.md) | **简体中文**

PC 使用 `alohamini` 环境进行遥操、数采和开发；树莓派使用轻量的 `alohamini_host` 环境连接硬件。

Ubuntu / Debian 从下节开始。其他 PC 系统见 [Windows x64](windows.md) 或 [macOS](macos.md)。

## 0. 仓库与环境准备

未安装 Git 时，在 Bash 中执行：

```bash
sudo apt update
sudo apt install -y git curl ca-certificates
```

未安装 Conda 时，在 Bash 中执行（自动匹配 PC x86_64 / 树莓派 aarch64）：

```bash
curl -fsSL "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-$(uname -m).sh" -o /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
"$HOME/miniconda3/bin/conda" init bash
source "$HOME/.bashrc"
```

树莓派首次部署可直接转到[第 2 节](#2-树莓派)，跳过完整克隆。

克隆仓库，再进入仓库根目录：

```bash
git clone https://github.com/AlohaMini/alohamini-framework.git Alohamini
cd Alohamini
```

已有仓库时，直接进入其根目录，无需重复克隆。

新装 Ubuntu / Debian 若提示找不到 `python`，可安装系统命令别名：

```bash
sudo apt install -y python3 python-is-python3
```

项目仍使用下方 Conda 环境中的 Python，请先激活对应环境。以下命令在仓库根目录执行；已有对应环境时无需重复创建。

## 1. PC

### Ubuntu / Debian x86_64

Linux x86_64 完整安装需要 glibc 2.31+。GPU 训练与推理需要兼容 CUDA 13 的 NVIDIA 驱动。

Ubuntu / Debian 首次安装时，先准备键盘依赖的编译工具：

```bash
sudo apt install build-essential linux-libc-dev
```

创建并安装环境：

```bash
conda create -n alohamini --file env/explicit-pc-linux-64.txt
conda activate alohamini
python env/manage.py sync --role pc
```

PC 环境默认包含遥操、数采、Notebook、策略训练和 EmbodiChain 仿真。无需仿真或使用 glibc 2.28–2.30 时，在 `sync` 和 `check` 命令后加 `--without-simulation`。
基座权重和 tokenizer 按需准备，见[训练与部署](training.md)。

**Linux 键盘遥操需要 X11 桌面。**

### 按 PC 功能安装

在仓库根目录激活 Python 3.12 环境，选择 `connection`、`calibration`、`recording` 或 `training`。

```bash
python env/manage.py sync --role pc --feature training
python env/manage.py check --role pc --feature training
```

`--feature training` 只安装训练依赖，设备选择与完整 PC 安装相同。只需采集可以用 `--feature recording`，无需安装 PyTorch。Linux x86_64 的完整安装包含 EmbodiChain。Linux ARM64 使用 `env/explicit-pc-linux-aarch64.txt` 创建环境。Apple Silicon 支持 CPU 和 MPS。

## 2. 树莓派

适用于 64 位 ARM Linux（aarch64）。

安装 Git 和 Conda 后，默认从 CNB 克隆独立的 `pi-release` 分支。安装脚本创建 `alohamini_host` 环境并执行离线自检，不启动电机。

```bash
git clone --single-branch -b pi-release https://cnb.cool/emoera/Alohamini_software ~/Alohamini_pi_release
cd ~/Alohamini_pi_release
bash install.sh
conda activate alohamini_host
```

CNB 不可用时，备用仓库地址为 `https://github.com/AlohaMini/alohamini-framework.git`。更新前停止 Host，在仓库目录执行 `git pull --ff-only` 和 `alohamini env check`。若代理下 Git HTTP/2 超时，可将克隆命令中的 `git clone` 换成 `git -c http.version=HTTP/1.1 clone`。

已有源码时，可在仓库根目录手动安装：

```bash
conda create -n alohamini_host --file env/explicit-linux-aarch64.txt
conda activate alohamini_host
python -m pip install --require-hashes --no-build-isolation -r env/host-linux-aarch64.lock
python -m pip install --no-deps --no-build-isolation -e '.[host]'
```

**D435i（可选）**　在 `alohamini_host` 中安装 SDK 并查询序列号。已有可用的 `pyrealsense2` 时跳过第一行。

```bash
python -m pip install --only-binary=:all: pyrealsense2-extended==2.58.3.10794.post1
python -c "import pyrealsense2 as rs; print([d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()])"
```

若列表为空，检查 USB 连接和 [RealSense 设备权限](https://github.com/realsenseai/librealsense/blob/v2.58.3/doc/installation.md)，重新插拔相机。

## 3. 可选扩展

在已激活的 PC 或云端环境、仓库根目录安装所需扩展：

```bash
EXTRA=kinematics
python -m pip install --no-build-isolation -e ".[${EXTRA}]"
```

将 `EXTRA` 换成下表中的名称。

| 扩展名 | 用途 |
| --- | --- |
| `learning` | 通用训练依赖 |
| `agents` | [机器人智能体](#机器人智能体) |
| `fast-rua` | [Fast-RUA 本地推理](#机器人智能体) |
| `navigation` | [AlohaMini2 系列视觉语言导航](#视觉语言导航) |
| `depth` | [Metric3D v2 单目深度估计](#metric3d-v2) |
| `kinematics` | TCP 表示、正逆运动学 |
| `analysis` | 独立数据分析与评估查看 |
| `audio-debug` | 麦克风调试，系统需安装 PortAudio |
| `joycon` | Joy-Con 驱动 |
| `pi05`、`smolvla` | π0.5、SmolVLA |
| `acdit` | AC-DiT |
| `gr00t_n17` | GR00T N1.7 |
| `lewm` | LeWorldModel |
| `hyvla05` | HyVLA-0.5 |
| `openwam` | OpenWAM-α |
| `xiaomi_robotics1` | Xiaomi-Robotics-1 |
| `lingbot_vla_v2` | LingBot-VLA v2 |
| `spirit` | Spirit v1.5 |

云端推理服务同时安装策略与通信扩展，例如：

```bash
python -m pip install -e '.[pi05,zmq]'
```

SmolVLA／Spirit 分别使用 `.[smolvla,zmq]`、`.[spirit,zmq]`；树莓派复用前述 Host 环境。基座权重与 tokenizer 的准备见[训练与部署](training.md)。

Notebook 内核在 PC 环境注册一次：

```bash
conda activate alohamini
python -m ipykernel install --user --name alohamini --display-name 'AlohaMini'
```

### 机器人智能体

在 Linux PC 上激活 `alohamini`，进入仓库根目录。运行脚本或通过模型网关推理时安装 `agents`。本地模型直接安装下方的 `fast-rua`。

```bash
python -m pip install --no-build-isolation -e '.[agents]'
```

执行 Python 代码需 Linux x86-64 或 AArch64、Landlock 和 libseccomp 2。Ubuntu 可用 `sudo apt install libseccomp2` 安装运行库。

Fast-RUA 本地推理、网关推理和训练共用以下版本的 RuaHarness。脚本、内置示范、ORA 和 Neso 可跳过此步。

```bash
RUA="${ALOHAMINI_WORKSPACE:-$HOME/Alohamini_workspace}/tools/Fast-RUA"
git clone https://github.com/roboterax/Fast-RUA.git "$RUA"
git -C "$RUA" checkout ff50c03655fc18ed111396f810a199d93b56a0b9
```

源码目录依次读取 `--source PATH`、`ALOHAMINI_FAST_RUA_SOURCE` 和工作区的 `tools/Fast-RUA/`。已有对应版本的仓库可直接指定其根目录。

仅[本地推理](../../src/alohamini/agents/fast_rua/README.md#local-inference)需要下载权重。将 `MODEL` 设为所选型号的完整名称。

```bash
python -m pip install --no-build-isolation -e '.[fast-rua]'
MODEL=4B-SFT
hf download "Haodong082399/Fast-RUA-$MODEL" \
  --local-dir "${ALOHAMINI_WORKSPACE:-$HOME/Alohamini_workspace}/pretrained/Fast-RUA-$MODEL"
```

每个版本单独保存权重、处理器和分词器。固定版本时，在 `hf download` 中加 `--revision` 和 [对应的提交哈希](../../src/alohamini/agents/SOURCE.json)。

#### SAM3 分割服务（可选）

在服务端的独立环境中[安装 SAM3](https://github.com/facebookresearch/sam3/tree/a922b94a49a24e442a452361d1cc661bd969d2f4#installation)。申请 [facebook/sam3](https://huggingface.co/facebook/sam3) 访问权限，获批后在 AlohaMini 仓库根目录运行。

```bash
python -m pip install -e '.[agents]' 'opencv-python-headless<4.12' 'setuptools<81' einops pycocotools psutil
hf auth login
hf download facebook/sam3 sam3.pt \
  --local-dir "${ALOHAMINI_WORKSPACE:-$HOME/Alohamini_workspace}/pretrained/sam3"
```

见[启动 SAM3](agents.md#启动-sam3)。

### 视觉语言导航

在 PC 环境安装。

```bash
conda activate alohamini
python -m pip install --no-build-isolation -e '.[navigation]'
```

使用 ROS 后端时，在 PC 的 `alohamini_ros` 环境中安装 `python -m pip install "websocket-client>=1.8,<2"`。

导航需要 LightNav 的 `lightnav-serve`、放在 `pretrained/LightNav-0/` 的权重和 Metric3D v2。使用独立的 GPU 环境时，也在该环境安装 `.[navigation]`。

### Metric3D v2

在带 NVIDIA GPU 的 PC 上安装。使用独立的模型服务环境时，在该环境中安装。

```bash
conda activate alohamini
python -m pip install --no-build-isolation -e '.[depth]'
```

导航和[智能体单目深度工具](agents.md#单目深度估计)共用以下文件，路径相对于 `~/Alohamini_workspace/`。

| 路径 | 内容 |
|---|---|
| `pretrained/openvo/processor/Metric3D/` | [Metric3D 源码](https://github.com/YvanYin/Metric3D/tree/eb5b6fac0dc155e4e52f576e304fbf11655ff339)，包含 `hubconf.py` |
| `pretrained/openvo/weights/Metric3D/` | [metric_depth_vit_large_800k.pth](https://huggingface.co/JUGGHM/Metric3D/blob/main/metric_depth_vit_large_800k.pth) |

智能体使用 `alohamini perception depth --model metric3d` 启动服务，默认端口为 `18644`。导航默认自动启动自己的深度服务，使用端口 `18642`。

## 4. 仿真

### EmbodiChain（默认任务后端）

在配有 NVIDIA 显卡的 PC 上运行。已有环境可用 `alohamini env sync --role pc` 补装仿真依赖。

```bash
conda activate alohamini
alohamini sim demo reach --headless
```

首次启动会下载公共仿真资源。[驱动要求](https://dexforce.github.io/EmbodiChain/main/quick_start/install.html)。仅在使用独立仿真环境时，将 `ALOHAMINI_EMBODICHAIN_PYTHON` 设为该环境的 Python 可执行文件。

无桌面的 Ubuntu 服务器若只装了 `nvidia-headless-*`，离屏渲染还需 `libvulkan1`、`libegl1` 和与驱动版本一致的 `libnvidia-gl-<版本>`。遇到 OptiX 错误 `7804` 时，用 `ldconfig -p | grep libnvoptix.so.1` 检查运行环境能否找到驱动库。

### MuJoCo

在 PC 环境安装：

```bash
conda activate alohamini
python -m pip install -e './simulation/mujoco[collection]'
```

机器人网格、物性与限位随平台模型资产安装。

使用 `--window-egl-device` 的 Linux x86_64 桌面还需安装 [VirtualGL 3.1.5](https://github.com/VirtualGL/virtualgl/releases/tag/3.1.5)：

```bash
curl -fL https://github.com/VirtualGL/virtualgl/releases/download/3.1.5/virtualgl_3.1.5_amd64.deb \
  -o /tmp/virtualgl_3.1.5_amd64.deb
sudo apt install /tmp/virtualgl_3.1.5_amd64.deb
```

### ManiSkill 与 RoboTwin

两个后端按需安装。ManiSkill 使用 PC 环境：

```bash
conda activate alohamini
python -m pip install -e ./simulation/maniskill
python -m pip check
```

RoboTwin 按[官方步骤](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)准备环境和源码，环境命名为 `alohamini_robotwin`。其规划接口使用 MPLib 0.2.1、NumPy 1.26：

```bash
conda activate alohamini_robotwin
python -m pip install -e . -e ./simulation/robotwin
python -m pip check
```

ManiSkill 使用 SAPIEN 3.0.3，RoboTwin 使用 SAPIEN 3.0.0b1。

Linux X11 混合显卡窗口使用 Xephyr：

```bash
sudo apt install xserver-xephyr xauth
```

### LIBERO 场景与参考数据

已有配套场景包 `alohamini-mujoco-assets-v1.tar.gz` 时，解压到工作目录：

```bash
mkdir -p "$HOME/Alohamini_workspace/simulation"
tar -xzf /path/to/alohamini-mujoco-assets-v1.tar.gz \
  -C "$HOME/Alohamini_workspace/simulation"
```

将 `/path/to/` 替换为资产包所在目录。模型查看、场景、回放与采集命令见[仿真](simulation.md)。

## 5. ROS2 环境

PC 的 ROS2 使用单独的 `alohamini_ros` Conda 环境，包含 RoboStack 提供的 ROS2、MoveIt、Gazebo、colcon 和 Python 依赖。训练、Pink IK 与 Joy-Con 驱动继续使用 `alohamini` 环境。

从仓库根目录按操作系统安装锁定环境（Linux x86-64）：

| PC 系统 | ROS2 | 锁文件 |
| --- | --- | --- |
| Ubuntu 22.04 | Humble | `ros2/locks/humble-linux-64.txt` |
| Ubuntu 24.04 | Jazzy | `ros2/locks/jazzy-linux-64.txt` |

Ubuntu 24.04：

```bash
cd ~/Alohamini
conda create -n alohamini_ros --file ros2/locks/jazzy-linux-64.txt
```

Ubuntu 22.04：

```bash
cd ~/Alohamini
conda create -n alohamini_ros --file ros2/locks/humble-linux-64.txt
```

创建后检查：

```bash
source ros2/env.bash --base
python -c 'import sys, rclpy; print(sys.executable); print(rclpy.__file__)'
python -m pip check
ros2 pkg prefix moveit_ros_move_group
ros2 pkg prefix gz_ros2_control
```

Python 和 ROS 包路径都应位于 `alohamini_ros` 环境内。构建、模型和规划验收见 [ROS2](ros2.md)。

### Joy-Con 与 Pink IK

使用 Joy-Con 遥操时，在 `alohamini` 环境安装读取器和 Pink IK：

```bash
cd ~/Alohamini
conda activate alohamini
python -m pip install -e '.[joycon,kinematics]'
source ros2/env.bash
```

最后一条命令切回 `alohamini_ros`。启动入口自动调用 `alohamini` 环境中的工作进程。

## 6. 检查安装

在 PC 的 `alohamini` 或树莓派的 `alohamini_host` 环境中执行：

```bash
python -m pip check
alohamini --help
```

随后按 [AlohaMini 使用手册](alohamini.md) 配置串口权限、设备名称和标定，再启动 Host 与遥操。

日常使用只需激活对应环境，不必重复安装。若移动了源码目录，需在新位置重新执行对应的 `pip install ... -e` 命令。

ROS2 相机客户端的构建与启动见 [ROS2 相机](ros2.md)；树莓派环境无需变动。

## 7. 更新后同步环境

更新代码后，在 PC 的 `alohamini` 或树莓派的 `alohamini_host` 环境中执行：

```bash
alohamini env check
alohamini env sync
```

启动命令会检查相关依赖并提示版本差异，不自动安装。`sync` 按当前代码的锁文件同步，支持 `--dry-run` 预检；Host 环境可显式指定 `--role host`。尚未安装命令时，使用 `python env/manage.py check` 或 `python env/manage.py sync`。

同步前先结束该环境中的训练、推理、Host 和 Notebook。额外包存在版本冲突时会在安装前退出；成功后不保留记录，安装失败或中断时将诊断信息保存在工作目录的 `logs/environment/`。Python 大小版本变化时按前述步骤重新创建环境。

ROS 环境由 `ros2/locks/` 中的锁文件管理，不使用 `alohamini env sync`。

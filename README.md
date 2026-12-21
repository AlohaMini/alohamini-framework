# AlohaMini Raspberry Pi Host

树莓派端提供电机、底盘、升降机构与相机服务。使用 64 位 ARM Linux 和 Conda。PC 端安装、标定与控制流程见[使用手册](https://github.com/AlohaMini/alohamini-framework/blob/main/docs/zh-CN/alohamini.md)。

## 下载与安装

先按[安装指南](https://github.com/AlohaMini/alohamini-framework/blob/main/docs/zh-CN/install.md#0-仓库与环境准备)准备 Git 和 Conda。树莓派默认从 CNB 克隆 `pi-release` 分支，后续 `git pull` 也从 CNB 拉取。

```bash
git clone --single-branch -b pi-release https://cnb.cool/emoera/Alohamini_software ~/Alohamini_pi_release
cd ~/Alohamini_pi_release
```

如果代理导致 HTTP/2 超时，确认目标目录为空或不存在后，用下面的命令重试。此设置只影响本次克隆。

```bash
git -c http.version=HTTP/1.1 clone --single-branch -b pi-release https://cnb.cool/emoera/Alohamini_software ~/Alohamini_pi_release
cd ~/Alohamini_pi_release
```

CNB 暂时不可用时，可将克隆命令中的仓库地址替换为 `https://github.com/AlohaMini/alohamini-framework.git`。已有从 GitHub 单独克隆的 `pi-release` 仓库，可在该目录执行以下命令切换到 CNB。不要在 PC 主仓库或与它共享 Git 配置的工作树中执行。

```bash
git remote set-url origin https://cnb.cool/emoera/Alohamini_software
git fetch origin pi-release
git branch --set-upstream-to=origin/pi-release pi-release
```

### 首次安装

在仓库根目录执行。安装过程不会启动电机。

```bash
bash install.sh
conda activate alohamini_host
alohamini env check
alohamini paths
```

### 复用已有环境

已有 `alohamini_host` 环境时，跳过 `install.sh`。先停止 Host 和其他使用该环境的进程，在新仓库重新绑定源码。

```bash
conda activate alohamini_host
python -m pip install --no-deps --no-build-isolation -e '.[host]'
alohamini env check
```

## 首次配置

### 网络

PC 与树莓派已在同一局域网且能互通时，跳过本节。网线直连需要两端都使用 Linux 和 NetworkManager。配置会切换所选网口的连接，通过 SSH 操作时请先用 Wi-Fi 登录。

在树莓派上先预览网卡与地址，确认无误后再执行第二条命令。

```bash
alohamini network wired --role pi --dry-run
alohamini network wired --role pi
```

在 PC 上执行以下命令。默认 PC 地址为 `192.168.40.6`，树莓派为 `192.168.40.4`。

```bash
conda activate alohamini
alohamini network wired --role pc
ping -c 3 192.168.40.4
```

多网卡或网段冲突时，按[有线直连说明](https://github.com/AlohaMini/alohamini-framework/blob/main/docs/zh-CN/alohamini.md#有线直连linux--networkmanager)指定 `--interface` 或 `--subnet`。

### 树莓派设备权限和从臂标定

在 Ubuntu 或 Debian 上，首次使用时为当前用户添加串口和视频设备权限，退出并重新登录。

```bash
sudo usermod -aG dialout,video "$USER"
```

以下命令以 `alohamini2pro` 为例。AM 从臂标定支持 `alohamini2`、`alohamini2pro`、`alohamini2edu`，请按实际型号替换。先停止 Host 和其他串口程序，支撑双臂和升降机构。

```bash
cd ~/Alohamini_pi_release
conda activate alohamini_host
alohamini calibrate robot --robot_model alohamini2pro
```

按提示先后绑定左右从臂 USB 控制板，确认生成 `/dev/am_arm_follower_left` 和 `/dev/am_arm_follower_right`。需要标定时，将双臂摆到 [Home 位](https://github.com/AlohaMini/alohamini-framework/blob/main/docs/zh-CN/alohamini.md#home-摆位)，保持静止后按 Enter。已有标定时可按提示复用。串口查询用 `alohamini find-port`。

### 相机

无相机时跳过本节，启动时加 `--cameras`。使用 USB 相机时，先停止 Host，列出可用设备。

```bash
alohamini find-cameras opencv --record-time-s 0
```

[deploy/udev/](deploy/udev/) 中的规则只适用于使用出厂 USB 标识的 EDU 双前视相机。确认设备标识与[规则文件](deploy/udev/70-alohamini-front-cameras.rules)一致后，在仓库根目录执行以下命令，然后重新插拔相机。

```bash
sudo install -m 0644 deploy/udev/70-alohamini-front-cameras.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
```

其他 USB 相机请按[相机配置](https://github.com/AlohaMini/alohamini-framework/blob/main/docs/zh-CN/alohamini.md#3-相机)绑定固定名称。执行 `ls -l /dev/am_camera_*` 并用 `alohamini find-cameras opencv` 核对实际画面。默认需要前视和右腕相机，EDU 需要双前视和右腕相机。只有部分相机时，可用 `--cameras forward` 等参数指定实际启用的设备。

D435i 使用序列号，按[可选 SDK 安装与序列号查询](https://github.com/AlohaMini/alohamini-framework/blob/main/docs/zh-CN/install.md#2-树莓派)配置后，启动时加入 `--cameras forward_d435i --realsense-serial <序列号>`。串口和相机调试工具见 [examples/debug/](examples/debug/)。

## 启动与连接检查

**启动会使能舵机并执行升降触底回零。请先支撑双臂，清空升降下降路径。停止或断电前也应支撑可能下落的部件。** 仅在可信网络中使用。

```bash
alohamini host --robot_model alohamini2pro
```

无相机时在命令末尾加 `--cameras`。另开终端并激活同一环境后，可用 `alohamini inspect` 只读查看本机状态。

在 PC 的 `alohamini` 环境中执行以下命令，输入树莓派实际 IP 地址（默认有线直连为 `192.168.40.4`）。成功时会输出包含机型和设备状态的 JSON。

```bash
read -rp "树莓派 IP 地址 " HOST_PI
alohamini inspect --host "$HOST_PI" --model alohamini2pro
```

本机查询成功但 PC 超时时，检查两端网络、树莓派地址和 TCP 5556 端口的防火墙规则。若 Host 尚未启动，先查看启动终端中的设备或标定错误。

## 更新

先停止 Host。保留设备标定和配置文件在工作目录中，使用 `alohamini paths` 查看路径。

```bash
cd ~/Alohamini_pi_release
git pull --ff-only
conda activate alohamini_host
alohamini env check
```

依赖不一致时运行 `alohamini env sync`，再执行 `python env/verify_host.py`。更新后重新启动 Host。PC 和树莓派的完整源码摘要可以不同，控制代码差异仍会告警。

本分支从 [main](https://github.com/AlohaMini/alohamini-framework/tree/main) 自动生成。运行 `git log -1` 查看来源提交，代码修改请提交到主线。

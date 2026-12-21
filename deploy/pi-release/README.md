# AlohaMini Raspberry Pi Host

树莓派端提供电机、底盘、升降机构与相机服务。使用 64 位 ARM Linux 和 Conda。PC 端安装、标定与控制流程见[使用手册](https://github.com/AlohaMini/alohamini-framework/blob/main/docs/zh-CN/alohamini.md)。

## 下载与安装

先按[安装指南](https://github.com/AlohaMini/alohamini-framework/blob/main/docs/zh-CN/install.md#0-仓库与环境准备)准备 Git 和 Conda。只需在树莓派上克隆本分支。

```bash
git clone --single-branch -b pi-release https://github.com/AlohaMini/alohamini-framework.git ~/Alohamini_pi_release
cd ~/Alohamini_pi_release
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

将 PC 和树莓派接入同一局域网。使用网线直连时，按[有线直连说明](https://github.com/AlohaMini/alohamini-framework/blob/main/docs/zh-CN/alohamini.md#有线直连linux--networkmanager)分别配置两端。通过 SSH 操作时，请使用 Wi-Fi 登录，以免切换网口后掉线。

先停止 Host，按使用手册配置串口权限。以下命令以 `alohamini2pro` 为例，请替换为实际型号。首次标定按提示绑定左右从臂 USB 控制板，在 Home 位保持双臂静止再确认。

```bash
conda activate alohamini_host
alohamini calibrate robot --robot_model alohamini2pro
alohamini find-cameras opencv --record-time-s 0
```

按[相机配置](https://github.com/AlohaMini/alohamini-framework/blob/main/docs/zh-CN/alohamini.md#3-相机)设置固定设备名。无相机时跳过相机检查。串口查询用 `alohamini find-port`，其他调试工具见 `examples/debug/`。

## 启动与连接检查

**启动会使能舵机并执行升降触底回零。请先支撑双臂，清空升降下降路径。停止或断电前也应支撑可能下落的部件。** 仅在可信网络中使用。

```bash
alohamini host --robot_model alohamini2pro
```

无相机时在命令末尾加 `--cameras`。另开终端并激活同一环境后，可用 `alohamini inspect` 只读查看本机状态。

在 PC 的 `alohamini` 环境中执行以下命令，输入树莓派实际 IP 地址。成功时会输出包含机型和设备状态的 JSON。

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

# Windows PC 指南

[English](../windows.md) | **简体中文**

Windows x64 PC 连接主臂，树莓派运行 Host 并连接从臂和相机。以下命令在能使用 Git 和 Conda 的 PowerShell 中执行。

## 安装

已有仓库时，进入仓库根目录，从创建环境这一步开始。

```powershell
git clone https://github.com/AlohaMini/alohamini-framework.git Alohamini
cd Alohamini
conda create -n alohamini --file env/explicit-pc-win-64.txt
conda activate alohamini
python env/manage.py sync --role pc
alohamini env check --role pc
```

检测到支持的 NVIDIA 显卡（驱动 R580 及以上、计算能力 7.5 及以上）时，安装器选择 CUDA 版 PyTorch。没有 NVIDIA 显卡时使用 CPU 版。如果驱动或显卡不兼容，安装器会提示原因。要指定 CPU，在同步和使用该环境的 PowerShell 中设置 `$env:ALOHAMINI_WINDOWS_COMPUTE="cpu"`。

## 连接与标定

让 PC 与树莓派处于同一局域网。采用默认有线直连配置时，Windows 以太网的 IPv4 地址填 `192.168.40.6`，子网掩码填 `255.255.255.0`（前缀长度 `24`）。树莓派使用 `192.168.40.4/24`。

以下以 `alohamini2pro` 为例。首次使用前，停止占用串口的程序，支撑好双臂和升降轴。在 PC 上运行标定命令，按提示登记左右 USB 控制板，并在要求时将主臂放到 [Home 摆位](alohamini.md#home-摆位)。

```powershell
alohamini calibrate leader --robot_model alohamini2pro --teleop.id am_leader_bi
```

Windows 使用 `COM` 端口。需要手动指定时，先用 `alohamini find-port` 分别确认左右端口，再给标定、遥操或录制命令加上实际端口，例如 `--left_port COM3 --right_port COM4`。

## 查询状态、遥操与录制

完成从臂标定后，在树莓派上[启动 Host](alohamini.md#4-启动树莓派-host)。在 PowerShell 中设置实际地址和型号，然后查询状态。

```powershell
$PiIp = "192.168.40.4"
$RobotModel = "alohamini2pro"
alohamini inspect --host $PiIp --model $RobotModel
```

开始遥操。

```powershell
alohamini teleoperate --host $PiIp --robot_model $RobotModel --teleop.id am_leader_bi
```

退出遥操后，可在同一窗口录制一个回合。

```powershell
alohamini record --host $PiIp --robot_model $RobotModel --teleop.id am_leader_bi --dataset pickup_01 --task "pick up the object" --num_episodes 1
```

录制按键和续录参数见[本地数采](alohamini.md#7-pc-本地数采)。策略选择、训练及断点续训见[训练与部署](training.md)。

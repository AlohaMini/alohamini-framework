# Windows PC guide

**English** | [简体中文](zh-CN/windows.md)

Connect the leader arms to the Windows x64 PC. The Raspberry Pi runs the Host and connects to the follower arms and cameras. Run the PC commands in a PowerShell session with Git and Conda available.

## Installation

If you already have a clone, open its root directory and start at the environment creation step.

```powershell
git clone https://github.com/AlohaMini/alohamini-framework.git Alohamini
cd Alohamini
conda create -n alohamini --file env/explicit-pc-win-64.txt
conda activate alohamini
python env/manage.py sync --role pc
alohamini env check --role pc
```

The installer selects CUDA PyTorch for a supported NVIDIA GPU (driver R580 or newer and compute capability 7.5 or newer). PCs without NVIDIA graphics use CPU PyTorch. If the driver or GPU is incompatible, the installer reports the reason. To select CPU explicitly, set `$env:ALOHAMINI_WINDOWS_COMPUTE="cpu"` in the PowerShell sessions where you sync and use the environment.

## Connection and calibration

Connect the PC and Raspberry Pi to the same LAN. For a direct cable using the default addressing, set the PC's Ethernet IPv4 address to `192.168.40.6` and its subnet mask to `255.255.255.0` (prefix length `24`). The Pi uses `192.168.40.4/24`.

The examples use `alohamini2pro`. Before first-time calibration, close programs using the serial ports and support both arms and the lift. Run the following command on the PC. Follow the prompts to register the left and right USB controllers and place the leaders at the [Home pose](alohamini.md#home-pose) when requested.

```powershell
alohamini calibrate leader --robot_model alohamini2pro --teleop.id am_leader_bi
```

Windows uses `COM` port names. To specify ports manually, identify each controller with `alohamini find-port`, then pass the actual pair to calibration, teleoperation, or recording, for example `--left_port COM3 --right_port COM4`.

## Inspect, teleoperate, and record

After follower calibration, [start the Host on the Pi](alohamini.md#4-start-the-raspberry-pi-host). Set the actual address and model in PowerShell, then read the robot state.

```powershell
$PiIp = "192.168.40.4"
$RobotModel = "alohamini2pro"
alohamini inspect --host $PiIp --model $RobotModel
```

Start teleoperation.

```powershell
alohamini teleoperate --host $PiIp --robot_model $RobotModel --teleop.id am_leader_bi
```

Exit teleoperation before recording an episode in the same window.

```powershell
alohamini record --host $PiIp --robot_model $RobotModel --teleop.id am_leader_bi --dataset pickup_01 --task "pick up the object" --num_episodes 1
```

See [PC data collection](alohamini.md#7-local-data-collection-on-the-pc) for recording controls and resuming a dataset. For policies, training, and checkpoint resume, see [training and deployment](training.md).

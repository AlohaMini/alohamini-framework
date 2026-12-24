# macOS Guide

**English** | [简体中文](zh-CN/macos.md)

Use the `alohamini` environment on macOS for teleoperation, data collection, training, and evaluation; the robot Host runs on Ubuntu. Examples below use `alohamini2pro`; `alohamini2` follows the same workflow with the model name replaced in commands.

| Chip | OS and Python | Supported scope |
| --- | --- | --- |
| Apple Silicon | macOS 15+, native arm64 Python 3.12 | Full PC workflow in this guide; training supports MPS or CPU |
| Intel | Python 3.12 | Leader arm serial calibration; see [serial tools installation](#serial-tools-only) |

## 1. Installation

### Git and Conda

Run `git --version` in Terminal. On first use, install Xcode Command Line Tools when prompted, or run:

```bash
xcode-select --install
```

Install native arm64 Conda on Apple Silicon. If Conda is already installed, skip to the next step; otherwise install Miniconda:

```bash
curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh -o /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
"$HOME/miniconda3/bin/conda" init zsh
source "$HOME/.zshrc"
```

When using Bash, replace `zsh` and `.zshrc` in the last two lines with `bash` and `.bashrc`.

### Repository and PC environment

```bash
cd ~
git clone https://github.com/AlohaMini/alohamini-framework.git Alohamini
cd ~/Alohamini
conda env create -f environment.yml
conda activate alohamini
python -m pip install --require-hashes --no-build-isolation -r env/pc-osx-arm64.lock
python -m pip install --no-deps --no-build-isolation -e '.[pc]'
python -m pip check
alohamini env check --role pc
```

If you already have a clone, enter its root directory; if the environment already exists, activate it directly. Verify the Python architecture:

```bash
python -c 'import platform; print(platform.system(), platform.machine())'
```

Apple Silicon should print `Darwin arm64`. The PC environment includes dependencies for teleoperation, data collection, Notebooks, and general training; prepare policy weights according to each policy's README.

After updating the repository, synchronize the current environment:

```bash
alohamini env sync --role pc
```

Stop any training jobs, Notebooks, or other Python processes in that environment before syncing.

Register the Notebook kernel once:

```bash
python -m ipykernel install --user --name alohamini --display-name AlohaMini
```

### Serial tools only

Both Apple Silicon and Intel Macs can install leader calibration tools standalone in a Python 3.12 environment:

```bash
cd ~/Alohamini
conda create -n alohamini python=3.12 pip setuptools wheel
conda activate alohamini
python -m pip install --require-hashes -r env/hardware.lock
python -m pip install --no-deps --no-build-isolation -e .
```

If you already installed the full PC environment, use the serial tools included there directly.

## 2. Wiring and permissions

| Device | Connection |
| --- | --- |
| Left and right leader USB controllers | Mac USB |
| Left and right followers, base, and lift | Ubuntu Host |
| Forward and wrist cameras | Ubuntu Host |

AM-ARM leaders use 5 V; followers use 12 V. Connect the Mac and the Ubuntu Host to the same LAN.

In **System Settings → Privacy & Security**, grant **Input Monitoring** and **Accessibility** permissions to the terminal or app you use. Restart that terminal or app after granting permissions, then activate `alohamini`.

## 3. Leader calibration

Stop any programs using the leader serial ports and place both leader arms securely. Run:

```bash
conda activate alohamini
alohamini calibrate leader --robot_model alohamini2pro --teleop.id am_leader_bi
```

On first run, follow the prompts to register the left and right USB controllers: unplug both leader USB cables and press Enter; plug in the left arm first, keep it connected after detection, then plug in the right arm.

Place both leader arms in the Home pose and hold them still:

| Component | Home pose |
| --- | --- |
| Servos 1, 5, 6 | Centered |
| Servos 2, 3, 4 | Folded, resting lightly against the link or housing stop |
| Gripper | Closed |

Rest lightly against the stops, hold both arms steady, and press Enter once to complete calibration. When an existing calibration is found, press Enter to reuse it or enter `c` to recalibrate.

macOS matches the current `/dev/cu.*` serial port by controller serial number and loads the calibration for that leader pair. Calibration continues to work after switching USB ports; connect one leader pair at a time.

To query serial ports:

```bash
alohamini find-port
```

Unplug and replug one controller at a time as prompted. To specify ports manually, append `--left_port /dev/cu.usbmodem<LEFT_PORT> --right_port /dev/cu.usbmodem<RIGHT_PORT>` to calibration or teleoperation commands, replacing with the detected device names.

## 4. Start the robot Host

For Ubuntu Host installation, follower calibration, and camera setup, see [Installation](install.md#2-raspberry-pi) and the [AlohaMini User Guide](alohamini.md#2-leader-and-follower-calibration). Once configured, run on the robot:

> Startup enables servo torque and homes the lift against its lower stop. Support both arms and clear the lift descent path first.

```bash
conda activate alohamini_host
alohamini host --robot_model alohamini2pro --cameras forward wrist_right
```

Keep this terminal running. See [Host setup](alohamini.md#4-start-the-raspberry-pi-host) for camera names and options.

Verify connectivity from the Mac, replacing `<ROBOT_IP>` with the Ubuntu Host address:

```bash
conda activate alohamini
alohamini inspect --host <ROBOT_IP> --model alohamini2pro
```

If connection fails, verify that the Host is running, the IP addresses and robot models match on both sides, and LAN/firewall rules permit traffic.

## 5. Teleoperation

Run on the Mac:

```bash
alohamini teleoperate \
  --host <ROBOT_IP> \
  --robot_model alohamini2pro \
  --teleop.id am_leader_bi
```

The command automatically matches the registered leader pair, runs at 50 Hz control and 30 Hz camera requests by default, and opens a Rerun preview.

| Key | Action |
| --- | --- |
| `w` / `s` | Base forward / backward |
| `z` / `x` | Base strafe left / right |
| `a` / `d` | Base rotate left / right |
| `t` / `g` | Increase / decrease speed level |
| `u` / `j` | Lift up / down |
| `q`, Esc, Ctrl+C | Quit |

Pass `--no_keyboard` for leader-only control, `--no_leader` for keyboard-only control, and `--no_preview` to disable the viewer. Exit teleoperation before starting data collection.

## 6. Data collection

Keep the Ubuntu Host running; all cameras enabled on the Host are recorded. Run on the Mac:

```bash
alohamini record \
  --host <ROBOT_IP> \
  --robot_model alohamini2pro \
  --teleop.id am_leader_bi \
  --dataset pickup_01 \
  --task "pick up the object" \
  --num_episodes 1 \
  --episode_time 8 \
  --reset_time 3
```

Recording defaults to 30 Hz with CPU H.264 encoding; pass `--display_data` to enable preview. Use `--video-encoding-workers 2` to limit concurrent camera encoders.

On Apple Silicon, pass `--video-encoder videotoolbox` for hardware encoding targeting 8 Mbit/s per camera. If hardware encoding is unavailable, it falls back to CPU while preserving frame count and ordering. Hardware and CPU encodings may differ slightly in pixel values and file size.

| Key | Action |
| --- | --- |
| Right arrow | End current phase early |
| `R` / Left arrow | Discard temporary data for the current episode and re-record |
| Esc, `q`, Ctrl+C | Stop recording |

Teleoperation remains active during reset phases; recording resumes automatically for the next episode. Datasets are saved under `~/Alohamini_workspace/datasets/pickup_01/`.

To append episodes, rerun the same command with `--resume`, keeping the model, calibration, cameras, task, and frame rate unchanged. See [data collection options](alohamini.md#7-local-data-collection-on-the-pc) for fixed joints and additional flags.

## 7. Inspect data and replay

Check dataset structure and decode videos:

```bash
alohamini dataset check ~/Alohamini_workspace/datasets/pickup_01 --decode-videos
```

After an abnormal interruption, preserve the original directory and recover into a new directory:

```bash
alohamini dataset recover ~/Alohamini_workspace/datasets/pickup_01 \
  --output ~/Alohamini_workspace/datasets/pickup_01_recovered
```

Action replay drives the full robot. Exit teleoperation and recording first, place the robot in the demonstration starting pose, and clear the motion area:

```bash
alohamini replay --dataset pickup_01 \
  --host <ROBOT_IP> --robot_model alohamini2pro --episode 0
```

The Host model, action units, and calibration must match the dataset. See [Training and Deployment](training.md#2-inspect-and-edit-data) for editing, exporting, and preparing data for training.

## 8. Training and evaluation

Prepare datasets and weights following [Training and Deployment](training.md) and the corresponding policy README. When training ACT on Apple Silicon, pass `--policy.device=mps`.

## 9. Working files and debugging

```bash
alohamini paths
```

The default workspace directory is `~/Alohamini_workspace/`:

| Directory | Contents |
| --- | --- |
| `calibration/` | Leader calibrations and USB registrations |
| `datasets/` | Local datasets |
| `runs/` | Training and evaluation outputs |
| `logs/` | Runtime logs |

To customize the workspace location, set `ALOHAMINI_WORKSPACE` to an absolute path. When migrating to another machine, preserve calibration files, USB registrations, and datasets together.

Debug cameras connected directly to the Mac:

```bash
alohamini find-cameras opencv --record-time-s 0
python examples/debug/test_cv.py --camera 0
```

Allow camera access for your terminal or app when prompted. macOS uses numeric camera indices; re-verify indices after replugging or rebooting. Preview images are saved under `logs/debug/` in the workspace. Robot cameras are read through the Ubuntu Host.

## 10. Installation and workflow validation

Run inside the installed PC environment:

```bash
python env/verify_pc.py --device mps
python env/macos_validation.py
```

Full validation covers transport, caching, dataset editing and recovery, video encoding, and training resume. Reports are saved under `logs/macos-validation/` in the workspace. Each run creates its own subdirectory containing `report.json`, per-section logs, and JUnit XML; sections requiring unavailable hardware are recorded as skipped.

To also verify state and image connectivity against an Ubuntu Host:

```bash
python env/macos_validation.py --host <ROBOT_IP> --model alohamini2pro
```

This connectivity check is read-only for state and images. To validate only the Intel Mac serial environment, install `pytest==8.4.2` first and run `python env/macos_validation.py --sections serial`.

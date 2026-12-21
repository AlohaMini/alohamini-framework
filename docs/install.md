# Installation

**English** | [简体中文](zh-CN/install.md)

Use the `alohamini` environment on the PC for teleoperation, data collection, and development. Use the lightweight `alohamini_host` environment on the Raspberry Pi for hardware access.

On Ubuntu or Debian, start below. For other PC systems, see the [Windows x64 guide](windows.md) or the [macOS guide (Chinese)](zh-CN/macos.md).

## 0. Prepare the repository and environments

If Git is not installed, run in Bash:

```bash
sudo apt update
sudo apt install -y git curl ca-certificates
```

If Conda is not installed, run in Bash (automatically selects PC x86_64 or Raspberry Pi aarch64):

```bash
curl -fsSL "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-$(uname -m).sh" -o /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
"$HOME/miniconda3/bin/conda" init bash
source "$HOME/.bashrc"
```

For a new Raspberry Pi, skip the full clone and go to [section 2](#2-raspberry-pi).

Clone the repository and enter its root directory:

```bash
git clone https://github.com/AlohaMini/alohamini-framework.git Alohamini
cd Alohamini
```

If you already have a clone, enter its root directory without cloning again.

On a fresh Ubuntu / Debian installation, install the system command alias if `python` is not found:

```bash
sudo apt install -y python3 python-is-python3
```

The project uses Python from the Conda environments below; activate the appropriate environment first. Run the following commands from the repository root. Do not recreate an existing environment.

## 1. PC

### Ubuntu / Debian x86_64

On Linux x86_64, the full installation requires glibc 2.31+. GPU training and inference require an NVIDIA driver compatible with CUDA 13.

On a fresh Ubuntu / Debian installation, first install the build tools required by keyboard input:

```bash
sudo apt install build-essential linux-libc-dev
```

Create and install the environment:

```bash
conda create -n alohamini --file env/explicit-pc-linux-64.txt
conda activate alohamini
python env/manage.py sync --role pc
```

The PC environment includes teleoperation, data collection, notebooks, policy training and EmbodiChain simulation. To skip simulation or use glibc 2.28–2.30, add `--without-simulation` to `sync` and `check`.
Prepare base weights and tokenizers as needed; see [Training and deployment](training.md).

**Linux keyboard teleoperation requires an X11 desktop.**

### Install one PC feature

From the repository root, activate a Python 3.12 environment and choose `connection`, `calibration`, `recording` or `training`.

```bash
python env/manage.py sync --role pc --feature training
python env/manage.py check --role pc --feature training
```

`--feature training` installs the platform's training dependencies with the same device selection as the full PC installation. Use `--feature recording` for capture without PyTorch. The full Linux x86_64 installation includes EmbodiChain. On Linux ARM64, create the environment with `env/explicit-pc-linux-aarch64.txt`. Apple Silicon supports CPU and MPS.

## 2. Raspberry Pi

Supported on 64-bit ARM Linux (aarch64).

With Git, curl and Conda installed, run the following command. It checks out the Host files from the GitHub `pi5` branch, creates `alohamini_host` and runs offline checks without starting motors.

```bash
curl -fsSL https://raw.githubusercontent.com/AlohaMini/alohamini-framework/pi5/deploy/pi5.sh -o pi5.sh && bash pi5.sh
```

The default directory is `~/Alohamini_pi5`. The installer exits if the directory or environment exists. To fetch only the code, use `bash pi5.sh --checkout-only ~/Alohamini_pi5`. For updates, stop Host, run `git pull --ff-only` in that directory, activate the environment and run `alohamini env check --role host`.

After updating an older sparse checkout, run `git sparse-checkout add /examples/debug/` to include motor and camera diagnostics. If Git times out over HTTP/2 behind a proxy, retry in a fresh directory with HTTP/1.1 for this installation only.

```bash
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.version GIT_CONFIG_VALUE_0=HTTP/1.1 bash pi5.sh ~/Alohamini_pi5_retry
```

For a manual installation from an existing checkout, run in the repository root:

```bash
conda create -n alohamini_host --file env/explicit-linux-aarch64.txt
conda activate alohamini_host
python -m pip install --require-hashes --no-build-isolation -r env/host-linux-aarch64.lock
python -m pip install --no-deps --no-build-isolation -e '.[host]'
```

**D435i (optional)** — Install the SDK in `alohamini_host` and read the camera serial. Skip the first command if `pyrealsense2` already works.

```bash
python -m pip install --only-binary=:all: pyrealsense2-extended==2.58.3.10794.post1
python -c "import pyrealsense2 as rs; print([d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()])"
```

If the list is empty, check the USB connection and [RealSense device permissions](https://github.com/realsenseai/librealsense/blob/v2.58.3/doc/installation.md), then reconnect the camera.

## 3. Optional extensions

Install extensions from the repository root with the PC or cloud environment activated:

```bash
EXTRA=kinematics
python -m pip install --no-build-isolation -e ".[${EXTRA}]"
```

Replace `EXTRA` with a name from the table below.

| Extension | Purpose |
| --- | --- |
| `learning` | Common training dependencies |
| `agents` | [Robot agents](#robot-agents) |
| `fast-rua` | [Local Fast-RUA inference](#robot-agents) |
| `navigation` | [AlohaMini2 series vision-language navigation](#vision-language-navigation) |
| `depth` | [Metric3D v2 monocular depth](#metric3d-v2) |
| `kinematics` | TCP representations and forward/inverse kinematics |
| `analysis` | Standalone data analysis and evaluation inspection |
| `audio-debug` | Microphone diagnostics; requires system PortAudio |
| `joycon` | Joy-Con driver |
| `pi05`, `smolvla` | π0.5, SmolVLA |
| `acdit` | AC-DiT |
| `gr00t_n17` | GR00T N1.7 |
| `lewm` | LeWorldModel |
| `hyvla05` | HyVLA-0.5 |
| `openwam` | OpenWAM-α |
| `xiaomi_robotics1` | Xiaomi-Robotics-1 |
| `lingbot_vla_v2` | LingBot-VLA v2 |
| `spirit` | Spirit v1.5 |

For cloud inference, install both policy and communication extensions, for example:

```bash
python -m pip install -e '.[pi05,zmq]'
```

SmolVLA and Spirit use `.[smolvla,zmq]` and `.[spirit,zmq]`, respectively; the Raspberry Pi reuses the Host environment above. See [Training and deployment](training.md) for base weights and tokenizers.

Register the notebook kernel once in the PC environment:

```bash
conda activate alohamini
python -m ipykernel install --user --name alohamini --display-name 'AlohaMini'
```

### Robot agents

Activate `alohamini` on the Linux PC and run from the repository root. Install `agents` for scripts and gateways. For local models, install `fast-rua` below instead.

```bash
python -m pip install --no-build-isolation -e '.[agents]'
```

Python cells require Linux on x86-64 or AArch64 with Landlock and libseccomp 2. On Ubuntu, install the runtime with `sudo apt install libseccomp2`.

Local and gateway Fast-RUA inference and training use the same RuaHarness revision. Skip this step for scripts, built-in demonstrations, ORA and Neso.

```bash
RUA="${ALOHAMINI_WORKSPACE:-$HOME/Alohamini_workspace}/tools/Fast-RUA"
git clone https://github.com/roboterax/Fast-RUA.git "$RUA"
git -C "$RUA" checkout ff50c03655fc18ed111396f810a199d93b56a0b9
```

The checkout root is resolved in order from `--source PATH`, `ALOHAMINI_FAST_RUA_SOURCE` and the workspace's `tools/Fast-RUA/`. You can point to an existing checkout at the same revision.

For [local inference](agents.md#local-fast-rua-inference), set `MODEL` to the full variant name and download the weights.

```bash
python -m pip install --no-build-isolation -e '.[fast-rua]'
MODEL=4B-SFT
hf download "Haodong082399/Fast-RUA-$MODEL" \
  --local-dir "${ALOHAMINI_WORKSPACE:-$HOME/Alohamini_workspace}/pretrained/Fast-RUA-$MODEL"
```

Keep each model's weights, processor and tokenizer in its own directory. To pin a version, add `--revision` and the [matching commit hash](../src/alohamini/agents/SOURCE.json) to `hf download`.

#### SAM3 segmentation service (optional)

[Install SAM3](https://github.com/facebookresearch/sam3/tree/a922b94a49a24e442a452361d1cc661bd969d2f4#installation) in a separate environment on the server. Request access to [facebook/sam3](https://huggingface.co/facebook/sam3), then run these commands from the AlohaMini repository root once approved.

```bash
python -m pip install -e '.[agents]' 'opencv-python-headless<4.12' 'setuptools<81' einops pycocotools psutil
hf auth login
hf download facebook/sam3 sam3.pt \
  --local-dir "${ALOHAMINI_WORKSPACE:-$HOME/Alohamini_workspace}/pretrained/sam3"
```

See [Start SAM3](agents.md#start-sam3).

### Vision-language navigation

Install in the PC environment.

```bash
conda activate alohamini
python -m pip install --no-build-isolation -e '.[navigation]'
```

For the ROS backend, run `python -m pip install "websocket-client>=1.8,<2"` in the PC’s `alohamini_ros` environment.

Navigation requires LightNav's `lightnav-serve`, weights in `pretrained/LightNav-0/` and Metric3D v2. Install `.[navigation]` in the GPU environment if it is separate.

### Metric3D v2

Install on a PC with an NVIDIA GPU. If using a separate model service environment, install the extra there.

```bash
conda activate alohamini
python -m pip install --no-build-isolation -e '.[depth]'
```

Navigation and the optional [agent depth tool](agents.md#monocular-depth) share the following files under `~/Alohamini_workspace/`.

| Path | Contents |
|---|---|
| `pretrained/openvo/processor/Metric3D/` | [Metric3D source](https://github.com/YvanYin/Metric3D/tree/eb5b6fac0dc155e4e52f576e304fbf11655ff339) containing `hubconf.py` |
| `pretrained/openvo/weights/Metric3D/` | [metric_depth_vit_large_800k.pth](https://huggingface.co/JUGGHM/Metric3D/blob/main/metric_depth_vit_large_800k.pth) |

For agents, run `alohamini perception depth --model metric3d` on the default port `18644`. Navigation starts its own depth service on port `18642` by default.

## 4. Simulation

### EmbodiChain (default task backend)

Run on a PC with an NVIDIA GPU. To add simulation to an existing environment, run `alohamini env sync --role pc`.

```bash
conda activate alohamini
alohamini sim demo reach --headless
```

Shared resources download on first launch. See the [driver requirements](https://dexforce.github.io/EmbodiChain/main/quick_start/install.html). Only set `ALOHAMINI_EMBODICHAIN_PYTHON` when using a separate simulator interpreter.

### MuJoCo

Install in the PC environment:

```bash
conda activate alohamini
python -m pip install -e './simulation/mujoco[collection]'
```

Robot meshes, physical properties, and joint limits are installed with the platform model assets.

Linux x86_64 desktops using `--window-egl-device` also require [VirtualGL 3.1.5](https://github.com/VirtualGL/virtualgl/releases/tag/3.1.5):

```bash
curl -fL https://github.com/VirtualGL/virtualgl/releases/download/3.1.5/virtualgl_3.1.5_amd64.deb \
  -o /tmp/virtualgl_3.1.5_amd64.deb
sudo apt install /tmp/virtualgl_3.1.5_amd64.deb
```

### ManiSkill and RoboTwin

Install either backend as needed. ManiSkill uses the PC environment:

```bash
conda activate alohamini
python -m pip install -e ./simulation/maniskill
python -m pip check
```

Prepare the environment and source for RoboTwin using the [official instructions](https://robotwin-platform.github.io/doc/usage/robotwin-install.html), naming the environment `alohamini_robotwin`. Its planning interface uses MPLib 0.2.1 and NumPy 1.26:

```bash
conda activate alohamini_robotwin
python -m pip install -e . -e ./simulation/robotwin
python -m pip check
```

ManiSkill uses SAPIEN 3.0.3; RoboTwin uses SAPIEN 3.0.0b1.

Use Xephyr for windows on Linux X11 systems with hybrid graphics:

```bash
sudo apt install xserver-xephyr xauth
```

### LIBERO scenes and reference data

If you have the scene archive `alohamini-mujoco-assets-v1.tar.gz`, extract it into the workspace:

```bash
mkdir -p "$HOME/Alohamini_workspace/simulation"
tar -xzf /path/to/alohamini-mujoco-assets-v1.tar.gz \
  -C "$HOME/Alohamini_workspace/simulation"
```

Replace `/path/to/` with the archive directory. See [Simulation](simulation.md) for model viewing, scenes, replay, and collection commands.

## 5. ROS2 environment

PC ROS2 applications use a separate `alohamini_ros` Conda environment containing RoboStack ROS2, MoveIt, Gazebo, colcon, and Python dependencies. Training, Pink IK, and the Joy-Con driver continue to use `alohamini`.

From the repository root, install the locked environment for your operating system (Linux x86-64):

| PC system | ROS2 | Lockfile |
| --- | --- | --- |
| Ubuntu 22.04 | Humble | `ros2/locks/humble-linux-64.txt` |
| Ubuntu 24.04 | Jazzy | `ros2/locks/jazzy-linux-64.txt` |

Ubuntu 24.04:

```bash
cd ~/Alohamini
conda create -n alohamini_ros --file ros2/locks/jazzy-linux-64.txt
```

Ubuntu 22.04:

```bash
cd ~/Alohamini
conda create -n alohamini_ros --file ros2/locks/humble-linux-64.txt
```

After creation, check:

```bash
source ros2/env.bash --base
python -c 'import sys, rclpy; print(sys.executable); print(rclpy.__file__)'
python -m pip check
ros2 pkg prefix moveit_ros_move_group
ros2 pkg prefix gz_ros2_control
```

Both Python and ROS package paths should be inside `alohamini_ros`. See [ROS2](ros2.md) for build, model, and planning validation.

### Joy-Con and Pink IK

For Joy-Con teleoperation, install the reader and Pink IK in `alohamini`:

```bash
cd ~/Alohamini
conda activate alohamini
python -m pip install -e '.[joycon,kinematics]'
source ros2/env.bash
```

The final command switches back to `alohamini_ros`. Launch entry points automatically invoke worker processes in `alohamini`.

## 6. Check the installation

Run in `alohamini` on the PC or `alohamini_host` on the Raspberry Pi:

```bash
python -m pip check
alohamini --help
```

Then follow the [AlohaMini User Guide](alohamini.md) to configure serial permissions, device names, and calibration before starting the Host and teleoperation.

For daily use, activate the appropriate environment without reinstalling. If you move the source directory, rerun the corresponding `pip install ... -e` command from its new location.

See [ROS2 cameras](ros2.md) for building and launching the ROS2 camera client; the Raspberry Pi environment needs no changes.

## 7. Synchronize environments after updates

After updating the code, run in `alohamini` on the PC or `alohamini_host` on the Raspberry Pi:

```bash
alohamini env check
alohamini env sync
```

Startup commands check relevant dependencies and report version differences without installing anything. `sync` synchronizes against the current code's lockfile and supports a `--dry-run` preview; use `--role host` to select the Host environment explicitly. If the command is not installed yet, use `python env/manage.py check` or `python env/manage.py sync`.

Stop training, inference, Host, and notebook processes in the environment before synchronization. Conflicts with additional packages cause an exit before installation. Successful runs leave no record; failed or interrupted installations save diagnostics in the workspace's `logs/environment/`. Recreate the environment as described above if the Python major or minor version changes.

The ROS environment is managed by lockfiles in `ros2/locks/` and does not use `alohamini env sync`.

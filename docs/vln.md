# AlohaMini2 Pro vision-language navigation

[简体中文](zh-CN/vln.md)

## Setup

[Install the navigation dependencies and models](install.md#vision-language-navigation). On the Raspberry Pi, start the AlohaMini2 Pro hardware service with the forward and chest cameras enabled.

```bash
conda activate alohamini_host
alohamini host --robot_model alohamini2pro --cameras forward chest
```

The PC reads both cameras’ calibration files from `~/Alohamini_workspace/calibration/cameras/` by default to locate obstacles in the base frame.

| Path | Required files |
|---|---|
| `intrinsics/` | Accepted `<camera>.yaml` for each camera (640 × 480, `plumb_bob`). Optionally supply `<camera>_rectified.yaml`. The default uses the raw camera projection matrix. |
| `extrinsics/` | Accepted `<camera>.yaml` for each camera, with parent frame `base_link` and transform `T_parent_from_camera_optical.matrix` |

Navigation uses the calibrated camera height at startup and adjusts it by the subsequent lift displacement. The default collision footprint assumes folded arms.

## Run

Run these commands on the PC. Replace `PI_IP` with the IP address of the Raspberry Pi.

```bash
alohamini navigate run --host PI_IP --instruction "Stop at the doorway." --dry-run
alohamini navigate run --host PI_IP --instruction "Stop at the doorway."
alohamini navigate follow --host PI_IP --instruction "Follow the person ahead."
```

Dry-run observes and records. To drive, wait for the stationary preflight to pass and type `GO` in the same terminal. Following may switch subjects after an occlusion.

- For a separate GPU environment, pass `--services-env PATH`. To connect to running services, use `--external-services` and optionally set `--lightnav-url` and `--depth-url`.
- For color-based arrival, set `--color` to `purple`, `blue` or `green` or disable it with `--no-color-arrival`.

### Run in stages

You can run these commands from different terminals on the same Linux PC.

```bash
alohamini navigate start --host PI_IP --instruction "Stop at the doorway."
alohamini navigate preflight
alohamini navigate drive
alohamini navigate stop
```

`start` prepares the model services in the background. `preflight` performs one read-only check. `drive` checks again and waits for `GO` in its terminal. Run `drive` again after a drive ends, or use `stop` to close the session and wait for shutdown. Each preflight and drive prints its recording directory.

## Stop and replay

Press Ctrl+C to stop, or use `estop` from another terminal. Sessions are saved under `runs/navigation/` and service logs under `logs/navigation/`. Use `--output-dir` to select a new session directory.

```bash
alohamini navigate status
alohamini navigate estop
alohamini navigate replay /path/to/session --events control
```

`--events` accepts `control`, `reference`, `grid`, `shutdown` or `all`.

## ROS 2 (optional)

For ROS topics or rosbag, synchronize the PC and Pi clocks and configure SSH access to the Pi. Use the same `--ros-domain` in each terminal. Staged commands also use the `alohamini navigate ros` prefix. See [ROS installation](install.md#5-ros2-environment) for setup.

```bash
source ros2/env.bash
alohamini navigate ros run --pi-host PI_IP --instruction "Stop at the doorway." --dry-run
alohamini navigate ros status
alohamini navigate ros estop
```

To drive, omit `--dry-run` and type `GO` when prompted. Add `--chair` for the chair-detour test. The session directory contains the bag and its topic-count manifest.

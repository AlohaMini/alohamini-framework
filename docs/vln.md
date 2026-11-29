# AlohaMini2 series vision-language navigation

[简体中文](zh-CN/vln.md)

## Setup

[Install the navigation dependencies and models](install.md#vision-language-navigation). On the Raspberry Pi, start the Host with the installed model and cameras. AlohaMini2, 2 Pro and 2 EDU are supported. This example uses the Pro defaults.

```bash
conda activate alohamini_host
alohamini host --robot_model alohamini2pro --cameras forward chest
```

The PC reads the selected cameras’ calibration files from `~/Alohamini_workspace/calibration/cameras/` by default to locate obstacles in the base frame.

| Path | Required files |
|---|---|
| `intrinsics/` | Accepted `<camera>.yaml` for each camera (640 × 480, `plumb_bob`). Optionally supply `<camera>_rectified.yaml`. The default uses the raw camera projection matrix. |
| `extrinsics/` | Accepted `<camera>.yaml` for each camera, with parent frame `base_link` and transform `T_parent_from_camera_optical.matrix` |

After moving a camera, update its extrinsic transform and `mount_link`. Use `base_link` for a chassis mount or `vertical_link` for a lift mount. A lift-mounted camera uses its calibrated startup height plus the lift displacement at capture. The default footprint assumes folded arms.

By default, `forward` supplies waypoints and `forward` and `chest` supply the obstacle grid. If the Host has `forward_left` and `chest` enabled, select them on the PC:

```bash
alohamini navigate start --host PI_IP --instruction "Stop at the doorway." \
  --waypoint-camera forward_left --obstacle-cameras forward_left chest
```

The same options apply to `run`, `follow` and the ROS backend. The waypoint camera must face the direction of forward travel. When using `--config`, each explicit camera option overrides its corresponding role.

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

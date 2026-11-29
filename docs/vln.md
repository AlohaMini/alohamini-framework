# AlohaMini2 Pro vision-language navigation

[简体中文](zh-CN/vln.md)

Start a calibrated Pro Host with the `forward` and `chest` cameras at 640 × 480. The workstation uses the forward frame for LightNav waypoints and both cameras for a short-range metric obstacle grid. Wheel feedback supplies local odometry. Fold the arms to fit the configured base footprint.

Install the workstation client with `python -m pip install -e '.[navigation]'`. The GPU environment needs the same platform package, LightNav's `lightnav-serve` and the CUDA dependencies for Metric3D. Prepare these paths under `ALOHAMINI_WORKSPACE` (default `~/Alohamini_workspace`).

| Path | Contents |
|---|---|
| `pretrained/LightNav-0/` | Local LightNav model |
| `pretrained/openvo/` | OpenVO checkout with `processor/Metric3D` and `weights/Metric3D/metric_depth_vit_large_800k.pth` |
| `calibration/cameras/` | Raw and optional rectified camera intrinsics under `intrinsics/` and accepted camera-to-base transforms under `extrinsics/` |
| `runs/navigation/`, `logs/navigation/` | Session records and service logs |

Use accepted 640 × 480 `plumb_bob` intrinsics. The rectifier uses the raw CameraInfo projection matrix or an explicit `<camera>_rectified.yaml`. Supply `T_parent_from_camera_optical.matrix` in `base_link` at the reference lift height. Start with the lift held at that height.

## Native Host

Run from the GPU environment or pass its prefix with `--services-env`. Set `HOST` to the Raspberry Pi address. The Host timestamps wheel samples and camera exposures on its monotonic clock.

```bash
alohamini navigate run --host "$HOST" --instruction "Stop at the doorway." --dry-run
alohamini navigate run --host "$HOST" --instruction "Stop at the doorway."
alohamini navigate follow --host "$HOST" --instruction "Follow the person ahead."
```

Dry-run reads and records observations. For motion, wait for the stationary preflight and type `GO` in the same terminal. Use Ctrl-C or `estop` in another terminal to request a stop. The session checks the Host stop acknowledgement and measured standstill. Following uses visual instructions and can switch subjects after occlusion.

```bash
alohamini navigate status
alohamini navigate estop
alohamini navigate replay /path/to/session --events control
```

`run` recognizes a single purple, blue or green target in the instruction. Use `--color` to select one or `--no-color-arrival` to disable color-based arrival. `--external-services` connects to existing LightNav (WebSocket) and depth (HTTP) services. Override their addresses with `--lightnav-url` and `--depth-url`.

Each session saves its resolved profile, a manifest, timestamped camera JPEGs and an event stream. Replay accepts `control`, `reference`, `grid`, `shutdown` or `all`. Map and reference events identify the input image. Use `--output-dir` to select a new session directory.

## ROS 2 adapter

Source the built ROS workspace when using ROS topics, rosbag or the chair-detour acceptance procedure. Synchronize the workstation and Pi wall clocks and configure SSH access to the Pi. The adapter uses the existing Host measurement timestamps for both wheel and camera messages. Pass `--services-env` when the model services run in a separate GPU environment.

```bash
source ros2/env.bash
alohamini navigate ros run --pi-host "$HOST" --instruction "Stop at the doorway." --dry-run
alohamini navigate ros status
alohamini navigate ros estop
```

Use the same `--ros-domain` in each terminal. `ros run --chair` adds the chair-specific preflight and drive checks. The ROS recorder writes its bag and topic-count manifest in the run directory.

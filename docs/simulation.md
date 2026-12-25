# Simulation

**English** | [简体中文](zh-CN/simulation.md)

Run all commands from the repository root inside `conda activate alohamini` (except `alohamini-robotwin`, which uses `alohamini_robotwin`). See [Installation](install.md#4-simulation) for setup and [Training](training.md) for policy training parameters. All output directories and `.mp4` recording paths must be new.

## EmbodiChain

`alohamini sim` runs tabletop tasks on the fixed-base `alohamini2pro` model (300 Hz physics, 30 Hz control).

### Tasks and print kits

| Task | Description |
| --- | --- |
| `reach` | Move the right TCP 7 cm above the blue block without moving the block over 6 mm. |
| `push` | Push the blue block completely into the orange goal zone. |
| `color-sort` | Sort 1–4 printed blocks into matching baskets using one arm, both arms, or a tabletop handover. |
| `mug-tree` | Grasp the red mug on the lowered desk, raise the lift axis (`300 → 450 mm` in the scripted demo), hang its handle on a peg, and return home. |
| `tangram` | Insert the circle, pentagon, and square pieces into their matching board slots in order. |

Prepare the 3MF print kits once into `$ALOHAMINI_WORKSPACE/simulation/embodichain/printed-assets` (override with `--asset-dir`; `mug-tree` ships bundled assets and optionally accepts `--mug-tree` + `--mug`):

| Option | Model | Spec |
| --- | --- | --- |
| `--tangram` | [Montessori Shape Sorter for Baby's](https://makerworld.com/en/models/3081069-montessori-shape-sorter-for-baby-s#profileId-3470143) | 0.2 mm layer, 2 walls, 15% infill, 235 mm board |
| `--blocks` | [Early childhood educational building blocks](https://makerworld.com/en/models/1015589-early-childhood-educational-building-blocks#profileId-1011097) | 12-piece block set |
| `--basket` | [Stackable Box](https://makerworld.com/en/models/2207164-stackable-box-flat-bottom-with-cutouts-more-practi#profileId-3701453) | Large, 230 × 150 × 85 mm (80 mm incompatible) |
| `--mug-tree` + `--mug` | Bundled in package (`assets/mug_tree/`, optional override) | Tree `150 × 150 × 312 mm`, mug `122 × 82 × 95.5 mm` |

```bash
# Prepare printed 3MF assets once (required for color-sort / tangram)
alohamini sim prepare-assets --tangram Shape_shorter_Coloured.3mf \
  --blocks blocks.3mf --basket basket.3mf

# Quick start (works for reach, push, color-sort, mug-tree, and tangram)
alohamini sim demo color-sort
alohamini sim collect color-sort --episodes 7 --output ~/Alohamini_workspace/datasets/sim_color_sort
alohamini sim collect --recipe examples/simulation/color_sort.json \
  --output ~/Alohamini_workspace/datasets/sim_color_batch

# Reproduce any collected episode directly from its dataset directory or meta/simulation.json
alohamini sim demo --from-dataset ~/Alohamini_workspace/datasets/sim_color_sort --episode 3
```

Other tasks use the same `demo` / `collect` / `generate` subcommands (add `--headless` to skip the viewer). Viewer navigation: left/middle drag to orbit, right drag to pan, scroll to zoom.

**Optional `color-sort` layout flags** (apply to `demo`, `collect`, and `generate`; pass `--seed` / `--ordinal` for deterministic layouts):

| Flag | Default | Options |
| --- | --- | --- |
| `--regime` | `mix` | `mix` (cycles all 7), `same_side_pair`, `multi_round`, `single_side`, `handover_r2l`, `handover_l2r`, `single_cross`, `crossed_swap` |
| `--prefill` | `mixed` | `mixed` (2–4 samples/basket) or `single` (1 sample/basket) |
| `--basket-order` | `fixed` | `fixed` (green left, blue right), `swapped`, or `random` |
| `--handover-blocks` | `3` | `3` or `2` (bar + cross-side wedge on the same side) for `handover_r2l`/`handover_l2r` |
| `--vary-handover` | off | Shift the handover point by up to ±2 cm along each tabletop axis |

### Rendering, recording, and replay

Printed tasks render in `BlackStudioBooth`. Set `ALOHAMINI_STUDIO_RENDER_MODE`:
- `baked_fastrt` (default): FastRT + DLSS with baked GI lightmaps and live shadows.
- `pbr`: OfflineRT + OptiX with physically based materials and four softboxes.
- `baked_rt`: OfflineRT + OptiX with emissive lightmaps.

```bash
alohamini sim demo color-sort --regime handover_r2l --headless --record handover.mp4 --camera front_oblique_3p
ALOHAMINI_STUDIO_RENDER_MODE=pbr alohamini sim demo tangram --headless --record tangram.mp4
alohamini sim demo tangram --replay
```

- `--record FILE.mp4` saves 30 FPS physics demos from `--camera` (`front_oblique_3p`, `behind_3p`, `head`, `left_wrist`, `right_wrist`).
- `--replay` (or `--recording DIR`) plays a calibrated v2 recorded bundle matching the active robot model and asset revision.

### Dataset collection and batch recipes

`collect` writes only verified successful episodes to a LeRobot v3 dataset (30 Hz pre-action observations paired with interval targets; add `--max-attempts N` to retry failed attempts). Train with `--dataset.allow_unannotated=true --state=auto`.

| Task group | Default `--coordinates` | Default `--cameras` | Recorded fields |
| --- | --- | --- | --- |
| `color-sort`, `mug-tree` | `host` | `alohamini4` | 18-dim Host `action`/`observation.state` (14 normalized arm/gripper + 3 fixed base vel + lift `600 mm` fixed for `color-sort` or dynamic `300–450 mm` for `mug-tree`), 15-dim `simulation.qpos`/`simulation.target`, and four 640×480 MP4 streams (`forward`, `chest`, `wrist_left`, `wrist_right`) |
| `reach`, `push`, `tangram` | `urdf` | `workspace` | 15-dim URDF `action`/`observation.state` (rad, m) and one `workspace` RGB image stream |

- **Host coordinates (`--coordinates host`)**: quantizes commands to reference encoder ticks, interpolates linearly across the 10 physics substeps, and keeps shoulder lift / elbow flex at least 2° inside folded limits. Drive limits and interpolation settings are recorded in `meta/simulation.json`.
- **Camera calibration (`--camera-rig` for `alohamini4`)**:
  - Omitted: uses the bundled model calibration (`models/cameras/`).
  - `default`: loads `~/Alohamini_workspace/calibration/cameras/` first and falls back to `models/cameras/`.
  - Directory path: loads accepted `intrinsics/<name>.yaml` and `extrinsics/<name>.yaml` pairs for all four cameras.
  - Scene JSON path: loads calibrated camera definitions bound to `front_camera`, `chest_camera`, `left_camera`, and `right_camera`.
- **Batch recipes (`--recipe`)**: see [examples/simulation/color_sort.json](../examples/simulation/color_sort.json). Each job writes its own dataset directory, and `manifest.json` records `split`, `weight`, and optional `real_sources` (`name`, `path`, half-open `episode_range`).

### Generated visual props and trace comparison

```bash
alohamini sim gensim services validate
alohamini sim gensim scene generate --image table.png --output generated
alohamini sim scene generated/scene_package.zip --translate 0 0 0 --yaw-deg 0
alohamini sim demo push --visual-usd generated/scene_usd/scene.usda --visual-prim /World/cup
alohamini sim compare-trace samples.csv --phase pulse_12 --output comparison.json
```

- `--visual-usd` + `--visual-prim` adds an aligned USD visual prop to physics demos or collection; task contacts remain on the built-in scene.
- `compare-trace` replays one contiguous valid phase (`phase`, `elapsed_s`, `frame_fault`, `<joint>.target_rad`, `<joint>.actual_rad`) and reports simulated-vs-real joint errors in degrees.

## MuJoCo

### Viewer and controls

```bash
alohamini-mujoco view --window-egl-device 0 --appearance studio \
  --initial-positions '{"vertical_move":0.5}' --paused
alohamini-mujoco view --window-egl-device 0 --scene-config examples/simulation/research.json --paused
```

- Omit `--window-egl-device 0` to use the desktop default OpenGL device. `--initial-positions` accepts URDF joint names (rad; `vertical_move` in `0–0.6` m).
- `--appearance studio` enables per-part materials and dual lighting on `alohamini2pro`.
- Window exports (`Print data`, models, screenshots) save to `$ALOHAMINI_WORKSPACE/simulation/viewer/`.

| Input | Action |
| --- | --- |
| Space / Right arrow / F9 | Play-pause / single physics step / reset |
| F8 / T / F6 / Tab / Shift+Tab | Collisions / transparency / frames / toggle left/right panels |
| Left drag / Right drag / Shift+Right drag / Wheel | Orbit / pan vertical / pan horizontal / zoom |
| Right double-click / Left double-click | Re-center camera / select link |
| Ctrl+Right / Ctrl+Shift+Right / Ctrl+Left drag | Apply 3D force / horizontal force / torque |

### Servo models and feedforward

```bash
alohamini-mujoco view --paused --actuator-profile models/alohamini2pro/config/actuators/arm_stock.json
```

`alohamini-actuators-v1` profiles key per-joint servo parameters by URDF joint name (`kp_Nm_per_rad`, `kd_Nm_s_per_rad`, `friction_Nm`, `peak_effort_Nm`, `velocity_rad_s`, `acceleration_rad_s2`, optional `delay_s`, `reference_velocity_gain_Nm_s_per_rad`, `gravity_position_gain_rad_per_Nm`, `ki_Nm_per_rad_s`, `integral_effort_limit_Nm`, `integral_deadband_rad`, `integral_period_s`).

- `--feedforward`: `auto` (default: profile servos on measured joints, simulated PD + gravity/Coriolis on others), `gravity`, `bias`, or `none` (also accepted in action JSON `controller.feedforward`).
- `peak_effort_Nm` caps instantaneous torque; URDF `effort` bounds continuous load. Integral torque limits must be positive and `<= peak_effort_Nm`.

### Custom tabletop scenes

```bash
SCENE=examples/simulation/pick_place
EPISODE="$HOME/Alohamini_workspace/simulation/collections/tabletop_01"
alohamini-mujoco view --scene-config "$SCENE/tabletop.json" \
  --task-config "$SCENE/task.json" --trajectory "$SCENE/motion.json" --paused
MUJOCO_GL=egl alohamini-mujoco collect "$SCENE/motion.json" \
  --scene-config "$SCENE/tabletop.json" --task-config "$SCENE/task.json" --output "$EPISODE"
alohamini-mujoco replay "$EPISODE" --view --paused
```

- Scene JSON defines poses (`T_world_object`, `T_world_base`, metres/kg), fixed-base 20 Hz control, optional custom cameras, and `mujoco_contact_time_constant_s`. Alternate layouts require matching trajectories (e.g., `tabletop_raised.json` + `motion_raised.json`).
- **Interactive editor**: `alohamini-mujoco edit --scene-config ... --task-config ... --output custom.json` — double-click an object (`Ctrl+right` / `Shift` move, `Ctrl+left` rotate, `F12` axis lock), press `F11` in `Free` camera to save `--camera-name` (default `workspace`), and `F10` to validate and save.
- **Asset catalog & headless check**: objects can reference [catalog.json](../examples/simulation/pick_place/assets/catalog.json) via `"asset": {"id": "blue_cube", "version": 1}` (optional `sha256` pin, triangulated OBJ + textures + primitive/convex colliders, mass/inertia in SI). Validate and preview headlessly:

```bash
MUJOCO_GL=egl alohamini-mujoco inspect-scene \
  --scene-config examples/simulation/pick_place/tabletop_asset.json \
  --asset-catalog examples/simulation/pick_place/assets/catalog.json \
  --task-config examples/simulation/pick_place/task.json \
  --camera workspace --preview "$HOME/Alohamini_workspace/simulation/workspace.png"
```

Add `--collisions` to render collision geometry, or omit `--preview` to validate only.

### LIBERO scenes, replay, and collection

Set the extracted LIBERO asset paths from [Installation](install.md#libero-scenes-and-reference-data):

```bash
export SIM_ASSETS="$HOME/Alohamini_workspace/simulation/alohamini-mujoco-assets-v1"
export LIBERO_BUNDLE="$SIM_ASSETS/libero_spatial"
export REFERENCE_DATASET="$SIM_ASSETS/reference/task8"
export COLLISION_BUNDLE="$SIM_ASSETS/robot/collision"
export INERTIAL_BUNDLE="$SIM_ASSETS/robot/inertia.json"

# View (`--task-index` 0–9, `--reset-index` 0–49) and replay (omit `--view` to validate only)
alohamini-mujoco view --window-egl-device 0 --libero-bundle "$LIBERO_BUNDLE" \
  --scene-config examples/simulation/libero_spatial_near.json --task-index 8 --reset-index 0 --paused
alohamini-mujoco replay "$REFERENCE_DATASET" --view --window-egl-device 0 --paused

# Collect one episode (default: three 128×128 cameras, 20 Hz; override with --cameras / --image-size H W)
MUJOCO_GL=egl alohamini-mujoco collect "$REFERENCE_DATASET/trajectory.json" \
  --libero-bundle "$LIBERO_BUNDLE" --scene-config examples/simulation/libero_spatial_near.json \
  --collision-bundle "$COLLISION_BUNDLE" --inertial-bundle "$INERTIAL_BUNDLE" \
  --task-index 8 --reset-index 0 --output "$HOME/Alohamini_workspace/simulation/collections/task8_demo_01"

# Collect a resumable batch (0–39 train, 40–49 eval; rerun with --resume if interrupted)
MUJOCO_GL=egl alohamini-mujoco collect --reference "$REFERENCE_DATASET" \
  --recipe examples/simulation/libero_motion_forward.json --reset-indices {0..39} --task-index 8 \
  --libero-bundle "$LIBERO_BUNDLE" --scene-config examples/simulation/libero_spatial_near.json \
  --collision-bundle "$COLLISION_BUNDLE" --inertial-bundle "$INERTIAL_BUNDLE" \
  --output "$HOME/Alohamini_workspace/simulation/collections/task8_batch_01"
```

## ManiSkill and RoboTwin

Both backends run a single CPU physics environment on the shared scene JSON format:

```bash
alohamini-maniskill view --scene-config examples/simulation/research.json --render-fps 30

conda activate alohamini_robotwin
alohamini-robotwin view --source /path/to/RoboTwin --scene-config examples/simulation/research.json
```

- ManiSkill defaults to 60 FPS and isolated window mode on Linux X11 hybrid GPUs (`--window-mode native|isolated`).
- Both support `--headless --steps 1000` (default physics step: 1 ms).

## Video-to-Sim

`alohamini-video2sim` reconstructs static scenes from video using LingBot-Map 2.0. See [simulation/video2sim/README.md](../simulation/video2sim/README.md) for installation, collision meshes, and Isaac Sim NuRec preview.

# Simulation

**English** | [简体中文](zh-CN/simulation.md)

Run these commands from the repository root. Follow the [simulation installation guide](install.md#4-simulation) to set up the default EmbodiChain backend or another simulator.

## EmbodiChain tabletop tasks

`alohamini sim` uses EmbodiChain and the platform's AlohaMini2Pro model. From the `alohamini` environment, run a task in the viewer or collect successful demonstrations headlessly.

```bash
conda activate alohamini
alohamini sim demo reach
alohamini sim demo push
alohamini sim collect push --seed 42 --episodes 2 --output ~/Alohamini_workspace/datasets/sim_push
```

In `reach` the right gripper holds its starting opening and moves its tool center to a target 7 cm above the blue block. The episode fails if the block moves over 6 mm from its start. In `push` the whole block must finish inside the orange square. Use `--headless` to run a demo without a window.

**Printed tasks.** Prepare the print kit from the original 3MF files. The default directory is `$ALOHAMINI_WORKSPACE/simulation/embodichain/printed-assets`. Use `--asset-dir` for another directory.

| Task | Goal |
| --- | --- |
| `color-sort` | Pick up both blocks simultaneously and match them to the samples in the baskets. |
| `color-sort-handover` | Sort two bars simultaneously. Set the green wedge down at the centre of the table with the right arm, then pick it up with the left arm and place it in the green basket. |
| `tangram` | Use the left arm to insert the circle, pentagon and square in order, rotating as needed. |

Download the 3MF files from the MakerWorld links below. Use the three-slot board for `tangram` and the blocks and 85 mm basket for both sorting tasks. If the kit lacks `wedge.obj`, rerun `prepare-assets` with the same `--blocks` and `--basket` files. Replace the example filenames with your download paths.

| Option | Model and designer | Print profile |
| --- | --- | --- |
| `--tangram` | [Montessori Shape Sorter for Baby's](https://makerworld.com/en/models/3081069-montessori-shape-sorter-for-baby-s#profileId-3470143), Invent Daily | 0.2 mm layers, 2 walls, 15% infill, 235 mm board |
| `--blocks` | [Early childhood educational building blocks](https://makerworld.com/en/models/1015589-early-childhood-educational-building-blocks#profileId-1011097), Miao Jiabo | 12 brick sets |
| `--basket` | [Stackable Box](https://makerworld.com/en/models/2207164-stackable-box-flat-bottom-with-cutouts-more-practi#profileId-3701453), bigezan | Large, 230 × 150 × 85 mm. The 80 mm version is incompatible. |

```bash
alohamini sim prepare-assets --tangram Shape_shorter_Coloured.3mf \
  --blocks blocks.3mf --basket basket.3mf
alohamini sim demo color-sort
alohamini sim demo color-sort-handover
alohamini sim demo tangram
alohamini sim collect tangram --seed 42 --episodes 2 --output ~/Alohamini_workspace/datasets/sim_tangram
alohamini sim collect color-sort --seed 42 --episodes 2 --output ~/Alohamini_workspace/datasets/sim_color_sort
```

`alohamini sim generate tangram --seed 42 --episodes 2` prints the starting layouts for two physics episodes. Use the same `--seed` and `--ordinal` to reproduce a layout in a demo or collection. The demonstration controller reads simulated object poses to guide grasping and placement. Printed tasks finish when the pieces have settled and the arms and grippers have returned to the model's folded calibration posture.

In the demo window, drag with the left or middle mouse button to orbit, drag with the right button to pan, and scroll to zoom. The final scene stays open until you close the window. The dataset camera stays fixed.

**Rendering and video.** Printed tasks default to `baked_fastrt` (FastRT + DLSS). Set `ALOHAMINI_STUDIO_RENDER_MODE` to `pbr` or `baked_rt` for OfflineRT + OptiX. The latter uses baked lighting.

```bash
alohamini sim demo color-sort-handover --headless --record handover.mp4 --camera front_oblique_3p
ALOHAMINI_STUDIO_RENDER_MODE=pbr alohamini sim demo tangram --headless --record tangram.mp4
```

`--record` saves a physics demo to a new MP4 file at 30 FPS. Choose `front_oblique_3p` (default), `behind_3p`, `head`, `left_wrist` or `right_wrist` with `--camera`.

**Recorded replay.** `alohamini sim demo color-sort --replay` plays the joint and object tracks from the bundle in `$ALOHAMINI_WORKSPACE/simulation/embodichain/printed-assets/color-sort/recording/`. Use `--recording DIR` for another bundle of the same task. Replay follows recorded poses and does not evaluate grasp success. Use a v2 bundle matching the robot model and asset revision. Re-export older bundles using the original lift reference.

Collection writes a new LeRobot v3 directory. Physics runs at 300 Hz. Each 30 Hz control frame contains the workspace RGB image, the 15 measured joint positions before the action, and the target for the next interval. Images are 640×480 for the printed tasks and 320×240 for `reach` and `push`. Arm and gripper positions use radians and the lift uses metres. In platform training select `--dataset.allow_unannotated=true --state=auto`. The episode seeds, coordinate definitions and outcomes are in `meta/simulation.json`.

**Generated scenes.** With the upstream GenSim model services and Blender worker configured, generate a scene from a tabletop photo and inspect it beside AlohaMini. The scene viewer accepts USD, USDZ and GenSim scene packages. Use `--translate X Y Z` (metres) and `--yaw-deg` for alignment.

```bash
alohamini sim gensim services validate
alohamini sim gensim scene generate --image table.png --output generated
alohamini sim scene generated/scene_package.zip
```

To include an object from an aligned scene in physics demonstrations or collection, add `--visual-usd generated/scene_usd/scene.usda --visual-prim /World/cup` to the physics demo or collection command. Replace the prim with the actual object path. The prop uses its authored pose and appearance. The built-in table and block supply task contacts.

**Sim-to-real comparison.** Replay a measured joint-command trace offline and report simulation versus real feedback error in degrees.

```bash
alohamini sim compare-trace samples.csv --phase pulse_12 --output comparison.json
```

Select one contiguous phase with valid feedback. The CSV needs `phase`, `elapsed_s`, `frame_fault` and a `<URDF joint>.target_rad` / `<URDF joint>.actual_rad` pair per recorded joint. Replay starts at the measured pose and holds each target until the next sample. The fixed base and default simulated drives limit the comparison to the recorded joint motion.

## Video reconstruction

Use `alohamini-video2sim` to reconstruct a static scene from video with LingBot-Map 2.0. The [video reconstruction guide](../simulation/video2sim/README.md) covers installation, collision mesh generation and optional NuRec visualization in Isaac Sim.

## MuJoCo

Open the full robot with EGL device 0 for rendering:

```bash
conda activate alohamini
alohamini-mujoco view --window-egl-device 0
```

Omit `--window-egl-device 0` to use the desktop's default OpenGL device. Robot assets are installed with the platform; the base is fixed by default.

The default appearance uses URDF colors. On AlohaMini2 Pro, add `--appearance studio` for per-part materials and two directional lights. Match the source data's appearance when collecting from a reference episode or evaluating a policy.

Set the initial lift position and start paused:

```bash
alohamini-mujoco view --window-egl-device 0 \
  --initial-positions '{"vertical_move":0.5}' --paused
```

`--initial-positions` takes URDF joint names. Use radians for revolute joints and 0–0.6 m for the lift.

Open the black-table-and-cube scene; edit the JSON to adjust object and robot initial states:

```bash
alohamini-mujoco view --window-egl-device 0 \
  --scene-config examples/simulation/research.json --paused
```

## Window controls

Expand `Control` on the right and drag sliders to set joint targets. Targets are stored while paused; press Space to play and let the model follow. `Joint` shows current joint positions; dragging it also sets the corresponding target. Motion respects joint, velocity, and motor-force limits.

| Input | Effect |
| --- | --- |
| Space | Start or pause simulation |
| Right arrow | Advance one physics step while paused |
| F9 | Reset and pause |
| F8 | Toggle visual models and collision geometry |
| T | Toggle transparency |
| F6 | Toggle frame display |
| Tab / Shift + Tab | Show or hide the left/right panel |
| Left drag | Rotate the view |
| Right drag / Shift + right drag | Pan in the vertical/horizontal plane |
| Scroll wheel | Zoom |
| Right double-click | Move the view center to the clicked point |

In standard `view`, left double-click selects a link; Ctrl + right drag applies translational force, Ctrl + left drag applies torque, and Ctrl + Shift + right drag applies force in the horizontal plane.

The `alohamini-mujoco` window saves `Print data`, model exports, and screenshots under `~/Alohamini_workspace/simulation/viewer/` by default, respecting `ALOHAMINI_WORKSPACE`. Relative command paths resolve from the launch directory.

## Servo models and compensation

Load the bundled AlohaMini2Pro dual-arm profile:

```bash
alohamini-mujoco view --paused \
  --actuator-profile models/alohamini2pro/config/actuators/arm_stock.json
```

Both arms share the right arm's response fitted from low-speed, small-angle tests with an empty gripper. Reference motion uses the default Host speed and acceleration settings, `2400` and `120` for arm joints and `2000` and `100` for grippers. Joint travel follows the URDF. For other setups, `--actuator-profile` accepts a custom JSON file.

The `alohamini-actuators-v1` format includes `robot_model`, `joints` keyed by URDF joint name, and `provenance` documenting measurement conditions and applicability. Revolute-joint parameters are listed below.

| Field | Unit |
| --- | --- |
| `kp_Nm_per_rad`, `kd_Nm_s_per_rad` | N·m/rad, N·m·s/rad |
| `friction_Nm`, `peak_effort_Nm` | N·m |
| `velocity_rad_s`, `acceleration_rad_s2` | rad/s, rad/s² |
| `delay_s` (default 0) | s |
| `reference_velocity_gain_Nm_s_per_rad` (default 0) | N·m·s/rad |
| `gravity_position_gain_rad_per_Nm` (optional) | rad/(N·m) |
| `ki_Nm_per_rad_s` (default 0) | N·m/(rad·s) |
| `integral_effort_limit_Nm`, `integral_deadband_rad` | N·m, rad |
| `integral_period_s` (default: update every physics step) | s |

With I enabled, integral torque limits must be positive and no greater than peak torque.

`--feedforward auto` is the default: measured joints use the file's servo response, while others use simulated PD with gravity/Coriolis feedforward. `--feedforward gravity` compensates gravity only; measured joints use calibrated position-feedforward gain, falling back to `1/kp_Nm_per_rad` when omitted. Position feedforward respects joint travel, velocity, acceleration, and peak-torque limits. `none` disables all external feedforward; `bias` compensates the full dynamics bias. Action JSON `controller.feedforward` accepts the same values.

`peak_effort_Nm` limits instantaneous torque; URDF `effort` is used for continuous-load checks. Parameters must match actual servos, PID, power supply, and installation conditions. Validate compensation with hardware measurements before deployment.

## ManiSkill and RoboTwin

View the same scene in the ManiSkill environment:

```bash
conda activate alohamini
alohamini-maniskill view --scene-config examples/simulation/research.json
```

The window targets 60 FPS; adjust with `--render-fps 30`. Scene `control_frequency_hz` sets control frequency, and `timestep_s` sets the physics step.

Linux X11 systems with hybrid graphics default to an isolated window, preserving the native viewer. Use `--window-mode native` for a direct window or `--window-mode isolated` to force isolation.

View in the RoboTwin environment, with `--source` pointing to its source directory:

```bash
conda activate alohamini_robotwin
alohamini-robotwin view --source /path/to/RoboTwin \
  --scene-config examples/simulation/research.json
```

Add `--headless --steps 1000` to disable rendering and advance 1000 physics steps; the default step is 1 ms. Both currently support one CPU physics environment.

## Custom tabletop scene

The example defines a scene, a task, and a matching joint trajectory in separate JSON files.

```bash
SCENE=examples/simulation/pick_place
EPISODE="$HOME/Alohamini_workspace/simulation/collections/tabletop_01"
alohamini-mujoco view --scene-config "$SCENE/tabletop.json" \
  --task-config "$SCENE/task.json" --trajectory "$SCENE/motion.json" --paused
MUJOCO_GL=egl alohamini-mujoco collect "$SCENE/motion.json" \
  --scene-config "$SCENE/tabletop.json" --task-config "$SCENE/task.json" --output "$EPISODE"
alohamini-mujoco replay "$EPISODE" --view --paused
```

Use a new episode directory. The collector saves RGB frames, joint states and commands, and the model for replay. To try the raised table and alternate object positions, use `tabletop_raised.json` with `motion_raised.json` and a new output directory.

Set object poses with `T_world_object` and the chassis pose with `T_world_base`. Use metres for positions and object dimensions, and kilograms for mass. The `pick_place` task uses a movable `source` and an upright fixed box `target`, with a fixed robot base and 20 Hz control. Update the matching trajectory when moving the objects or the robot. The supplied workspace and wrist cameras are virtual views. Custom scene cameras and `mujoco_contact_time_constant_s` use the MuJoCo backend.

### Place objects and capture a camera

```bash
alohamini-mujoco edit --scene-config examples/simulation/pick_place/tabletop.json \
  --task-config examples/simulation/pick_place/task.json \
  --output "$HOME/Alohamini_workspace/simulation/tabletop_custom.json"
```

- Double-click a scene object. Ctrl + right-drag moves it, with Shift for the horizontal plane. Ctrl + left-drag rotates it. F12 cycles between free movement and the world X, Y, and Z axes.
- Frame the scene in `Rendering → Camera → Free` and press F11 to capture `workspace`. Use `--camera-name` for a different name.
- Press F10 to validate and save to a new JSON file. With `--task-config`, validation includes the task reset. Pass the new JSON to `view` or `collect`. Use a trajectory that matches the layout when collecting.

### Asset references and headless preview

Scene objects can reference an [asset catalog](../examples/simulation/pick_place/assets/catalog.json) entry with `"asset": {"id": "blue_cube", "version": 1}`. Set the instance pose with `T_world_object`. The catalog declares triangulated OBJ visuals, optional UV-mapped PNG textures, explicit colliders, and file SHA-256 hashes. Colliders can be boxes, spheres, cylinders, or convex OBJ meshes. For dynamic assets, supply mass, centre of mass, and central inertia in kg, m, and kg·m². Omitting mass properties defines a fixed asset.

Resource paths are relative to the catalog JSON. OBJ coordinates default to metres; use `"scale": 0.001` for millimetres. To pin the asset definition, set the optional instance field `asset.sha256` to the corresponding `object_assets` entry's `sha256` from inspection.

```bash
SCENE=examples/simulation/pick_place
MUJOCO_GL=egl alohamini-mujoco inspect-scene \
  --scene-config "$SCENE/tabletop_asset.json" --asset-catalog "$SCENE/assets/catalog.json" \
  --task-config "$SCENE/task.json" --camera workspace \
  --preview "$HOME/Alohamini_workspace/simulation/workspace.png"
```

The command prints JSON and returns exit status 1 on validation failure. Omit `--preview` to validate alone or add `--collisions` to render collision geometry. Use the same `--scene-config` and `--asset-catalog` with `view`, `edit`, or `collect`. Replay reads the model and resources from the episode directory. Catalog object instances use the MuJoCo backend.

## LIBERO scenes and replay

After extracting the asset archive according to [Installation](install.md#libero-scenes-and-reference-data), set its path in the current terminal:

```bash
export SIM_ASSETS="$HOME/Alohamini_workspace/simulation/alohamini-mujoco-assets-v1"
export LIBERO_BUNDLE="$SIM_ASSETS/libero_spatial"
export REFERENCE_DATASET="$SIM_ASSETS/reference/task8"
export COLLISION_BUNDLE="$SIM_ASSETS/robot/collision"
export INERTIAL_BUNDLE="$SIM_ASSETS/robot/inertia.json"
```

Open a LIBERO Spatial task with `--task-index` 0–9 and `--reset-index` 0–49:

```bash
alohamini-mujoco view --window-egl-device 0 \
  --libero-bundle "$LIBERO_BUNDLE" \
  --scene-config examples/simulation/libero_spatial_near.json \
  --task-index 8 --reset-index 0 --paused
```

Replay a reference episode, or replace the path with your own episode directory:

```bash
alohamini-mujoco replay "$REFERENCE_DATASET" \
  --view --window-egl-device 0 --paused
```

Replay uses the episode's saved model and initial state and pauses automatically when actions end. Omit `--view` to validate replay only.

## Collect data

Collect one episode using a reference trajectory and matching robot assets:

```bash
DATASET="$HOME/Alohamini_workspace/simulation/collections/task8_demo_01"
MUJOCO_GL=egl alohamini-mujoco collect "$REFERENCE_DATASET/trajectory.json" \
  --libero-bundle "$LIBERO_BUNDLE" \
  --scene-config examples/simulation/libero_spatial_near.json \
  --collision-bundle "$COLLISION_BUNDLE" --inertial-bundle "$INERTIAL_BUNDLE" \
  --task-index 8 --reset-index 0 --output "$DATASET"
```

The output directory must be new. `--cameras` selects cameras; `--image-size 480 640` specifies image height and width. Defaults are three 128×128 streams and 20 Hz control. Changed layouts or initial states require matching trajectories.

Collect a batch from reference episodes:

```bash
DATASET="$HOME/Alohamini_workspace/simulation/collections/task8_batch_01"
MUJOCO_GL=egl alohamini-mujoco collect \
  --reference "$REFERENCE_DATASET" \
  --recipe examples/simulation/libero_motion_forward.json \
  --reset-indices {0..39} --task-index 8 \
  --libero-bundle "$LIBERO_BUNDLE" \
  --scene-config examples/simulation/libero_spatial_near.json \
  --collision-bundle "$COLLISION_BUNDLE" --inertial-bundle "$INERTIAL_BUNDLE" \
  --output "$DATASET"
```

After interruption, rerun the same command with `--resume`. Initial states 0–39 are for training and 40–49 for evaluation; changing reference episodes requires a matching recipe. Batch results go to `index.json`; training reads only indexed training-group episodes. See the [training guide](training.md) for parameters.

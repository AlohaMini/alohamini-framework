# 5. Moving and handling objects

The task card gives the control mode. In read-only mode use observations only. A preview
with `dry_run=True` is available with calibrated arms. The base and lift stay fixed in
the official Fast-RUA dual-arm API.

When arm motion is enabled
- Command one arm at a time. Use `robot.goto(arm, xyz, pitch=, yaw=, roll=)` for absolute
  TCP moves or `robot.goto(arm, by=(dx, dy, dz))` for small relative adjustments. Use the
  default path. Separate gripper commands from arm motions. Simulator-only path and contact
  options are unavailable.
- Without calibrated 3-D depth or a known table height, rely on `robot.look()` and small
  checked relative steps (`by=(dx, dy, dz)`) to align visually before grasping or placing.
- The TCP is the robot's calibrated tool frame. Account for the fingers and any held object
  around it, and keep trajectories clear of obstacles and the other arm.
- If a pose is rejected as unreachable or stops short, read the error and current pictures,
  adjust the position, tilt or intermediate waypoint (preview with `dry_run=True` if
  helpful), and retry rather than repeating identical numbers.
- `robot.gripper(arm, 'open')` opens fully and `'close'` closes. Opening is normalized
  between the configured joint endpoints. Confirm a grasp visually before carrying.
- `robot.home()` returns the selected arm joints to the starting pose while preserving
  gripper targets.

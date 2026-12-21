# 5. Moving and handling objects

The task card gives the control mode. In read-only mode use observations only. A preview
with `dry_run=True` is available only with calibrated arms. The base and lift stay fixed.

When arm motion is enabled
- Command one arm at a time. Use `robot.goto(arm, xyz, pitch=, yaw=, roll=)` for a joint
  move to a TCP pose within the calibrated workspace. Use the default path. Separate
  gripper commands from arm motions. The simulator's path and contact options are unavailable.
- The TCP is the robot's calibrated tool frame. Allow for the fingers and any held object
  around it. Keep the whole arm clear of the table, obstacles and the other arm.
- Check the current state and the path before motion. A reachable pose is no guarantee of
  a clear path. A joint move can sweep a curve between its endpoints. The controller
  provides no collision planning.
- Check each motion before the next one. If blocked, a pose is rejected, or the hand
  stops short, stop and report what happened. Never repeat a failed motion unchanged.
- `robot.gripper(arm, 'open')` opens fully and `'close'` closes. Opening is normalized
  between the configured joint endpoints. Confirm a grasp visually before carrying.
- `robot.home()` is a physical motion to the starting joints. It preserves the gripper
  targets. Only use it when requested and the whole path is clear.

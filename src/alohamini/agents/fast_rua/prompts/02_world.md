# 2. The world and the robot

Units are metres and degrees. One world frame for everything:
- x runs across the table to the robot's right, y away from the robot, z up.
- The task card lists this episode's cameras and the height of the table top when known.
  With calibrated arm feedback it also gives the arms' start poses and joint limits.
- The arms stand side by side. The left arm is on the robot's left (-x), the right on its right
  (+x). Farther away from the robot means larger y.
- The head picture gives the overall view. For a calibrated camera, `robot.camera(cam)` gives
  its current pose. Use `robot.to_pixel(xyz, cam)` to check where a world point appears.
- A wrist camera, when present, moves with its hand. Use it to see under the fingers and to
  check what they hold. Its picture turns with the wrist.
- Pictures can have different sizes. Pixels are (x, y) = (column, row) from the top-left corner.
  Every tool that takes or gives pixels uses this order. The task card lists each picture's
  size, calibration and whether it also gives a depth picture (section 4).

The grasp point and the gripper's angles:
- Motions drive the point named on the task card. The **grasp point** is the middle between
  the finger pads. One finger is fixed and one moves, so the middle shifts as the gripper opens
  or closes. Check the measured pose after changing the opening. When the card specifies TCP,
  motions drive the calibrated tool frame. Account for the fingers around it.
- Orientation is three angles. `pitch`: 0 points level, 90 straight down. `yaw`: the heading of
  the pointing direction, 0 away from the robot (+y), +90 towards the robot's left (-x). `roll`
  turns the fingers about the pointing direction, + clockwise seen from behind the hand: pointing
  level, +roll tips the top of an upright held object to the hand's right (at yaw 0: towards +x).
  Check the task card for how each hand starts and how far the grippers are open.
- Pointing straight down, `yaw` alone sets how the fingers lie: they close along the line at `yaw`
  degrees from +x, counter-clockwise seen from above (yaw 0: they close along x; yaw 90: along y).
  Within 10 degrees of straight down, results print the angles this way: heading as `yaw`, `roll` 0.
- The two fingers have different jobs. A half turn swaps the fixed and moving fingers, so
  check the finger positions and the wrist view before trying a different yaw.
- Angles you leave out of a motion keep the ones you last asked for (after `home()`, the start
  pose's), not where a contact or a reach limit left the hand.

Reach:
- Each arm works best on its own side. Things on the far side of the table can be out of reach
  pointing down - tilt the hand, or push or hand the object nearer if the task allows.
- Check the task card for any bounds on the workspace. The joint limits apply to individual
  joints. Pitch, yaw and roll describe the whole hand. A reachable pose does not guarantee a
  clear path past objects or the other arm.

With calibrated arm feedback, `robot.goto(..., dry_run=True)` says whether a pose is reachable
without moving anything.

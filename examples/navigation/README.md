# LightNav single-camera preview

For the dual-camera operator CLI, see [vision-language navigation](../../docs/vln.md).

Use a [LightNav-0 navigation server](https://github.com/lightorigins/LightNav-0/blob/main/docs/DEPLOYMENT.md)
started with `--task vln` in its own GPU environment. The adapter runs with the
[AlohaMini ROS 2 bridge](../../docs/ros2.md). From the checkout root, load the
repository's ROS Conda environment and install the WebSocket client in that
environment:

```bash
source ros2/env.bash
python -m pip install websocket-client
```

For a ROS environment installed in a custom prefix, export
`ALOHAMINI_ROS_ENV=/absolute/path/to/environment` before sourcing the script.
The selected compressed image topic must be publishing, with image timestamps
in the ROS clock domain.

Preview one instruction with the command bridge disabled:

```bash
python3 examples/navigation/lightnav_vln.py --server ws://127.0.0.1:8051 \
  --instruction "Go down the corridor and stop at the door on the left."
```

Select one source per run using `--camera forward` (default) or `--camera chest`.
The Host must provide the selected camera. Each session feeds only that topic to
LightNav and sends its predicted first waypoint through the usual speed limits.
The earlier experimental RGB clearance filter is outside this command path.

In a second terminal with the same ROS environment loaded, run
`ros2 topic echo /alohamini/lightnav/preview_cmd_vel` to observe the output.

The client opens one session per instruction, sends at most four images per
second, and uses the first robot-local waypoint. Forward and left map to
`Twist.linear.x/y` in m/s; counterclockwise yaw maps to `angular.z` in rad/s.
LightNav's reference normalization is scaled to 0.15 m/s per translation axis
and 0.5 rad/s in yaw. A stale frame yields zero velocity. Goal arrival ends the
episode. Socket and protocol failures terminate it; the bridge also enforces
its independent velocity watchdog.

For supervised hardware testing after preview, enable the bridge's velocity
command channel as described in the ROS guide and add `--drive` to the
client invocation. Only the base velocity topic is published. This example
does not provide odometry-based MPC or an obstacle detector.

Run the wire protocol and conversion tests without ROS or a model:

```bash
python3 -m unittest discover -s tests/navigation -p 'test_lightnav_*.py'
```

## Offline checks

Replay an archived trial from the checkout with `python -m examples.navigation.replay_trial --help`.

For a `forward` and `chest` ground-plane calibration archive, copy the
[review template](reviews/ground-plane.example.json) to `review.json`.
Fill in `archive_sha256` and `deployment_scope`. Set `status` to
`accepted_ground_plane` only after approval.

```bash
python examples/navigation/import_reviewed_calibration.py calibration.zip --review review.json
```

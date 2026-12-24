# Client API Reference

**English** | [简体中文](zh-CN/host-protocol.md)

`alohamini.client.HostClient` reads state and images and sends named motion targets. Use `alohamini inspect` for read-only CLI queries.

This reference is the single source of truth for the Host wire protocol, coordinate frame, shared runtime motion limits/tolerances, and error semantics across custom Python clients, ROS 2, policy evaluation, and [Robot agents](agents.md). For daily teleoperation, collection, and evaluation, see the [user guide](alohamini.md) and [training and deployment](training.md).

## Coordinate frame, runtime primitives, and default limits

All native platform interfaces (`HostClient`, `alohamini.runtime`, ROS 2, and native agent backends) use the REP-103 **`base_link`** frame: **+X forward, +Y left, +Z up**, in metres and degrees (Fast-RUA translates internally to its pretrained frame).

Physical AlohaMini hardware is a lightweight, low-power tabletop/mobile platform operated under on-site supervision. Read-only inspection is the default; enabling motion grants one-time session authorization while the Raspberry Pi Host continuously enforces joint soft limits, current/torque protection, and a 2 s communication watchdog. Between commands or at the end of a motion segment, `HostControlSession` hands control back to supervised idle via `IDLE_LEASE` (`{"control.idle": 1}`) or stops owned motion on failure.

Higher-level Python controllers share one motion implementation in `alohamini.runtime.host_motion` (`HostControlSession`, `execute_joint_trajectory`, `execute_lift_move`, `execute_base_motion`) and one set of numeric defaults in `alohamini.runtime.control_defaults` (also imported by `RobotCommands` and `TCPTrackingConfig`):

| Parameter | Default | Scope / Notes |
| --- | --- | --- |
| Control rate (`CONTROL_FPS`) | `30 Hz` (`1/30 s`) | Ramp streaming cadence and wait ticks |
| Arm joint / TCP linear speed | `1.5 rad/s` / `0.2 m/s` | `MAX_JOINT_VELOCITY_RAD_S`, `MAX_TCP_LINEAR_VELOCITY_M_S` |
| Per-command joint / TCP step clamp | `0.20 rad` / `0.05 m` | `MAX_JOINT_STEP_RAD`, `MAX_TCP_STEP_M` in `HostControlSession` |
| Arm tracking error / goal tolerance | `0.35 rad` / `0.03 rad` | `ARM_TRACKING_ERROR_RAD`, `ARM_GOAL_TOLERANCE_RAD` |
| Arm / gripper boundary margins | `2.0°` arm inset (`0°` gripper) / `±2.0°` feedback tolerance | `command_inset_deg` (arms only) and `feedback_tolerance_deg` (arms and grippers) in `joint_spec.json`; outward boundary noise is projected without modifying raw readings |
| Lift ramp speed / goal tolerance | `0.04 m/s` / `0.003 m` (`3 mm`) | `LIFT_SPEED_M_S`, `LIFT_GOAL_TOLERANCE_M`; homed boundary jitter within `±1 mm` is projected via `project_lift_feedback` |
| Interactive base velocity limit | `±0.25 m/s` (x/y), `±75 deg/s` (theta) | `MAX_BASE_XY_M_S`, `MAX_BASE_THETA_DEG_S` (`BASE_SPEED_LEVELS[-1]`); `execute_base_motion` always confirms a zero-velocity stop frame before `IDLE_LEASE` |
| Policy base velocity ceiling | `±0.5 m/s` (x/y), `±120 deg/s` (theta) | `POLICY_MAX_BASE_XY_M_S`, `POLICY_MAX_BASE_THETA_DEG_S` in `HostControlSession` |
| Confirm / idle ACK / goal grace timeout | `0.5 s` / `1.0 s` / `1.0 s` | `COMMAND_CONFIRM_TIMEOUT_S`, `IDLE_ACK_TIMEOUT_S`, `GOAL_TIME_TOLERANCE_S` |
| Host watchdog timeout | `2.0 s` | Enforced on Raspberry Pi Host; valid hardware writes renew it |

## Robot descriptions

```python
from alohamini.model import get_robot_model

model = get_robot_model("alohamini2pro")
physical_xml = model.description_xml("collision")
planning_xml = model.description_xml("planning")
```

`description_xml()` returns ROS XML; `description_tree()` returns an independently editable element tree. Read `planning` and `kinematic` views through these interfaces; use `description_path()` only for actual source files. `description_names` lists available descriptions. Restart affected processes after updating model assets.

## Reading from Python

Replace the address and model with the actual configuration. See the [user guide](alohamini.md) for Raspberry Pi startup.

```python
from alohamini.client import HostClient, wait_for_cameras

with HostClient("robot-host", expected_model="alohamini2pro") as robot:
    snapshot = robot.read()
    print(snapshot.robot_model)
    print(snapshot.payload["_safety"])

    snapshot = wait_for_cameras(robot, ["forward"], timeout_s=1.0)
    forward_jpeg = snapshot.images["forward"]
```

`wait_for_cameras()` waits for one reply with frames from all requested cameras. A single `read(include_images=True)` may return an empty image map.

## Requests and responses

The client is a DEALER and the Host is a ROUTER, using TCP port 5556 by default.

- State request: a unique token ending in `:state`.
- Request including images: a unique token ending in `:full`.
- Recording image request: `<REQUEST_ID>:<episode UUID>:record`, using a separate bounded camera cursor.
- Response received by the DEALER: `[token, state_json, camera_name, jpeg, ...]`.
- The ROUTER client identity is part of the routing envelope, not the DEALER response contents.
- State requests must return only the token and JSON, with `_images=[]`.
- Camera names and order must exactly match `_images` in the JSON.

At most 3 requests are in flight by default; `request_window` accepts 1–16. A newer matching response supersedes older unanswered requests. Timeout clears in-flight requests while retaining the connection and verified control context; protocol errors close the connection. Neither returns cached state.

Call `set_recording_cameras(True)` at recording start, then use `read(include_images=True)` to receive image groups from the bounded queue. Each enable creates a new episode UUID; recording images are limited to one in-flight request. `_camera_buffer.pending=true` means the group is incomplete. Call `set_recording_cameras(False)` afterward.

## Commands

`send_command(targets, based_on=snapshot)` uses PUSH to Host port 5555. Configure `expected_model` explicitly and call `connect_control()` before the control loop to establish state and action connections. Anonymous commands are not sent to a Host lacking session/epoch information.

- `targets` is a nonempty mapping accepting model arm `*.pos`, `x.vel`, `y.vel`, `theta.vel`, `lift_axis.height_mm`, and `lift_axis.stop`. Values must be finite. The client does not fill omitted axes or expose raw lift-velocity commands.
- On receipt of a ZMQ command, the Host sets omitted base velocity axes to zero; an arm-only command also stops earlier base motion. Omitted arm/lift targets retain their previous targets.
- `lift_axis.stop=1` stops only the lift and is mutually exclusive with a height target. The Host sends zero velocity, waits at least 100 ms, then holds using local height feedback sampled afterward. Without a valid height reference it only stops and does not create a reference. Confirm rest using subsequent feedback.
- Joint positions follow Host calibration and normalization. Base x/y use m/s, theta uses deg/s, and lift targets use mm. See [ROS 2](ros2.md) for ROS unit conversions.
- JSON contains targets and `_command`, whose fields are `client_id`, monotonically increasing `sequence`, `host_session_id`, and `control_epoch`.
- Commands bind to the session and ownership in `based_on`; use a new snapshot after an epoch change. Release by the same client watchdog can recover, but Host restarts or takeover by another client must not resume old actions directly.
- Targets are validated before sending. Unavailable connections do not buffer offline targets, and targets are not resent automatically.
- A returned `CommandIdentity` means the message entered the transport queue, not that the Host accepted it or motors executed it. Later targets may overwrite unsent targets.
- If the channel is temporarily unwritable, returns `None` immediately while retaining the connection. The target was not sent and must not be recorded as a sent action. Generate a target from fresh state on the next cycle instead of resending the old one.

Action submission is nonblocking; state reads wait at most `timeout_s`. Without valid feedback for longer than the Host watchdog period, `send_command()` returns `None`; brief timeouts do not immediately disable sending. Applications manage policy queues; the Host enforces hardware protection and command admission.

The Host watchdog timeout is 2 seconds. Only valid commands that complete hardware writes renew it. Invalid, repeated, or other-owner commands do not renew it; write failures enter fault handling.

`close()` discards unsent messages and closes connections. It does not implicitly send position targets, disable torque, or home the robot. The Host watchdog handles stopping after the controller disconnects.

## State and units

`snapshot.payload` retains response fields, including unknown extensions:

| Field | Meaning |
| --- | --- |
| `_robot_metadata` | `schema_version=1`, model, calibration mapping metadata, and enabled cameras |
| `_host_timing` | Sampling times and clock domains supplied by the Host |
| `_safety` | Host protection, command source, ownership, and session information |
| `_motor_feedback` | Optional motor feedback; fields may be partial |
| `_software` | Optional software identity with `schema_version=1`, package version, Python source SHA256, Git commit and branch if available |
| `*.pos` | Existing Host joint position values; units depend on motor normalization |
| `lift_axis.height_mm` | Existing Host lift height in millimeters |
| `lift_axis.homed` | Whether the continuous-encoder height reference is valid; does not imply a height sensor or lower limit switch |
| `lift_axis.raw_tick` | Current single-turn encoder reading; omitted when the reference is invalid |
| `lift_axis.extended_ticks`, `lift_axis.zero_extended_ticks` | Continuous and zero-height counts from the same Host tracker; omitted when the reference is invalid |
| `lift_axis.reference_sequence` | Number of height-reference establishments in this Host session; increments when a new reference is established |

Check version, read times, and valid values before using `_motor_feedback`; do not replace missing fields with zeros.

Key diagnostic fields inside `_safety` include `phase`, `fault`, `current_trip`, `feedback_valid`, `control_owner`, `control_epoch`, `watchdog_active`, `joint_holds`, `gripper_holds`, `currents_ma`, and `lift_reference_valid`. When `_motor_feedback` reports a non-zero Feetech STS `packet_error` bitmask, active flags follow:

| Bit | Meaning |
| --- | --- |
| `0x01` | Input voltage error (supply voltage outside configured servo limits) |
| `0x02` | Angle limit error |
| `0x04` | Overheat error |
| `0x08` | OverEle (overcurrent) error |
| `0x20` | Overload error |

`client.software_version` returns a copy with `pc`, `host`, and `status`. Only the Python source hashes determine `matching` or `different`. Missing hashes give `unconfirmed`. Before the first reply, after a read timeout or connection failure, and after `close()`, the status is `unconfirmed` and `host` is `None`. A successful read refreshes the report. Restart each updated process to refresh its local identity.

Control requires `_safety.version=1`. A missing or unsupported version allows state reads but disables commands. When both peers report `_software.control_sha256`, the client warns on differences in hardware, runtime, calibration, model loading and protocol code. Training or policy edits alone only change `status`. The digest excludes model assets and device calibration data and grants no control rights. Older peers without a control digest use the full source check.

Lift parameters are in `_robot_metadata.lift_axis`: `ticks_per_revolution`, `lead_mm_per_revolution` (including gearing), and `direction_sign`. Height is `height_mm = direction_sign × (extended_ticks - zero_extended_ticks) × lead_mm_per_revolution / ticks_per_revolution`. Use continuous counts only within the same Host session and valid reference. Sampling tools must check `reference_sequence` and must not join data across reconnections.

`round_trip_s` is the client request round-trip duration. PC and Host monotonic timestamps cannot be subtracted directly; start a new timeline after Host restart.

## Errors and resource boundaries

### Client and wire errors

`ProtocolError` indicates a protocol error; `ModelMismatchError`, a model mismatch; `ResponseTimeoutError`, a timeout; `alohamini.errors.ConnectionError`, a transport error; and `CommandRejectedError`, current client conditions preventing submission. Read errors never return the previous frame.

### `HostControlSession` runtime errors

`alohamini.runtime.host_motion` distinguishes pre-motion refusals from in-flight faults:

| Exception | Meaning | Handling |
| --- | --- | --- |
| `ValueError`, `TypeError` | Invalid argument or out-of-range target detected **before** any command is queued | No motion occurred; adjust parameters and retry |
| `PermissionError` | Motion requested when the caller's write gate (`ensure_writable`) rejects writes | No motion occurred; enable motion when authorized |
| `TimeoutError` | Host did not confirm a queued command or idle handoff within timeout | `HostControlSession` stops owned motion; inspect state/link before continuing |
| `RuntimeError` | Stale feedback, Host session/calibration/lift-reference change, tracking failure, or validation error **after** a command was already queued (`Host motion interrupted`) | `HostControlSession` stops owned motion; never treated as a no-motion refusal |

For higher-level Agent, sandbox cell, and MCP tool error semantics, see [Robot agents](agents.md#tool-and-mcp-error-semantics).

### Resource boundaries

Duplicate JSON keys, nonfinite numbers, unsupported robot metadata versions, and inconsistent image envelopes are rejected. Limits are 1 MiB JSON, 8 MiB per frame, 32 MiB per response, and 16 cameras. JPEGs are returned as bytes; the client does not decode or validate pixels.

Use each client object in one thread only, and call `close()` or use `with`. Timeouts bound network requests, not real-time scheduling. Connections support IPv4 addresses or hostnames and must be used on trusted networks; the protocol has no authentication or encryption.

## Python policy evaluation

```bash
alohamini evaluate --host <PI_IP> --robot_model alohamini2pro \
  --policy my_policy:load --episode_time 30
```

`my_policy:load` is a no-argument factory in an importable developer module, not a model directory.
The returned object provides:

- `robot_metadata`: model, calibration, and lift parameters recorded with training data; do not substitute configuration read at startup.
- `reset()`: clear policy history, action queues, and preprocessor state; called once per episode.
- `select_action(snapshot)`: accepts a `HostSnapshot` and returns named Python float targets for every arm `*.pos`, three base velocities, and lift height. Uses the Host units above; unnamed vectors and end-effector deltas are not accepted.

The policy handles model loading, image decoding, preprocessing, postprocessing, and output coordinate conversion. See `examples/learning/custom_policy.py`.

Defaults are one episode, 60 seconds, and 30 Hz. Set episode count and reset time with `--num_episodes` and `--reset_time`. `--dataset NAME --task "TASK"` saves inputs, submitted requests, and actual sampling times; inference duration limits the actual rate.

Policies return finite named targets. Using calibration, the Host clamps normally normalized joints to `[-100,100]`, grippers to `[0,100]`, and lift travel to its limits; out-of-range degree joints are rejected. Evaluation records retain the original submitted values.

Evaluation frames store the submitted request in `action` / `requested_action` (including normalized values that may exceed limits), with `action_semantics="host_request_v1"` in the safety sidecar. `policy_action` stores predictions before fixed-dimension overrides. These fields do not confirm execution: the current frame's `_safety` contains feedback received before sending the command. Match `accepted_targets` using the full command identity in subsequent feedback; do not treat it as the outcome of the current request. Training readers do not automatically replace requests with accepted targets.

Evaluation uses cameras already enabled on the Host. It pauses during joint protection or prolonged disconnection, clears the old policy cache on recovery, and resumes. It ends if the Host restarts, another client takes control, calibration changes, or the lift reference changes. On exit, it requests position hold and zero base velocity if it still owns control. The Host watchdog remains active during inference.

## Camera subscription (5557)

When cameras are enabled, the Host provides a separate publication channel on TCP 5557 at the same listening address. Subscribe to `camera/<CAMERA_NAME>` with ZMQ SUB; messages contain `[topic, metadata_json, jpeg]`. `HostClient` does not subscribe to this channel.

- `schema_version=1`; `camera_name` matches the topic, `encoding=jpeg`, and `width/height` describe the rotated image.
- `host_session_id` matches the Host session in the 5556 state; each stream's `sequence` increases within that session. Clients should reset sequence checks when the session changes.
- `capture_monotonic_s` marks completion of the camera read, not exposure time; `capture_unix_ns` is converted using the same machine's `host_clock_reference`. Synchronize system clocks before using wall-clock timestamps across machines.
- JPEG data can be used directly in ROS `CompressedImage`.

With depth enabled, `rgbd/forward_d435i` publishes `[topic, metadata_json, jpeg, z16le_zlib]` on demand. The PC aligns depth. `detect-3d` drops frames with clock differences over 0.5 s. Publishing fixed-camera targets to `127.0.0.1:5558` with `--publish` requires accepted extrinsics and valid lift feedback within 40 ms before capture.

Subscriptions use cameras that are already enabled, acquire no motion control, and consume no recording cursor. Slow subscribers may drop frames without blocking Host control. With `--profile_timing`, `[HOST CAMERA STREAM avg ms/frame]` reports subscription-stream encoding time separately.

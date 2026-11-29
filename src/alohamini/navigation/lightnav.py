"""LightNav model service protocol."""

import base64
import json
import math
import re


def exchange(ws, action, data):
    ws.send(json.dumps({"action": action, "data": data}))
    msg = json.loads(ws.recv())
    if not isinstance(msg, dict) or msg.get("action") != action:
        raise ValueError(f"Unexpected reply to {action}")
    reply = msg.get("data")
    if not isinstance(reply, dict) or type(reply.get("rc")) is not int or reply["rc"] != 0:
        raise ValueError(f"LightNav {action} failed")
    return reply


def request_prediction(ws, seq, jpeg, instruction, *, continuous_follow=False):
    # SlowFast stores complete episodes. Rotate visual history before frame 65;
    # the ROS sequence and controller STOP/estop state are independent of reset.
    if continuous_follow and seq > 1 and (seq - 1) % 64 == 0:
        exchange(ws, "reset", {})
    return exchange(
        ws,
        "next",
        {"seq": seq, "instruction": instruction, "image": base64.b64encode(jpeg).decode("ascii")},
    )


def predict(ws, seq, jpeg, instruction):
    reply = request_prediction(ws, seq, jpeg, instruction)
    if (
        type(reply.get("seq")) is not int
        or reply["seq"] != seq
        or type(reply.get("stop")) is not bool
    ):
        raise ValueError("Invalid sequence or stop flag")
    if reply["stop"]:
        return None
    chunk = reply.get("actions")
    rows = chunk.get("actions") if isinstance(chunk, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("Empty LightNav trajectory")
    row = rows[0]
    if (
        not isinstance(row, list)
        or len(row) != 3
        or not all(type(v) in (int, float) and math.isfinite(v) for v in row)
    ):
        raise ValueError("Expected a finite forward, lateral, yaw waypoint")
    return row


def camera_topic(camera):
    from alohamini.model.cameras import CAMERA_NAMES

    if camera in CAMERA_NAMES:
        return f"/alohamini/cameras/{camera}/image_raw/compressed"
    if camera.startswith("/"):
        return camera
    raise ValueError("Select a registered camera or an absolute compressed-image topic")


def arrival_color(args):
    if args.no_color_arrival:
        if getattr(args, "chair", False):
            raise ValueError(
                "--chair requires a metric target; remove --no-color-arrival or --chair"
            )
        print("[arrival] disabled by --no-color-arrival", flush=True)
        return None
    if args.color:
        print(f"[arrival] enabled color={args.color} from --color", flush=True)
        return args.color
    instruction = args.instruction or ""
    colors = [
        c
        for c, zh in (("purple", "紫色"), ("blue", "蓝色"), ("green", "绿色"))
        if zh in instruction or re.search(rf"\b{c}\b", instruction, re.IGNORECASE | re.ASCII)
    ]
    if len(colors) == 1:
        print(f"[arrival] auto-enabled color={colors[0]} from instruction", flush=True)
        return colors[0]
    if getattr(args, "chair", False):
        if colors:
            raise ValueError("Ambiguous chair target; select --color explicitly")
        print("[arrival] enabled color=purple from --chair preset", flush=True)
        return "purple"
    reason = (
        "multiple supported colors; select --color"
        if colors
        else "no supported color in instruction"
    )
    print(f"[arrival] disabled: {reason}", flush=True)
    return None

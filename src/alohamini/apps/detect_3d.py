"""Local YOLO inference on the Host's synchronized RealSense color and depth stream."""

from __future__ import annotations

import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import zmq

from alohamini.perception.detection import Detector, YoloDetector, targets
from alohamini.perception.geometry import camera_transform, default_camera_transform
from alohamini.perception.target import MAX_AGE_S, TARGET_ENDPOINT
from alohamini.protocol import parse_rgbd_message

_CAMERA = "forward_d435i"
_MAX_AGE_NS = int(MAX_AGE_S * 1e9)


def _run(args, model: Detector, sub, pub, transform, serial):
    session = None
    target = args.target_frame
    missing_lift = False
    sequence = 0
    last_fresh = time.monotonic()
    while True:
        if not sub.poll(5000):
            raise TimeoutError("No forward_d435i RGB-D stream. Check Host --realsense-depth")
        parts = sub.recv_multipart()
        # Drop queued frames when inference is slower than capture.
        for _ in range(4):
            if not sub.poll(0):
                break
            parts = sub.recv_multipart()
        frame, depth = parse_rgbd_message(parts)
        if frame.camera_name != _CAMERA or (
            serial is not None and serial != depth.calibration.serial
        ):
            raise ValueError("Camera name or RealSense serial changed or differs from calibration")
        if session is None:
            session, serial = frame.host_session_id, depth.calibration.serial
            if transform is None:
                transform = default_camera_transform(
                    _CAMERA, serial, required=target is not None or pub is not None
                )
                if transform is not None:
                    target = "base_link"
            print(
                f"Receiving RGB-D from {_CAMERA} ({serial}), "
                f"frame={target or _CAMERA + '_camera_optical'}",
                file=sys.stderr,
            )
        if frame.host_session_id != session or frame.sequence <= sequence:
            raise ValueError("Host session changed or RGB-D sequence regressed. Restart detect-3d")
        sequence = frame.sequence
        if time.monotonic() - last_fresh > 5:
            raise ValueError(
                "No fresh RGB-D results for 5 s. Check clocks, network and inference time"
            )
        if abs(time.time_ns() - frame.capture_unix_ns) > _MAX_AGE_NS:
            continue
        image = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (frame.height, frame.width):
            raise ValueError("Color JPEG dimensions differ from the stream metadata")
        detections = model.detect(image)
        results = list(
            targets(
                frame,
                depth,
                detections,
                transform=transform,
                target=target,
            )
        )
        if abs(time.time_ns() - frame.capture_unix_ns) > _MAX_AGE_NS:
            continue
        last_fresh = time.monotonic()
        can_publish = target != "base_link" or depth.lift is not None
        if pub is not None and not can_publish and not missing_lift:
            print("Waiting for capture-time lift feedback before publishing", file=sys.stderr)
        missing_lift = not can_publish
        for value in results:
            payload = json.dumps(value, allow_nan=False, separators=(",", ":"))
            if pub is not None and can_publish:
                pub.send_string(payload, flags=zmq.NOBLOCK)
            print(payload, flush=True)


def detect_3d(args):
    if not args.host or any(c.isspace() or c in "/:[]" for c in args.host):
        raise ValueError("Provide a Host IPv4 address or hostname")
    if not 1 <= args.port <= 65535:
        raise ValueError("Invalid camera port")
    if args.target_frame not in (None, "base_link") and not args.extrinsic:
        raise ValueError("Only base_link can be selected without an explicit --extrinsic")
    transform = serial = None
    if args.extrinsic:
        args.target_frame = args.target_frame or "base_link"
        transform, serial = camera_transform(
            Path(args.extrinsic).expanduser(), camera=_CAMERA, target=args.target_frame
        )
    model = YoloDetector(
        Path(args.weights).expanduser(), args.confidence, args.class_id, args.device
    )
    with zmq.Context() as context, ExitStack() as sockets:
        sub = sockets.enter_context(context.socket(zmq.SUB))
        sub.linger = 0
        sub.rcvhwm = 2
        sub.maxmsgsize = 8 * 1024 * 1024
        sub.subscribe(f"rgbd/{_CAMERA}".encode())
        try:
            pub = None
            if args.publish:
                pub = sockets.enter_context(context.socket(zmq.PUB))
                pub.linger = 0
                pub.sndhwm = 2
                pub.bind(TARGET_ENDPOINT)
            sub.connect(f"tcp://{args.host}:{args.port}")
            _run(args, model, sub, pub, transform, serial)
        except zmq.ZMQError as error:
            raise RuntimeError(f"RGB-D transport error: {error}") from error

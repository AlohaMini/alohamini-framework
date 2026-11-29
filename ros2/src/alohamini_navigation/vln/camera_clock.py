"""Publish original exposure timestamps while the Host wall clock is synchronized."""

import json
import os
from pathlib import Path
import sys
import threading
import time

from clock_probe import assess, measure


class CameraClock:
    def __init__(self):
        self.verified_at = None

    def refresh(self, samples, now):
        result = assess(samples)
        if not result["passed"]:
            self.verified_at = None
            raise ValueError(result["reason"])
        self.verified_at = now

    def verify(self, capture_ns, now, wall_ns):
        verified_at = self.verified_at
        if verified_at is None or not 0 <= now - verified_at <= 30:
            raise ValueError("Host wall clock synchronization unavailable")
        if not 0 <= wall_ns - capture_ns < 250_000_000:
            raise ValueError("camera outside capture deadline")


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from alohamini_camera.camera_node import AlohaMiniCameraNode

    ctl, peer = sys.argv.pop(1), sys.argv.pop(1)
    clock = CameraClock()
    done = threading.Event()

    def refresh():
        try:
            clock.refresh(measure(peer, ctl), time.monotonic())
        except (OSError, ValueError, RuntimeError) as exc:
            clock.verified_at = None
            print(f"Host clock probe failed: {exc}", flush=True)

    def probe():
        while not done.wait(3):
            refresh()

    class Timed(AlohaMiniCameraNode):
        def frame_stamp(self, frame):
            clock.verify(frame.capture_unix_ns, time.monotonic(), time.time_ns())
            return super().frame_stamp(frame)

    # Probe before subscribing so startup does not discard frames during the SSH handshake.
    refresh()
    from alohamini.calibration.camera_info import load_camera_info_document
    from alohamini.navigation.configuration import required_cameras
    from alohamini.navigation.state import load_config

    folder = Path(os.environ["ALOHAMINI_VLN_CALIBRATION"])
    roles = load_config(os.environ["ALOHAMINI_VLN_CONFIG"])["cameras"]
    ros_args = ["--ros-args", "-p", "calibration_dir:=" + json.dumps(str(folder))]
    for camera in required_cameras(roles):
        info = load_camera_info_document(folder / "intrinsics" / f"{camera}.yaml")
        ros_args.extend(["-p", f"{camera}.frame_id:=" + json.dumps(info["frame_id"])])
    rclpy.init(args=[*sys.argv, *ros_args])
    node = Timed()
    worker = threading.Thread(target=probe, daemon=True)
    worker.start()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        done.set()
        print(f"camera summary: received={node.received} rejected={node.invalid}", flush=True)
        node.destroy_node()
        rclpy.try_shutdown()
        worker.join(timeout=8)


if __name__ == "__main__":
    main()

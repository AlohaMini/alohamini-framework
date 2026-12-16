"""Single-window capture. The Host owns motor torque throughout the session."""

import os
import socket
import time

import cv2
import numpy as np
import rclpy
import zmq
from alohamini_bridge.bridge_node import AlohaMiniBridge
from calibration_io import capture_path
from rclpy.executors import ExternalShutdownException
from rclpy.parameter import Parameter

from alohamini.protocol import parse_rgbd_message

from .capture import CAMERA, Capture, Feedback
from .motion import Planner, execute_confirmed
from .poses import schedule
from .solver import ARM
from .vision import measure

WINDOW = "AlohaMini | right arm | Q stop"


class StopRequested(Exception):
    """Normal exit from the preview window."""


class Session:
    def __init__(self, node, sub, model, board):
        self.node, self.sub = node, sub
        self.model, self.board = model, board
        self.planner = Planner(node)
        self.feedback = Feedback()
        self.snapshot = self.frame = self.calibration = None
        self.image = np.zeros((480, 640, 3), np.uint8)
        self.last_display = None
        self.title = "Waiting for Host and D435i"
        self.hint = ""
        self.key = -1

    def _receive(self):
        if self.node.measurement:
            snapshot, positions = self.node.measurement
            if snapshot is not self.snapshot:
                self.feedback.add(snapshot.payload, positions)
                self.snapshot = snapshot
            if (
                self.node.last_observation_error
                or time.monotonic() - self.snapshot.request_started_s > self.node.max_age
            ):
                raise RuntimeError(self.node.last_observation_error or "Host feedback lost.")
        latest = None
        for _ in range(2):
            if not self.sub.poll(0):
                break
            latest = self.sub.recv_multipart()
        if latest is not None:
            frame, depth = parse_rgbd_message(latest)
            if (
                frame.camera_name != CAMERA
                or self.calibration is not None
                and depth.calibration != self.calibration
                or self.frame is not None
                and (
                    frame.sequence <= self.frame.sequence
                    or frame.capture_monotonic_s <= self.frame.capture_monotonic_s
                )
            ):
                raise RuntimeError("D435i changed or frame repeated.")
            self.image = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
            if self.image is None or self.image.shape[:2] != (frame.height, frame.width):
                raise RuntimeError("Invalid D435i image.")
            self.frame, self.calibration = frame, depth.calibration
        if self.snapshot and self.frame:
            age = self.feedback.history[-1][0] - self.frame.capture_monotonic_s
            if self.frame.host_session_id != self.feedback.session:
                raise RuntimeError("D435i and robot sessions differ.")
            if not -0.25 <= age <= 0.8:
                raise RuntimeError(f"D435i frame out of sync ({age:.2f} s).")

    def _display(self):
        current = (self.title, self.hint, self.frame.sequence if self.frame else None)
        if self.last_display != current:
            width = 800
            height = int(width * self.image.shape[0] / self.image.shape[1])
            preview = cv2.resize(self.image, (width, height))
            view = cv2.copyMakeBorder(preview, 65, 0, 0, 0, cv2.BORDER_CONSTANT)
            for y, label in ((24, self.title), (51, self.hint)):
                cv2.putText(
                    view,
                    label,
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imshow(WINDOW, view)
            self.last_display = current
        self.key = cv2.waitKey(1) & 255
        if self.key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            raise StopRequested

    def poll(self, *, fresh=False):
        start = time.monotonic()
        while rclpy.ok():
            rclpy.spin_once(self.node, timeout_sec=0.01)
            try:
                self._receive()
            except (ValueError, KeyError, TypeError) as exc:
                # Never handle sensor faults as a recoverable plan rejection.
                raise RuntimeError(f"Invalid sensor data. {exc}") from exc
            self._display()
            if (
                self.snapshot
                and self.frame
                and (not fresh or self.snapshot.request_started_s > start)
            ):
                return self.node.measurement[1]
            if time.monotonic() - start > (1 if fresh else 10):
                raise TimeoutError("Check Host feedback and forward_d435i RGB-D.")
        raise KeyboardInterrupt

    def _stationary(self, after, target=None):
        self.hint = "Hold still" + (" | N skip" if target is not None else "")
        checked = None
        visible = False
        while True:
            positions = self.poll()
            if target is not None and self.key == ord("n"):
                return None
            row = self.feedback.aligned(self.frame, after)
            if not row:
                continue
            if target is not None and any(
                abs(row["positions"][n] - q) > 0.03 for n, q in zip(ARM, target, strict=True)
            ):
                self.hint = "Target not reached | N skip"
                continue
            if checked != self.frame.sequence:
                checked = self.frame.sequence
                visible = False
                try:
                    _, rms = measure(self.image, self.board, self.calibration.color)
                except ValueError as exc:
                    self.hint = str(exc) + (" | N skip" if target is not None else "")
                    continue
                if target is not None:
                    return row, rms
                self.hint = "Board visible | A set center"
                visible = True
            if visible and self.key == ord("a"):
                return positions

    def _review(self, target):
        # Two distinct keystrokes for each pose prevent held-key repeats.
        plan = None
        self.hint = "P plan | N skip"
        while True:
            positions = self.poll()
            if self.key == ord("n"):
                return None
            if self.key == ord("p"):
                self.hint = "Planning..."
                plan = None
                try:
                    plan = self.planner.plan(self.model, positions, target, self.poll)
                except ValueError as exc:
                    self.hint = f"{exc} P retry | N skip"
                else:
                    self.hint = "Check RViz and board clearance | SPACE move | N skip"
                    ready = time.monotonic() + 0.5
            elif plan is not None:
                try:
                    plan.check_start(positions)
                    if not self.planner.preview.get_subscription_count():
                        raise ValueError("Preview closed.")
                except ValueError as exc:
                    self.hint = f"{exc} P retry | N skip"
                    plan = None
                else:
                    if self.key == ord(" ") and time.monotonic() >= ready:
                        return plan

    def run(self):
        self.title = "Keep base and lift fixed"
        anchor = self._stationary(0)
        root = capture_path(CAMERA, "joint_hand_eye", None)
        print(f"Capture | {root}", flush=True)
        capture = Capture(root, self.board, self.feedback, self.calibration, self.model)
        poses = list(schedule())
        for i, pose in enumerate(poses):
            self.title = (
                f"{i + 1}/{len(poses)}  {pose.label}  |  {len(capture.manifest['samples'])} saved"
            )
            target = pose.target(anchor)
            plan = self._review(target)
            if plan is None:
                continue
            self.hint = "Moving | Q stop"
            execute_confirmed(self.node.commands, plan, self.poll)
            self.poll(fresh=True)
            measured = self._stationary(self.feedback.history[-1][0], target)
            if measured is not None:
                row, rms = measured
                capture.append(i, self.frame, row, rms)
        return root


def collect(host, model, board):
    if not host or any(c.isspace() or c in "/:[]" for c in host):
        raise ValueError("Provide a Host IPv4 address or hostname.")
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError("Use a desktop with RViz and OpenCV.")
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    rclpy.init(args=[])
    try:
        with (
            socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener,
            zmq.Context() as ctx,
            ctx.socket(zmq.SUB) as sub,
        ):
            sub.linger = 0
            sub.rcvhwm = 2
            sub.maxmsgsize = 8 * 1024 * 1024
            node = AlohaMiniBridge(
                instance_socket=listener,
                local_controller=True,
                use_global_arguments=False,
                parameter_overrides=[Parameter("host", value=host)],
            )
            try:
                # Subscribe only after the local bridge has claimed the joint-state topic.
                sub.subscribe(f"rgbd/{CAMERA}".encode())
                sub.connect(f"tcp://{host}:5557")
                return Session(node, sub, model, board).run()
            finally:
                node.destroy_node()
                status = node.commands.diagnostics()
                if status["stop_pending"] or (status["command_count"] and status["command_fault"]):
                    raise RuntimeError("Stop not confirmed. Check Host and arm.")
    except StopRequested:
        print("Stopped. Saved samples retained.")
        return None
    except ExternalShutdownException:
        raise KeyboardInterrupt from None
    finally:
        rclpy.try_shutdown()
        cv2.destroyAllWindows()

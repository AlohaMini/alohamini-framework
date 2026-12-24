"""Map native Host images into named agent views, in the base_link frame."""

import time

import cv2
import numpy as np
import zmq

from alohamini.agents.types import CameraView
from alohamini.calibration.camera_extrinsics import (
    load_extrinsic,
    load_extrinsic_document,
    parent_camera_matrix,
)
from alohamini.calibration.camera_info import (
    camera_info_is_accepted,
    load_camera_info_document,
    validate_frame_against_camera_info,
)
from alohamini.datasets.images import decode_host_image
from alohamini.kinematics.arm import quaternion_to_matrix
from alohamini.perception.geometry import (
    align_depth,
    camera_transform,
    default_camera_transform,
    realsense_rectification_maps,
)
from alohamini.perception.rectification import rectification_maps
from alohamini.perception.rgbd_stream import (
    RGBDStream,
    RGBDStreamError,
    decode_rgbd_bgr,
    subscribe_rgbd,
)

RGBD = "forward_d435i"


def _rectified(rgb, matrix, distortion, pose, depth=None, *, distortion_model="plumb_bob"):
    if distortion_model == "equidistant" or np.any(distortion):
        maps = rectification_maps(
            matrix,
            distortion,
            rgb.shape[1::-1],
            distortion_model=distortion_model,
        )
        rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
        if depth is not None:
            depth = cv2.remap(depth, *maps, cv2.INTER_NEAREST)
    return CameraView(rgb, matrix, pose, depth)


class Camera:
    def __init__(self, name, paths):
        self.name = name
        self.info = None
        if paths is None:
            return
        if set(paths) != {"intrinsics", "extrinsics"}:
            raise ValueError(f"{name}: provide intrinsics and extrinsics")
        info = self.info = load_camera_info_document(paths["intrinsics"])
        path = paths["extrinsics"]
        doc = load_extrinsic_document(path)
        model = info["distortion_model"]
        if not camera_info_is_accepted(info) or model not in ("plumb_bob", "equidistant"):
            raise ValueError(f"{name}: expected accepted plumb_bob or equidistant intrinsics")
        if info["camera_name"] != name or doc.get("camera_name") != name:
            raise ValueError(f"{name}: camera calibration name mismatch")
        self.distortion_model = model
        self.K = np.asarray(info["camera_matrix"]["data"], float).reshape(3, 3)
        self.distortion = np.asarray(info["distortion_coefficients"]["data"], float)
        valid_shapes = ((4,),) if model == "equidistant" else ((4,), (5,), (8,), (12,), (14,))
        if self.distortion.shape not in valid_shapes:
            raise ValueError(f"{name}: invalid distortion coefficients")
        if "T_mount_link_from_camera_optical" in doc:
            self.parent, child, xyz, quaternion = load_extrinsic(path)
            if child != info["frame_id"]:
                raise ValueError(f"{name}: optical frame mismatch")
            self.transform = np.eye(4)
            self.transform[:3, :3] = quaternion_to_matrix(quaternion)
            self.transform[:3, 3] = xyz
        else:
            self.parent = doc.get("parent_frame")
            self.transform = parent_camera_matrix(doc, self.parent, info["frame_id"])

    def view(self, snapshot, poses):
        rgb = decode_host_image(snapshot.images[self.name])
        if self.info is None:
            return CameraView(rgb)
        validate_frame_against_camera_info(self.info, self.name, *rgb.shape[1::-1])
        if self.parent not in poses:
            raise ValueError(f"Unknown camera mount {self.parent}")
        times = snapshot.payload["_host_timing"]
        stamp = times["camera_capture_monotonic_s"][self.name]
        if abs(stamp - times["state_sample_finished_monotonic_s"]) > 0.1:
            raise RuntimeError(f"{self.name}: stale capture relative to joint feedback")
        return _rectified(
            rgb,
            self.K,
            self.distortion,
            poses[self.parent] @ self.transform,
            distortion_model=self.distortion_model,
        )


class RealSense:
    """Use the paired RGB-D packet, never depth from a different color exposure."""

    def __init__(self, paths):
        self.pose = serial = None
        if paths is not None:
            if set(paths) != {"extrinsics"}:
                raise ValueError("forward_d435i uses live intrinsics, provide only extrinsics")
            self.pose, serial = camera_transform(
                paths["extrinsics"], camera=RGBD, target="base_link"
            )
        self.stream = RGBDStream(RGBD, serial)

    def connect(self, host, stack):
        context = stack.enter_context(zmq.Context())
        self.sub = stack.enter_context(subscribe_rgbd(context, host, RGBD))

    def view(self, snapshot):
        since = snapshot.payload["_host_timing"]["state_sample_started_monotonic_s"]
        session = snapshot.payload["_safety"]["host_session_id"]
        if not session:
            raise RuntimeError("Missing Host session for RGB-D")
        deadline = time.monotonic() + 2
        while (remaining := deadline - time.monotonic()) > 0 and self.sub.poll(
            int(remaining * 1000)
        ):
            lookup = self.stream.serial is None
            try:
                packet = self.stream.parse(
                    self.sub.recv_multipart(), expected_session=session, since=since
                )
            except RGBDStreamError as exc:
                raise RuntimeError(str(exc)) from exc
            if packet is None:
                continue
            frame, depth = packet
            if lookup:
                self.pose = default_camera_transform(RGBD, self.stream.serial, required=False)
            lens = depth.calibration.color
            matrix = np.array([[lens.fx, 0, lens.ppx], [0, lens.fy, lens.ppy], [0, 0, 1.0]])
            rgb = cv2.cvtColor(decode_rgbd_bgr(frame), cv2.COLOR_BGR2RGB)
            aligned = align_depth(depth)
            maps = realsense_rectification_maps(lens)
            if maps is not None:
                rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
                aligned = cv2.remap(aligned, *maps, cv2.INTER_NEAREST)
            return CameraView(rgb, matrix, self.pose, aligned)
        raise TimeoutError("No fresh RGB-D frame. Check Host --realsense-depth")

"""Capture-time calibration, floor contact and short-horizon target memory."""

import math
from collections import deque
from pathlib import Path

import numpy as np

from alohamini.calibration.camera_extrinsics import (
    load_extrinsic_document,
    parent_camera_matrix,
    resolve_extrinsic_path,
)
from alohamini.calibration.camera_info import (
    bundled_camera_calibration_dir,
    is_default_camera_calibration_dir,
    load_camera_info_document,
    resolve_camera_info_path,
    validate_frame_against_camera_info,
)
from alohamini.model import get_robot_model
from alohamini.model.cameras import CAMERA_NAMES
from alohamini.model.joint_spec import ModelJointSpecification

from .configuration import read_document
from .local_grid import CalibrationSource, _valid_geometry, ground_ray_distance
from .state import Pose


def mounting(ext, model, camera):
    if ext.get("robot_model", model) != model:
        raise ValueError(f"{camera}: calibration robot_model differs from Host")
    supported = ext.get("supported_robot_models")
    if supported is not None and (not isinstance(supported, list) or model not in supported):
        raise ValueError(f"{camera}: calibration does not support robot_model {model!r}")
    link = ext.get("mount_link")
    robot = get_robot_model(model)
    if link is None:
        stock = robot.directory / "config/navigation/camera-mounts.json"
        if stock.is_file():
            link = read_document(stock).get(camera)
    if link in ("base_link", "vertical_link"):
        return link == "vertical_link", "generic"
    if not link:
        raise ValueError(f"{camera}: set calibration mount_link to base_link or vertical_link")
    geometry = ModelJointSpecification.from_model(robot).geometry_model
    joints = {
        j.find("child").get("link"): j
        for j in geometry.description_tree("collision").findall("joint")
    }
    moving = False
    current = link
    while current != "base_link":
        joint = joints.get(current)
        if joint is None:
            raise ValueError(f"{camera}: unknown calibration mount_link {link!r}")
        if joint.get("name") == "vertical_move":
            moving = True
        elif joint.get("type") != "fixed":
            raise ValueError(f"{camera}: unsupported moving mount {link!r}")
        current = joint.find("parent").get("link")
    view = {"front_camera": "forward", "chest_camera": "chest"}.get(link, "generic")
    return moving, view


class Rectifier:
    def __init__(self, folder, camera, model="alohamini2pro"):
        from alohamini.perception.rectification import rectification_maps

        folder = Path(folder).expanduser()
        if camera not in CAMERA_NAMES:
            raise ValueError(f"Unknown VLN camera: {camera}")
        raw_path = resolve_camera_info_path(folder, camera)
        rect_path = resolve_camera_info_path(folder, camera, rectified=True)
        ext_path = resolve_extrinsic_path(folder, camera)
        has_local = raw_path is not None or rect_path is not None or ext_path is not None
        if not has_local and is_default_camera_calibration_dir(folder):
            bundled = bundled_camera_calibration_dir(model)
            if bundled is not None:
                b_raw = resolve_camera_info_path(bundled, camera)
                b_ext = resolve_extrinsic_path(bundled, camera)
                if b_raw is not None and b_ext is not None:
                    raw_path = b_raw
                    rect_path = resolve_camera_info_path(bundled, camera, rectified=True)
                    ext_path = b_ext
        if raw_path is None:
            raise FileNotFoundError(folder / "intrinsics" / f"{camera}.yaml")
        if ext_path is None:
            raise FileNotFoundError(folder / "extrinsics" / f"{camera}.yaml")
        raw = load_camera_info_document(raw_path)
        validate_frame_against_camera_info(raw, camera, 640, 480)
        distortion_model = raw["distortion_model"]
        if (
            not str(raw.get("status", "")).startswith("accepted_")
            or raw.get("image_geometry", "raw") != "raw"
            or distortion_model not in ("plumb_bob", "equidistant")
        ):
            raise ValueError(f"{camera}: expected accepted raw plumb_bob or equidistant intrinsics")
        self.distortion_model = distortion_model
        K0 = np.array(raw["camera_matrix"]["data"], float).reshape(3, 3)
        D = np.array(raw["distortion_coefficients"]["data"], float)
        if rect_path is not None:
            intr = load_camera_info_document(rect_path)
            validate_frame_against_camera_info(intr, camera, 640, 480)
        else:
            # A monocular CameraInfo projection already specifies the rectified output intrinsics.
            projection = np.asarray(raw["projection_matrix"]["data"], float).reshape(3, 4)
            intr = {**raw, "image_geometry": "rectified",
                    "camera_matrix": {"data": projection[:, :3].ravel().tolist()},
                    "distortion_coefficients": {"data": [0.] * len(D)},
                    "rectification": {"K_new": projection[:, :3].tolist(),
                                      "K_original": K0.tolist(), "distortion_original": D.tolist()}}
        ext = load_extrinsic_document(ext_path)
        rect = intr.get("rectification")
        if (
            not isinstance(rect, dict)
            or not {"K_new", "K_original", "distortion_original"} <= rect.keys()
        ):
            raise ValueError(f"{camera}: incomplete rectification parameters")
        self.K = np.asarray(rect["K_new"], float)
        self.T = parent_camera_matrix(ext, "base_link", raw["frame_id"])
        self.source = CalibrationSource(intr, ext)
        self.camera = camera
        self.on_lift, self.view = mounting(ext, model, camera)
        self.frame_id = raw["frame_id"]
        projection = np.asarray(intr["projection_matrix"]["data"], float).reshape(3, 4)
        rotation = np.asarray(intr["rectification_matrix"]["data"], float).reshape(3, 3)
        valid_coeff_lengths = (4,) if distortion_model == "equidistant" else (4, 5, 8, 12, 14)
        if (
            ext.get("camera_name") != camera
            or raw["frame_id"] != intr["frame_id"]
            or not np.allclose(rotation, np.eye(3))
            or not np.allclose(projection[:, 3], 0)
            or not _valid_geometry(self.K, self.T)
            or self.T[2, 3] <= 0
            or not np.allclose(projection[:, :3], self.K)
            or len(D) not in valid_coeff_lengths
            or not np.array_equal(rect["K_original"], K0)
            or not np.array_equal(rect["distortion_original"], D)
            or not self.source.matches(self.K, self.T, (480, 640))
        ):
            raise ValueError(
                f"{camera}: inconsistent optical frames, rectification or base calibration"
            )
        self.maps = rectification_maps(
            K0, D, (640, 480), output_matrix=self.K, distortion_model=distortion_model
        )
        x,y = self.maps
        self.excluded, self.arrival_excluded = self.masks(x, y, self.view)

    @staticmethod
    def masks(x, y, camera):
        # x/y index the RAW 640x480 image at each rectified output pixel.
        # Mask out-of-frame remap samples plus a 12 px left/right margin where lens
        # rectification interpolation and monocular depth padding are unreliable.
        edges = (x < 12) | (x >= 628) | (y < 0) | (y >= 480)
        edges[:, :12] = edges[:, -12:] = True
        if camera == "generic":
            return edges, edges.copy()
        # Exclude bottom raw rows occluded by the robot's own body: the front chassis
        # deck/harness enters the forward view at y >= 422, and the lower torso/mount
        # enters the chest view at y >= 460.
        depth = edges | (y >= (422 if camera == "forward" else 460))
        if camera == "chest":
            return depth, depth.copy()
        # Forward floor-contact arrival retains near-bumper ground pixels down to y=475
        # (above the bottom chassis rim/reflection at y > 475), while masking the left
        # and right front harness cable loops protruding into the bottom of the raw FOV.
        left_loop = (x >= 219) & (x <= 251) & (y >= 463)
        right_loop = (x >= 419) & (x <= 457) & (y >= 451)
        return depth, edges | (y > 475) | left_loop | right_loop

    def decode(self, data):
        import cv2
        raw = cv2.imdecode(np.frombuffer(data,np.uint8), cv2.IMREAD_COLOR)
        if raw is None or raw.shape != (480,640,3):
            raise ValueError("expected raw compressed 640x480 camera image")
        return cv2.remap(raw,*self.maps,cv2.INTER_LINEAR)


class LiftHistory:
    """All values are in the URDF prismatic joint coordinate (metres)."""
    def __init__(self):
        self.samples = deque(maxlen=128)
        self.baseline = None

    def push_joint_state(self, stamp, names, positions):
        # The native bridge and read-only ingress use the same URDF metre coordinate.
        matches = [i for i, name in enumerate(names) if name in ("vertical_move", "lift_axis")]
        if len(matches) == 1 and matches[0] < len(positions):
            self.push(stamp, positions[matches[0]])

    def push(self, stamp, value):
        # The Pro lift can settle one encoder count past its homed lower stop.
        tick_m = 0.131 / 4096
        if not math.isfinite(value) or not -tick_m <= value <= 0.6:
            return
        if self.samples and stamp <= self.samples[-1][0]:
            return
        value = max(0.0, value)
        self.samples.append((stamp,value))
        if self.baseline is None:
            window = [(t,v) for t,v in self.samples if 0 <= stamp-t <= .6]
            values = [v for _,v in window]
            if (
                len(values) >= 3
                and stamp - window[0][0] >= 0.30
                and max(values) - min(values) <= 0.001
                and all(
                    b[0] - a[0] <= 0.20 for a, b in zip(window, window[1:], strict=False)
                )
            ):
                self.baseline = float(np.median(values))

    def delta(self, stamp):
        if self.baseline is None:
            return None
        for (a, x), (b, y) in zip(self.samples, list(self.samples)[1:], strict=False):
            if a <= stamp <= b and b - a <= 0.20:
                return x + (y - x) * (stamp - a) / (b - a) - self.baseline
        if self.samples and 0 <= stamp - self.samples[-1][0] <= 0.08:
            a, x = self.samples[-1]
            if len(self.samples) >= 2 and abs(x - self.samples[-2][1]) <= 0.0005:
                return x - self.baseline
        return None


class PoseHistory:
    """Interpolate authoritative wheel-derived controller poses in one odometry epoch."""
    def __init__(self):
        self.samples = deque(maxlen=256)
        self.epoch = None

    def push(self, stamp, pose, epoch):
        if epoch != self.epoch:
            self.samples.clear()
            self.epoch = epoch
        if not self.samples or stamp > self.samples[-1][0]:
            self.samples.append((stamp, pose))

    def at(self, stamp):
        for (a, p), (b, q) in zip(self.samples, list(self.samples)[1:], strict=False):
            if a <= stamp <= b and b - a <= 0.25:
                f = (stamp - a) / (b - a)
                return Pose(
                    p.x + f * (q.x - p.x),
                    p.y + f * (q.y - p.y),
                    p.yaw + f * math.remainder(q.yaw - p.yaw, math.tau),
                )
        return None


class HSVContact:
    # The lab lavender block has H=115..124 on both USB cameras under room light.
    ranges = {"purple": (115, 165), "blue": (95, 124), "green": (35, 88)}

    def __init__(self, color, hue=None, min_area=24, min_saturation=65, min_value=40):
        self.hue = self.ranges[color] if hue is None else hue
        if not (
            0 <= self.hue[0] <= self.hue[1] <= 179
            and min_area >= 1
            and 0 <= min_saturation <= 255
            and 0 <= min_value <= 255
        ):
            raise ValueError("invalid HSV contact range or component size")
        self.min_area = min_area
        self.saturation = min_saturation
        self.value = min_value

    def __call__(self, bgr, excluded=None):
        import cv2

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv, (self.hue[0], self.saturation, self.value), (self.hue[1], 255, 255)
        )
        if excluded is not None:
            mask[excluded] = 0
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, area = stats[i]
        if area < self.min_area or x <= 0 or x + w >= mask.shape[1] or y + h >= mask.shape[0]:
            return None
        bottom = int(y + h - 1)
        ys, xs = np.nonzero(labels[max(0, bottom - 2) : bottom + 1] == i)
        return float(np.median(xs)), bottom


class TargetMemory:
    def __init__(self, target, footprint, memory_s=3.5, confirm_pair=False):
        self.target = target
        self.front = max(x for x, y in footprint)
        self.half_width = max(abs(y) for x, y in footprint)
        self.memory = memory_s
        self.confirm_pair = confirm_pair
        self.reset()

    def reset(self):
        self.last = None
        self.candidates = {}

    def observe(self, stamp, pose, pixel, camera, delta):
        if pixel is None or delta is None:
            return False
        u, v = pixel
        height, width = camera.arrival_excluded.shape
        if not (0 <= u < width and 0 <= v < height) or camera.arrival_excluded[int(v), int(u)]:
            return False
        ray = ground_ray_distance(u, v, camera.K, camera.T, delta)
        if ray is None:
            return False
        (x, y), r = ray
        if x <= 0 or (camera.view == "chest" and not 0.15 <= r <= 1.0):
            return False
        if camera.view != "chest" and (not 0.20 <= r <= 2.20 or abs(y) > 1.0):
            return False
        if self.last and stamp <= self.last[0]:
            return False
        world = pose.transform(Pose(x, y, 0))
        if self.confirm_pair:
            # Two distinct exposures must locate the same contact on the ground.
            previous = self.candidates.get(camera.camera)
            if previous is not None and stamp <= previous[0]:
                return False
            self.candidates[camera.camera] = (stamp, world)
            if (
                previous is None
                or stamp - previous[0] > 0.35
                or math.hypot(world.x - previous[1].x, world.y - previous[1].y) > 0.08
            ):
                return False
        self.last = (stamp, world, camera.camera)
        return True

    def message(self, stamp, pose):
        if self.last is None or not 0 <= stamp - self.last[0] < self.memory or pose is None:
            return None
        seen, world, cam = self.last
        dx, dy = world.x - pose.x, world.y - pose.y
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        x, y = c * dx + s * dy, -s * dx + c * dy
        if x <= 0:
            return None
        clearance = math.hypot(max(0.0, x - self.front), max(0.0, abs(y) - self.half_width))
        return dict(
            target_id=self.target,
            target_confirmed=True,
            source="measured_metric",
            stamp_ns=round(stamp * 1e9),
            observed_ns=round(seen * 1e9),
            camera=cam,
            distance_m=clearance,
            bumper_clearance_m=clearance,
            range_from_base_m=math.hypot(x, y),
            x_m=x,
            y_m=y,
        )

"""Four synchronized RGB views on the AlohaMini camera mounts."""

from pathlib import Path

import numpy as np
from embodichain.lab.sim.sensors import CameraCfg

from alohamini.calibration.camera_extrinsics import (
    load_extrinsic_document,
    resolve_camera_calibration_pair,
    validate_extrinsic_document,
)
from alohamini.calibration.camera_info import (
    bundled_camera_calibration_dir,
    camera_info_is_accepted,
    load_camera_info_document,
    validate_frame_against_camera_info,
)
from alohamini.kinematics.arm import quaternion_to_matrix
from alohamini.paths import WorkspacePaths
from alohamini.simulation.frames import rigid_transform
from alohamini.simulation.lens import Lens
from alohamini.simulation.scene import load_scene

MOUNTS = {
    "forward": "front_camera",
    "chest": "chest_camera",
    "wrist_left": "left_camera",
    "wrist_right": "right_camera",
}
SIZE = (640, 480)
_DEFAULT_MODEL = "alohamini2pro"
# DexSim ray tracing intersects opaque camera housing meshes (up to 19.1 mm along mount +Z).
_HOUSING_CLEARANCE_Z_M = 0.020
_HOUSING_HALF_XY_M = 0.019


def _clear_housing_eye(eye, forward):
    """Advance an optical center sitting inside the opaque STL lens barrel along its look ray."""
    eye = np.asarray(eye, dtype=float).copy()
    forward = np.asarray(forward, dtype=float)
    if (
        abs(eye[0]) < _HOUSING_HALF_XY_M
        and abs(eye[1]) < _HOUSING_HALF_XY_M
        and eye[2] < _HOUSING_CLEARANCE_Z_M
        and forward[2] > 0.5
    ):
        eye = eye + forward * ((_HOUSING_CLEARANCE_Z_M - eye[2]) / forward[2])
    return eye


def _nominal(name, body):
    # The URDF optical axes point along mount +Z. The two body cameras have
    # local X pointing down. The wrist cameras have local Y pointing down.
    wrist = name.startswith("wrist_")
    optical = np.eye(4)
    if not wrist:
        optical[:2, :2] = [[0, 1], [-1, 0]]
    optical[2, 3] = _HOUSING_CLEARANCE_Z_M
    width, height = SIZE
    f = height / 2 / np.tan(np.deg2rad(30 if wrist else 32.5))
    return dict(
        name=name,
        body=body,
        T_body_camera_optical=optical.tolist(),
        intrinsics={
            "resolution": list(SIZE),
            "K": [[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]],
            "D": [0] * 5,
            "distortion_model": "plumb_bob",
            "status": "nominal_urdf",
        },
    )


def _calibration_dir_definitions(calibration_dir, *, model, fallback_to_default):
    definitions = {}
    for name, body in MOUNTS.items():
        pair = resolve_camera_calibration_pair(
            calibration_dir,
            name,
            robot_model=model,
            fallback_to_default=fallback_to_default,
        )
        if pair is None:
            raise ValueError(f"Missing calibration pair for {name} under {calibration_dir}")
        intr_path, ext_path = pair
        intr = load_camera_info_document(intr_path)
        if not camera_info_is_accepted(intr):
            raise ValueError(
                f"Refusing non-accepted camera intrinsics for {name}: {intr.get('status')}"
            )
        validate_frame_against_camera_info(intr, name, *SIZE)
        ext_doc = load_extrinsic_document(ext_path)
        mount_link, _, xyz, quat = validate_extrinsic_document(ext_doc, source=ext_path)
        if mount_link != body:
            raise ValueError(f"{name} requires mount_link {body}, got {mount_link}")
        transform = ext_doc["T_mount_link_from_camera_optical"]
        if "matrix" in transform:
            matrix = rigid_transform(transform["matrix"])
        else:
            matrix = np.eye(4)
            matrix[:3, :3] = quaternion_to_matrix(quat)
            matrix[:3, 3] = xyz
        K = np.asarray(intr["camera_matrix"]["data"], dtype=float).reshape(3, 3)
        D = [float(v) for v in intr["distortion_coefficients"]["data"]]
        definitions[name] = dict(
            name=name,
            body=mount_link,
            T_body_camera_optical=matrix.tolist(),
            intrinsics={
                "resolution": [int(intr["image_width"]), int(intr["image_height"])],
                "K": K.tolist(),
                "D": D,
                "distortion_model": intr["distortion_model"],
                "status": intr.get("status", "accepted_local"),
            },
        )
    return definitions


def _load_definitions(rig, model):
    if rig is None:
        bundled = bundled_camera_calibration_dir(model)
        if bundled is not None:
            return _calibration_dir_definitions(bundled, model=model, fallback_to_default=False)
        return {name: _nominal(name, body) for name, body in MOUNTS.items()}
    if str(rig) == "default":
        ws_dir = WorkspacePaths().calibration / "cameras"
        return _calibration_dir_definitions(ws_dir, model=model, fallback_to_default=True)
    path = Path(rig).expanduser()
    if path.is_dir():
        return _calibration_dir_definitions(path, model=model, fallback_to_default=False)
    definitions = {c["name"]: c for c in load_scene(path)["cameras"]}
    if definitions.keys() != MOUNTS.keys():
        raise ValueError(f"alohamini4 requires exactly {', '.join(MOUNTS)}")
    return definitions


class RobotCameras:
    """An optical calibration snapshot, reusable across newly created worlds."""

    def __init__(self, path=None, *, model=_DEFAULT_MODEL):
        self.definitions = _load_definitions(path, model)
        self.configs = {}
        self.distorted = {}
        for name, body in MOUNTS.items():
            c = self.definitions[name]
            if c["body"] != body or "intrinsics" not in c:
                raise ValueError(f"{name} requires optical calibration relative to {body}")
            try:
                lens = Lens(c["intrinsics"])
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"Invalid intrinsics for {name}: {exc}") from exc
            if lens.size != SIZE:
                raise ValueError(f"{name} requires 640x480 calibration")
            K = lens.K
            if lens.kind == "equidistant" or np.any(lens.D):
                self.distorted[name] = lens
                K = lens.rendering[0]
            t = rigid_transform(c["T_body_camera_optical"])
            eye = _clear_housing_eye(t[:3, 3], t[:3, 2])
            self.configs[name] = dict(
                uid=name,
                width=SIZE[0],
                height=SIZE[1],
                # OpenCV samples integer centres. Native pixels have their centre at i + 0.5.
                intrinsics=(
                    float(K[0, 0]),
                    float(K[1, 1]),
                    float(K[0, 2] + 0.5),
                    float(K[1, 2] + 0.5),
                ),
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    parent=body, eye=tuple(eye), target=tuple(eye + t[:3, 2]), up=tuple(-t[:3, 1])
                ),
                enable_color=True,
                enable_depth=False,
                enable_normal=False,
                enable_mask=False,
            )

    def attach(self, world):
        sensors = {}
        for name, config in self.configs.items():
            sensor = world.sim.add_sensor(CameraCfg(**config))
            if not sensor.is_attached:
                raise RuntimeError(f"Failed to attach {name} to {MOUNTS[name]}")
            sensors[name] = sensor
        world.rgb_cameras = sensors

    def images(self, frames):
        return {
            name: self.distorted[name].raw_image(rgb) if name in self.distorted else rgb
            for name, rgb in frames.items()
        }

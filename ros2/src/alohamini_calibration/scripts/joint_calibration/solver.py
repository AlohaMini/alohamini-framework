"""Fit camera and internal joint offsets using a rigid, unknown board mount."""

from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np

from alohamini.calibration.lift import LIFT_FEEDBACK_TOLERANCE_M
from alohamini.kinematics.arm import matrix_to_quaternion
from alohamini.runtime.joint_trajectory import RIGHT_ARM_JOINTS as ARM
from alohamini.simulation.frames import rigid_transform

# A first-axis bias is indistinguishable from a rotation of the camera about
# that axis. A last-axis bias is absorbed by the unknown board mounting pose.
FREE = ARM[1:-1]
TIP = "right_Fixed_Jaw"
MIN_FIT = 24
MIN_CHECK = 8
DEFAULT_CAMERA = "forward_d435i"
DEFAULT_OPTICAL_FRAME = f"{DEFAULT_CAMERA}_camera_optical"


def export_coupled_extrinsic(report: dict, *, realsense_serial: str | None = None) -> dict:
    """Build a canonical camera_extrinsics candidate block from a joint hand-eye report.

    Always preserves ``status: "candidate_joint_hand_eye"`` and
    ``requires_coupled_joint_offsets: True`` so standalone installation remains gated
    until the coupled joint offsets and independent check points are verified.
    """
    if not isinstance(report, dict) or report.get("status") == "rejected":
        raise ValueError("Cannot export extrinsic from a rejected joint_hand_eye report")
    coupled = report.get("coupled_candidate")
    if not isinstance(coupled, dict) or "base_link_from_optical" not in coupled:
        raise ValueError("joint_hand_eye report lacks coupled_candidate")
    camera = rigid_transform(np.asarray(coupled["base_link_from_optical"], dtype=float))
    transform_block = {
        "xyz_m": camera[:3, 3].tolist(),
        "quaternion_xyzw": matrix_to_quaternion(camera[:3, :3]),
        "matrix": camera.tolist(),
    }
    serial = realsense_serial if realsense_serial is not None else report.get("realsense_serial")
    if serial is not None and (
        not isinstance(serial, str) or not serial or not serial.isascii() or not serial.isalnum()
    ):
        raise ValueError(f"Invalid realsense_serial: {serial!r}")
    camera_name = str(report.get("camera_name") or DEFAULT_CAMERA)
    optical_frame = f"{camera_name}_camera_optical"
    return {
        "schema_version": 1,
        "status": "candidate_joint_hand_eye",
        "calibration_type": "eye_to_hand",
        "camera_name": camera_name,
        **({"realsense_serial": serial} if serial is not None else {}),
        "parent_frame": "base_link",
        "mount_link": "base_link",
        "optical_frame": optical_frame,
        "requires_coupled_joint_offsets": True,
        "coupled_joint_offsets_rad": dict(coupled["add_to_urdf_rad"]),
        "T_parent_from_camera_optical": transform_block,
        "T_mount_link_from_camera_optical": dict(transform_block),
    }


@dataclass(frozen=True)
class Sample:
    joints: dict
    camera_board: np.ndarray
    validation: bool


def _rotation_mean(matrices):
    u, _, v = np.linalg.svd(matrices.mean(axis=0))
    u[:, -1] *= np.linalg.det(u @ v)
    return u @ v


def _centers(poses, center):
    return poses[:, :3, 3] + poses[:, :3, :3] @ center


def _mount(poses, center):
    result = np.eye(4)
    result[:3, :3] = _rotation_mean(poses[:, :3, :3])
    result[:3, 3] = _centers(poses, center).mean(axis=0) - result[:3, :3] @ center
    return result


def _errors(observed, predicted, center):
    distance = np.linalg.norm(_centers(predicted, center) - _centers(observed, center), axis=1)
    relative = observed[:, :3, :3].transpose(0, 2, 1) @ predicted[:, :3, :3]
    angle = np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1))
    return {
        "center_rms_mm": float(1000 * np.sqrt(np.mean(distance**2))),
        "center_max_mm": float(1000 * distance.max()),
        "rotation_rms_deg": float(np.degrees(np.sqrt(np.mean(angle**2)))),
    }


class Chain:
    """Cache nominal URDF links. Each local correction precedes its descendants."""

    def __init__(self, model, samples):
        self.model = model
        poses = [model.forward(s.joints) for s in samples]
        self.frames = [np.stack([p[model.joints[name].child] for p in poses]) for name in FREE]
        self.frames.append(np.stack([p[TIP] for p in poses]))
        self.links = [np.linalg.inv(a) @ b for a, b in pairwise(self.frames)]

    def forward(self, offsets):
        result = self.frames[0]
        for name, offset, link in zip(FREE, offsets, self.links, strict=True):
            result = result @ self.model.joints[name].motion(offset) @ link
        return result


def _initial(wrist, observed):
    wrist_base = np.linalg.inv(wrist)
    rotation, translation = cv2.calibrateHandEye(
        list(wrist_base[:, :3, :3]),
        list(wrist_base[:, :3, 3]),
        list(observed[:, :3, :3]),
        list(observed[:, :3, 3]),
        method=cv2.CALIB_HAND_EYE_HORAUD,
    )
    camera = np.eye(4)
    camera[:3, :3] = rotation
    camera[:3, 3] = translation.ravel()
    return rigid_transform(camera)


def _fit(chain, observed, center, seed):
    # Camera translation is parameterized in 100 mm units. The residual
    # weights 1 rad like 100 mm at the board. The mount drops out by centering.
    def decode(x):
        camera = seed.copy()
        camera[:3, :3] = cv2.Rodrigues(x[:3])[0] @ seed[:3, :3]
        camera[:3, 3] += x[3:6] * 0.1
        return camera, x[6:]

    def residual(x):
        camera, offsets = decode(x)
        poses = np.linalg.inv(chain.forward(offsets)) @ camera @ observed
        rows = np.column_stack(
            (
                _centers(poses, center) * 1000,
                poses[:, :3, :3].reshape(len(poses), 9) * (100 / np.sqrt(2)),
            )
        )
        return (rows - rows.mean(axis=0)).ravel()

    # Damped Gauss-Newton on ten variables, using the existing NumPy/ROS lock.
    x = np.zeros(6 + len(FREE))
    steps = 1e-6 * np.eye(len(x))
    damping = 1e-4
    for _ in range(50):
        error = residual(x)
        jac = np.column_stack([(residual(x + step) - error) / 1e-6 for step in steps])
        singular = np.linalg.svd(jac, compute_uv=False)
        if singular[-1] < 1e-4 * singular[0] or singular[-1] < 1e-6:
            raise ValueError(
                "Unobservable joint offsets. Vary shoulder, elbow and wrist independently."
            )
        h = jac.T @ jac
        dx = np.linalg.solve(h + damping * np.diag(np.diag(h)), -jac.T @ error)
        if np.linalg.norm(dx) < 1e-8 and damping < 1.0:
            camera, offsets = decode(x)
            return camera, offsets, float(singular[0] / singular[-1])
        proposal = residual(x + dx)
        if proposal @ proposal < error @ error:
            x += dx
            damping = max(1e-10, damping / 3)
        else:
            damping *= 10
    raise ValueError("Joint calibration did not converge. Collect more varied poses.")


def solve(model, samples, center):
    train = [s for s in samples if not s.validation]
    check = [s for s in samples if s.validation]
    if len(train) < MIN_FIT or len(check) < MIN_CHECK:
        raise ValueError(f"Need {MIN_FIT} calibration and {MIN_CHECK} independent check poses.")
    for sample in samples:
        rigid_transform(sample.camera_board)
        for name in ARM:
            model.joints[name].check_position(sample.joints[name])
        model.joints["vertical_move"].check_position(
            sample.joints["vertical_move"], tolerance=LIFT_FEEDBACK_TOLERANCE_M
        )
    if np.ptp([s.joints["vertical_move"] for s in samples]) > 0.002:
        raise ValueError("Lift moved. Restart with a fixed lift height.")
    q = np.array([[s.joints[n] for n in ARM] for s in train])
    spans = np.degrees(np.ptp(q, axis=0))
    weak = [name for name, span in zip(ARM, spans, strict=True) if span < 10]
    if weak:
        raise ValueError("Insufficient travel. Vary " + ", ".join(weak))
    # Compare measured poses, not just schedule labels. Repeated captures of
    # one posture cannot count as independent observations or checks.
    all_q = np.array([[s.joints[n] for n in ARM] for s in samples])
    separation = np.max(np.abs(all_q[:, None] - all_q[None, :]), axis=-1)
    np.fill_diagonal(separation, np.inf)
    if separation.min() < np.radians(1):
        raise ValueError("Repeated measured pose. Use distinct fitting and check poses.")
    chain = Chain(model, train)
    observed = np.stack([s.camera_board for s in train])
    seed = _initial(chain.frames[-1], observed)
    camera, offsets, condition = _fit(chain, observed, center, seed)
    validation = Chain(model, check)
    expected = np.stack([s.camera_board for s in check])

    def score(x, bias):
        wrist = chain.forward(bias)
        mount = _mount(np.linalg.inv(wrist) @ x @ observed, center)
        prediction = np.linalg.inv(x) @ validation.forward(bias) @ mount
        return _errors(expected, prediction, center), mount

    baseline, _ = score(seed, np.zeros(len(FREE)))
    held, mount = score(camera, offsets)
    reasons = []
    if np.max(np.abs(np.degrees(offsets))) > 10:
        reasons.append("Large offset. Check Home and board mounting.")
    if held["center_rms_mm"] > 10 or held["rotation_rms_deg"] > 2 or held["center_max_mm"] > 20:
        reasons.append("Check poses disagree. Inspect mounting and pose coverage.")
    if (
        held["center_rms_mm"] > baseline["center_rms_mm"] + 0.1
        or held["rotation_rms_deg"] > baseline["rotation_rms_deg"] + 0.05
    ):
        reasons.append("Check poses degraded versus the original calibration.")
    report = {
        "status": "rejected" if reasons else "candidate_requires_independent_check",
        "reasons": reasons,
        "lift_position_m": float(np.median([s.joints["vertical_move"] for s in samples])),
        "fit_count": len(train),
        "validation_count": len(check),
        "span_deg": dict(zip(ARM, spans.tolist(), strict=True)),
        "scaled_jacobian_condition": condition,
        "baseline": baseline,
        "joint_fit": held,
    }
    if not reasons:
        report["coupled_candidate"] = {
            "fixed_joints": [ARM[0], ARM[-1]],
            "add_to_urdf_rad": dict(zip(FREE, offsets.tolist(), strict=True)),
            "base_link_from_optical": camera.tolist(),
            "right_Fixed_Jaw_from_board": mount.tolist(),
        }
        report["extrinsic_candidate"] = export_coupled_extrinsic(report)
    return report

"""One Host clock for the camera and raw arm feedback. No control transport."""

import hashlib
from collections import deque
from dataclasses import asdict

import cv2
import numpy as np
import yaml
from alohamini_bridge.mapping import ARM_JOINTS, JointMapper
from calibration_io import sample_path, save_manifest, write_result
from camera_board import load_board

from alohamini.perception.rgbd import Calibration

from .poses import schedule
from .solver import ARM, Sample, export_coupled_extrinsic, solve
from .vision import board_center, measure

CAMERA = "forward_d435i"
FORMAT = "alohamini-joint-hand-eye-v1"
MAX_SKEW = 0.04
DWELL = 0.4
MOTORS = tuple(f"arm_{side}_{joint}" for side in ("left", "right") for joint in ARM_JOINTS)


class Feedback:
    """Buffer monotonic Host arm feedback and enforce standstill across camera exposures."""

    def __init__(self):
        self.metadata = self.session = self.lift = None
        self.history = deque(maxlen=100)

    def add(self, payload, positions):
        """Validate one Host state snapshot and append its timestamped joint positions."""
        timing, safety = payload["_host_timing"], payload["_safety"]
        session = safety["host_session_id"]
        metadata = payload["_robot_metadata"]
        lift = positions["vertical_move"]
        if (
            not session
            or session != timing["clock_id"]
            or not safety["feedback_valid"]
            or not safety["lift_reference_valid"]
            or safety["joint_holds"]
            or safety["fault"]
            or safety["phase"] not in ("ready", "active")
        ):
            raise ValueError("Host feedback unavailable or protected.")
        if self.session is None:
            self.session, self.metadata, self.lift = session, metadata, lift
        if self.session != session or metadata != self.metadata or abs(lift - self.lift) > 0.001:
            raise ValueError("Host, calibration or lift changed. Restart.")
        if (
            abs(payload["x.vel"]) > 0.005
            or abs(payload["y.vel"]) > 0.005
            or abs(payload["theta.vel"]) > 0.5
        ):
            raise ValueError("Base moved. Restart.")
        motors = payload["_motor_feedback"]["motors"]
        right = motors["arm_right_shoulder_pan"]
        start, finish = right["sample_started_s"], right["sample_finished_s"]
        if not 0 <= start <= finish <= safety["sampled_at_monotonic_s"]:
            raise ValueError("Invalid arm feedback timestamp.")
        stamp = (start + finish) / 2
        if self.history and not 0 < stamp - self.history[-1][0] <= 0.1:
            self.history.clear()
        self.history.append((stamp, positions, payload))

    def aligned(self, frame, after):
        """Require continuous standstill before and across a fresh exposure."""
        if frame.host_session_id != self.session:
            raise ValueError("Camera and robot sessions differ.")
        t = frame.capture_monotonic_s
        if t < after + DWELL or not self.history or self.history[-1][0] < t:
            return None
        before = [row for row in self.history if row[0] <= t - DWELL]
        if not before:
            return None
        rows = [row for row in self.history if before[-1][0] <= row[0] <= t + MAX_SKEW]
        stamp, positions, payload = min(rows, key=lambda row: abs(row[0] - t))
        if abs(stamp - t) > MAX_SKEW or not any(row[0] >= t for row in rows):
            return None
        q = np.array([[p[name] for name in ARM] for _, p, _ in rows])
        if np.max(np.ptp(q, axis=0)) > np.radians(0.35):
            return None
        return {
            "host_session_id": self.session,
            "sequence": frame.sequence,
            "capture_monotonic_s": t,
            "capture_unix_ns": frame.capture_unix_ns,
            "encoder_monotonic_s": stamp,
            "ticks": {n: payload["_motor_feedback"]["motors"][n]["position_raw"] for n in MOTORS},
            "lift_axis.height_mm": payload["lift_axis.height_mm"],
            "positions": {n: positions[n] for n in (*ARM, "vertical_move")},
        }


def model_digest(model):
    """Return the SHA-256 digest of the robot collision URDF XML."""
    return hashlib.sha256(
        model.robot_model.description_xml("collision", resolve_meshes=False).encode()
    ).hexdigest()


class Capture:
    """Persist a checksummed joint hand-eye capture directory and its manifest."""

    def __init__(self, root, board, feedback, calibration, model):
        self.root = root
        write_result(root / "board.yaml", board)
        self.manifest = {
            "format": FORMAT,
            "camera_name": CAMERA,
            "camera": asdict(calibration),
            "host_session_id": feedback.session,
            "robot_metadata": feedback.metadata,
            "urdf_sha256": model_digest(model),
            "board_sha256": hashlib.sha256((root / "board.yaml").read_bytes()).hexdigest(),
            "samples": [],
        }
        save_manifest(root, self.manifest)

    def append(self, index, frame, record, rms):
        """Write one pose JPEG and atomically append its verified metadata to the manifest."""
        filename = f"pose_{index:02}.jpg"
        with (self.root / filename).open("xb") as f:
            f.write(frame.jpeg)
        self.manifest["samples"].append(
            {
                **record,
                "index": index,
                "file": filename,
                "sha256": hashlib.sha256(frame.jpeg).hexdigest(),
                "reprojection_rms_px": rms,
            }
        )
        save_manifest(self.root, self.manifest)


def solve_capture(root, model):
    """Verify a saved capture directory and run the coupled joint hand-eye solver."""
    manifest = yaml.safe_load((root / "manifest.yaml").read_text())
    if manifest["format"] != FORMAT or manifest["camera_name"] != CAMERA:
        raise ValueError("Expected a fixed D435i joint calibration capture.")
    metadata = manifest["robot_metadata"]
    digest = model_digest(model)
    if metadata["robot_model"] != model.robot_model.model_id or manifest["urdf_sha256"] != digest:
        raise ValueError("Capture does not match this robot model.")
    board = load_board(sample_path(root, "board.yaml", manifest["board_sha256"]))
    calibration = Calibration.from_dict(manifest["camera"])
    mapper = JointMapper()
    poses = list(schedule())
    samples = []
    last = last_t = -1
    last_seq = 0
    seen = set()
    for row in manifest["samples"]:
        index = row["index"]
        t = row["capture_monotonic_s"]
        if (
            type(index) is not int
            or not last < index < len(poses)
            or row["host_session_id"] != manifest["host_session_id"]
            or type(row["sequence"]) is not int
            or row["sequence"] <= last_seq
            or not last_t < t
            or not abs(row["encoder_monotonic_s"] - t) <= MAX_SKEW
            or row["sha256"] in seen
        ):
            raise ValueError("Repeated, unsynchronized or mismatched sample.")
        last, last_t, last_seq = index, t, row["sequence"]
        seen.add(row["sha256"])
        obs = {
            "_motor_feedback": {
                "version": 1,
                "motors": {name: {"position_raw": row["ticks"][name]} for name in MOTORS},
            },
            "lift_axis.height_mm": row["lift_axis.height_mm"],
        }
        decoded = mapper.observation_to_joint_positions(obs, metadata)
        joints = {n: decoded[n] for n in (*ARM, "vertical_move")}
        if any(not abs(row["positions"][n] - q) < 1e-7 for n, q in joints.items()):
            raise ValueError("Recorded encoder and Home mapping disagree.")
        image = cv2.imread(str(sample_path(root, row["file"], row["sha256"])))
        view, _ = measure(image, board, calibration.color)
        samples.append(Sample(joints, view, poses[index].validation))
    report = {
        "format": FORMAT,
        "robot_model": metadata["robot_model"],
        "urdf_sha256": digest,
        "camera_name": CAMERA,
        "realsense_serial": calibration.serial,
        "host_session_id": manifest["host_session_id"],
        "capture_sha256": hashlib.sha256((root / "manifest.yaml").read_bytes()).hexdigest(),
        **solve(model, samples, board_center(board)),
    }
    if "coupled_candidate" in report:
        report["extrinsic_candidate"] = export_coupled_extrinsic(
            report, realsense_serial=calibration.serial
        )
    return report

"""Verification of bundled model-default camera calibrations and workspace-first fallback."""

from __future__ import annotations

import copy
import math
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from alohamini.agents.backends._cameras import Camera
from alohamini.calibration.camera_extrinsics import (
    load_extrinsic,
    load_extrinsic_document,
    parent_camera_matrix,
    resolve_camera_calibration_pair,
    resolve_extrinsic_path,
)
from alohamini.calibration.camera_info import (
    bundled_camera_calibration_dir,
    camera_info_is_accepted,
    is_default_camera_calibration_dir,
    load_camera_info_document,
    resolve_camera_info_path,
)
from alohamini.model import get_robot_model
from alohamini.navigation.rgb_navigation import Rectifier
from alohamini.simulation.lens import Lens

REPO_ROOT = Path(__file__).resolve().parents[2]
CALIB_SCRIPTS = REPO_ROOT / "ros2/src/alohamini_calibration/scripts"

CAMERA_SPECS = (
    ("forward", "forward_camera_optical", "front_camera", "base_link"),
    ("chest", "chest_camera_optical", "chest_camera", "base_link"),
    ("backward", "backward_camera_optical", "back_camera", "base_link"),
    ("wrist_left", "left_camera_optical", "left_camera", "left_Fixed_Jaw"),
    ("wrist_right", "right_camera_optical", "right_camera", "right_Fixed_Jaw"),
)


def _rpy_to_mat(rpy):
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _urdf_tf(robot, parent: str, child: str) -> np.ndarray:
    root = robot.description_tree("collision")
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain = []
    cur = child
    while cur != parent:
        joint = joints[cur]
        chain.append(joint)
        cur = joint.find("parent").get("link")
    transform = np.eye(4)
    for joint in reversed(chain):
        origin = joint.find("origin")
        xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
        step = np.eye(4)
        step[:3, :3] = _rpy_to_mat(rpy)
        step[:3, 3] = xyz
        transform = transform @ step
    return transform


@pytest.mark.parametrize("model_id", ("alohamini2pro", "alohamini2edu"))
def test_bundled_five_camera_defaults_pass_all_consumers(model_id):
    sys.path.insert(0, str(CALIB_SCRIPTS))
    try:
        validate_intrinsics = runpy.run_path(str(CALIB_SCRIPTS / "calibrate_camera_intrinsics"))[
            "validate_intrinsics"
        ]
    finally:
        sys.path.remove(str(CALIB_SCRIPTS))

    cameras_dir = bundled_camera_calibration_dir(model_id)
    assert cameras_dir is not None and cameras_dir.is_dir()
    assert cameras_dir == REPO_ROOT / "models" / "cameras"
    assert bundled_camera_calibration_dir("alohamini1") is None
    assert bundled_camera_calibration_dir("alohamini2") is None
    robot = get_robot_model(model_id)

    ref_k = None
    ref_d = None
    for cam, optical_frame, mount_link, parent_frame in CAMERA_SPECS:
        raw_path = cameras_dir / "intrinsics" / f"{cam}.yaml"
        rect_path = cameras_dir / "intrinsics" / f"{cam}_rectified.yaml"
        ext_path = cameras_dir / "extrinsics" / f"{cam}.yaml"
        assert raw_path.is_file() and rect_path.is_file() and ext_path.is_file()

        raw = load_camera_info_document(raw_path)
        rect = load_camera_info_document(rect_path)
        assert raw["status"] == "accepted_model_default"
        assert rect["status"] == "accepted_model_default"
        assert camera_info_is_accepted(raw) and camera_info_is_accepted(rect)
        assert raw["camera_name"] == cam and raw["frame_id"] == optical_frame
        assert raw["distortion_model"] == "plumb_bob"

        k_mat = np.asarray(raw["camera_matrix"]["data"], dtype=float).reshape(3, 3)
        d_vec = np.asarray(raw["distortion_coefficients"]["data"], dtype=float)
        assert d_vec.shape == (5,) and d_vec[4] == 0.0
        # All 5 RGB cameras share one unified intrinsic model with measured mean cy.
        assert k_mat[0, 2] == pytest.approx(319.5)
        assert 250.0 < k_mat[1, 2] < 265.0
        if ref_k is None:
            ref_k, ref_d = k_mat, d_vec
        else:
            assert np.array_equal(k_mat, ref_k)
            assert np.array_equal(d_vec, ref_d)

        # Must pass both the intrinsic calibration gate and full-frame simulation Lens gate.
        validate_intrinsics(k_mat, d_vec.reshape(1, 5), (640, 480), "plumb_bob")
        render_k, _ = Lens(
            {
                "resolution": [640, 480],
                "K": k_mat.tolist(),
                "D": d_vec.tolist(),
                "distortion_model": "plumb_bob",
            }
        ).rendering
        assert render_k[0, 0] > 0 and render_k[1, 1] > 0

        # Extrinsics must satisfy both mount-link (ROS/Agent) and parent-frame (VLN) schemas.
        mount, child, xyz, quat = load_extrinsic(ext_path)
        assert mount == mount_link and child == optical_frame
        ext_doc = load_extrinsic_document(ext_path)
        assert model_id in ext_doc["supported_robot_models"]
        t_mount = np.asarray(ext_doc["T_mount_link_from_camera_optical"]["matrix"], dtype=float)
        t_parent = parent_camera_matrix(ext_doc, parent_frame, optical_frame)
        expected_parent = _urdf_tf(robot, parent_frame, mount_link) @ t_mount
        assert np.allclose(t_parent, expected_parent, atol=1e-6)

        # Agent camera wrapper accepts every bundled camera.
        agent_cam = Camera(cam, {"intrinsics": raw_path, "extrinsics": ext_path})
        assert agent_cam.parent == mount_link

        # VLN Rectifier accepts every base_link camera with upright optical orientation.
        if parent_frame == "base_link":
            assert t_parent[2, 1] < -0.5, f"{cam}: optical +Y must point downward in base_link"
            expected_right_y = 1.0 if cam == "backward" else -1.0
            assert np.isclose(t_parent[1, 0], expected_right_y, atol=1e-4)
            rectifier = Rectifier(cameras_dir, cam, model=model_id)
            assert rectifier.K.shape == (3, 3)
            assert np.allclose(rectifier.T, t_parent, atol=1e-6)
            assert rectifier.on_lift is (cam == "chest")


def test_workspace_first_and_bundled_fallback_resolution(tmp_path, monkeypatch):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    ws_cameras = tmp_path / "calibration" / "cameras"
    assert is_default_camera_calibration_dir(ws_cameras)
    assert not is_default_camera_calibration_dir(tmp_path / "custom")

    bundled = bundled_camera_calibration_dir("alohamini2pro")
    assert bundled is not None

    # Empty workspace: explicit fallback disabled -> None; enabled -> bundled defaults.
    assert resolve_camera_info_path(ws_cameras, "forward") is None
    assert resolve_extrinsic_path(ws_cameras, "forward") is None
    assert (
        resolve_camera_info_path(
            ws_cameras, "forward", robot_model="alohamini2pro", fallback_to_default=True
        )
        == bundled / "intrinsics/forward.yaml"
    )
    assert (
        resolve_extrinsic_path(
            ws_cameras, "forward", robot_model="alohamini2pro", fallback_to_default=True
        )
        == bundled / "extrinsics/forward.yaml"
    )
    # Serial-specific D435i never falls back to a bundled USB camera.
    assert (
        resolve_extrinsic_path(
            ws_cameras,
            "forward_d435i",
            serial="262522074228",
            robot_model="alohamini2pro",
            fallback_to_default=True,
        )
        is None
    )

    # Rectifier falls back to bundled defaults ONLY for the default workspace dir.
    rect_from_default = Rectifier(ws_cameras, "forward", model="alohamini2pro")
    assert rect_from_default.source.intrinsics["status"] == "accepted_model_default"
    with pytest.raises(FileNotFoundError):
        Rectifier(tmp_path / "custom", "forward", model="alohamini2pro")

    # Local workspace file ALWAYS overrides bundled defaults (including candidate files).
    local_intr_dir = ws_cameras / "intrinsics"
    local_intr_dir.mkdir(parents=True)
    local_forward_intr = copy.deepcopy(
        load_camera_info_document(bundled / "intrinsics/forward.yaml")
    )
    local_forward_intr["status"] = "accepted_local_override"
    local_forward_intr["camera_matrix"]["data"][0] = 399.0
    local_forward_intr["camera_matrix"]["data"][4] = 399.0
    (local_intr_dir / "forward.yaml").write_text(yaml.safe_dump(local_forward_intr))

    assert (
        resolve_camera_info_path(
            ws_cameras, "forward", robot_model="alohamini2pro", fallback_to_default=True
        )
        == local_intr_dir / "forward.yaml"
    )
    # Incomplete local pair (intrinsics present, extrinsics absent) must fail instead of mixing.
    with pytest.raises(ValueError, match="incomplete local calibration"):
        resolve_camera_calibration_pair(
            ws_cameras, "forward", robot_model="alohamini2pro", fallback_to_default=True
        )
    # Local raw intrinsics must prevent rectified=True from falling back to bundled rectified YAML.
    assert (
        resolve_camera_info_path(
            ws_cameras,
            "forward",
            rectified=True,
            robot_model="alohamini2pro",
            fallback_to_default=True,
        )
        is None
    )
    # Other cameras without local files still cleanly fall back to bundled defaults.
    pair = resolve_camera_calibration_pair(
        ws_cameras, "chest", robot_model="alohamini2pro", fallback_to_default=True
    )
    assert pair == (bundled / "intrinsics/chest.yaml", bundled / "extrinsics/chest.yaml")


def test_camera_resolution_boundary_and_symlink_guards(tmp_path, monkeypatch):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    ws_cameras = tmp_path / "calibration" / "cameras"
    intr_dir = ws_cameras / "intrinsics"
    ext_dir = ws_cameras / "extrinsics"
    intr_dir.mkdir(parents=True)
    ext_dir.mkdir(parents=True)

    # Invalid or missing robot_model must fail fast consistently across all resolvers.
    for fn in (resolve_camera_info_path, resolve_extrinsic_path, resolve_camera_calibration_pair):
        with pytest.raises(ValueError):
            fn(ws_cameras, "forward", robot_model="", fallback_to_default=True)
        with pytest.raises(ValueError):
            fn(ws_cameras, "forward", robot_model="nonexistent_model", fallback_to_default=False)

    # Dangling local symlinks must fail fast rather than silently falling back to bundled defaults.
    (intr_dir / "forward.yaml").symlink_to(intr_dir / "does_not_exist.yaml")
    with pytest.raises(ValueError, match="not a regular file"):
        resolve_camera_info_path(
            ws_cameras, "forward", robot_model="alohamini2pro", fallback_to_default=True
        )
    with pytest.raises(ValueError, match="not a regular file"):
        Rectifier(ws_cameras, "forward", model="alohamini2pro")
    (intr_dir / "forward.yaml").unlink()

    (ext_dir / "forward.yaml").symlink_to(ext_dir / "missing_ext.yaml")
    with pytest.raises(ValueError, match="not a regular file"):
        resolve_extrinsic_path(
            ws_cameras, "forward", robot_model="alohamini2pro", fallback_to_default=True
        )
    (ext_dir / "forward.yaml").unlink()

    # Escaping file symlink must fail fast in both resolver and Rectifier.
    outside = tmp_path / "outside.yaml"
    bundled = bundled_camera_calibration_dir("alohamini2pro")
    outside.write_text((bundled / "intrinsics/forward.yaml").read_text())
    (intr_dir / "forward.yaml").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        Rectifier(ws_cameras, "forward", model="alohamini2pro")
    (intr_dir / "forward.yaml").unlink()

    # Subdirectory symlink escaping calibration_dir must also be blocked.
    outside_dir = tmp_path / "outside_intrinsics"
    outside_dir.mkdir()
    (outside_dir / "forward.yaml").write_text((bundled / "intrinsics/forward.yaml").read_text())
    intr_dir.rmdir()
    intr_dir.symlink_to(outside_dir)
    with pytest.raises(ValueError, match="escapes"):
        resolve_camera_info_path(ws_cameras, "forward")
    intr_dir.unlink()
    intr_dir.mkdir()

    # Local candidate file in default workspace must reject, never bypass to bundled defaults.
    cand = load_camera_info_document(bundled / "intrinsics/forward.yaml")
    cand["status"] = "candidate_intrinsics_requires_review"
    (intr_dir / "forward.yaml").write_text(yaml.safe_dump(cand))
    (ext_dir / "forward.yaml").write_text((bundled / "extrinsics/forward.yaml").read_text())
    with pytest.raises(ValueError, match="expected accepted raw"):
        Rectifier(ws_cameras, "forward", model="alohamini2pro")

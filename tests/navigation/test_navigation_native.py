"""Native session regression tests with synthetic sensors and a memory-only Host."""

import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from alohamini.apps import navigation
from alohamini.navigation.rgb_navigation import Rectifier
from alohamini.navigation.timing import HostTimeline
from alohamini.protocol import HostSnapshot
from alohamini.schema import CommandIdentity

PROFILE = (
    Path(__file__).resolve().parents[2]
    / "models/alohamini2pro/config/navigation/rgb-navigation.json"
)


def observation(sample, request, receive):
    return HostSnapshot(
        {
            "_robot_metadata": {
                "robot_model": "alohamini2pro",
                "cameras": ["forward", "chest"],
                "lift_axis": {"soft_min_mm": 0, "soft_max_mm": 600},
            },
            "_safety": {
                "version": 1,
                "host_session_id": "fixture",
                "control_owner": None,
                "control_epoch": 0,
                "feedback_valid": True,
                "lift_reference_valid": True,
                "command_watchdog_timeout_s": 1.0,
                "phase": "ready",
                "fault": None,
                "joint_holds": {},
                "command": {},
                "watchdog_events": 0,
                "joint_hold_events": 0,
                "sampled_at_monotonic_s": sample + 0.002,
            },
            "_host_timing": {
                "clock_id": "fixture",
                "state_sample_started_monotonic_s": sample,
                "state_sample_finished_monotonic_s": sample + 0.001,
                "camera_capture_monotonic_s": {c: sample - 0.025 for c in ("forward", "chest")},
            },
            "x.vel": 0.0,
            "y.vel": 0.0,
            "theta.vel": 0.0,
            "lift_axis.height_mm": 0.0,
        },
        {},
        request,
        receive,
    )


def test_jitter_changes_age_but_preserves_sampling_interval():
    clock = HostTimeline(0.12)
    first = observation(1.001, 101.0, 101.004)
    second = observation(1.021, 101.020, 101.052)
    second.payload["_safety"]["sampled_at_monotonic_s"] = 1.050
    a = clock.feedback(first, first.received_s)
    b = clock.feedback(second, second.received_s)
    assert b.stamp - a.stamp == pytest.approx(0.020)
    assert clock.camera_stamp(second, "forward") - b.stamp == pytest.approx(-0.0255)
    with pytest.raises(ValueError, match="age bound"):
        clock.feedback(second, 101.2)


def calibration(folder, status="accepted_ground_plane_fixture", *, mounts=None):
    k = [[400.0, 0, 320.0], [0, 400.0, 240.0], [0, 0, 1.0]]
    t = [[0.0, -1.0, 0.0, 0.32], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
    for cam in (mounts or ("forward", "chest")):
        info = dict(
            camera_name=cam,
            status=status,
            frame_id=cam + "_optical",
            image_width=640,
            image_height=480,
            distortion_model="plumb_bob",
            camera_matrix={"data": sum(k, [])},
            rectification_matrix={"data": np.eye(3).flatten().tolist()},
            projection_matrix={"data": sum([r + [0.0] for r in k], [])},
            distortion_coefficients={"data": [0.0] * 5},
        )
        docs = {
            "intrinsics/" + cam: dict(info, image_geometry="raw"),
            "intrinsics/" + cam + "_rectified": dict(
                info,
                image_geometry="rectified",
                rectification={"K_original": k, "K_new": k, "distortion_original": [0.0] * 5},
            ),
            "extrinsics/" + cam: dict(
                camera_name=cam,
                status=status,
                parent_frame="base_link",
                T_base_from_camera_optical=t,
                T_parent_from_camera_optical={"matrix": t},
            ),
        }
        if mounts:
            docs["extrinsics/" + cam]["mount_link"] = mounts[cam]
        for name, value in docs.items():
            p = folder / (name + ".yaml")
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_text(yaml.safe_dump(value))


def test_recalibrated_robot_and_rejected_candidate(tmp_path):
    calibration(tmp_path)
    Rectifier(tmp_path, "forward")
    calibration(tmp_path, "candidate")
    with pytest.raises(ValueError):
        Rectifier(tmp_path, "forward")


def test_import_uses_deployment_review(tmp_path):
    from examples.navigation.import_reviewed_calibration import install

    source = tmp_path / "source"
    calibration(source, status="candidate")
    archive = tmp_path / "pair.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for cam in ("forward", "chest"):
            bundle.write(
                source / f"intrinsics/{cam}.yaml",
                f"intrinsic_review/historical_candidates/{cam}.yaml",
            )
            rect = yaml.safe_load((source / f"intrinsics/{cam}_rectified.yaml").read_text())
            bundle.writestr(
                f"floor_pair/review_config/{cam}.json", json.dumps(rect["rectification"])
            )
            bundle.write(
                source / f"extrinsics/{cam}.yaml", f"floor_pair/{cam}-ground-candidate.yaml"
            )
    reviews = Path(__file__).resolve().parents[2] / "examples/navigation/reviews"
    template = reviews / "ground-plane.example.json"
    target = tmp_path / "installed"
    with pytest.raises(ValueError, match="accepted deployment review"):
        install(archive, target, template)
    assert not target.exists()
    review = tmp_path / "review.json"
    fields = json.loads(template.read_text(encoding="utf-8"))
    fields.update(status="accepted_ground_plane", deployment_scope="unit")
    fields["archive_sha256"] = "0" * 64
    review.write_text(json.dumps(fields))
    with pytest.raises(ValueError, match="digest mismatch"):
        install(archive, target, review)
    assert not target.exists()
    fields["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    review.write_text(json.dumps(fields))
    assert len(install(archive, target, review)) == 6
    from alohamini.calibration.camera_extrinsics import install_reviewed_floor_pair

    assert install is install_reviewed_floor_pair
    for cam in ("forward", "chest"):
        camera = Rectifier(target, cam)
        assert camera.source.extrinsics["status"] == fields["status"]
        assert camera.source.extrinsics["deployment_scope"] == fields["deployment_scope"]


def test_rectifier_supports_accepted_equidistant_intrinsics(tmp_path):
    calibration(tmp_path)
    raw_path = tmp_path / "intrinsics/forward.yaml"
    rect_path = tmp_path / "intrinsics/forward_rectified.yaml"
    raw = yaml.safe_load(raw_path.read_text())
    fisheye_d = [-0.08, 0.02, -0.004, 0.001]
    raw["distortion_model"] = "equidistant"
    raw["distortion_coefficients"] = {"data": fisheye_d}
    raw_path.write_text(yaml.safe_dump(raw))
    rect_path.unlink()

    camera = Rectifier(tmp_path, "forward")
    assert camera.distortion_model == "equidistant"
    jpeg = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    assert camera.decode(jpeg).shape == (480, 640, 3)

    # Wrong coefficient length for equidistant must be rejected.
    raw["distortion_coefficients"] = {"data": [0.0] * 5}
    raw_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="inconsistent"):
        Rectifier(tmp_path, "forward")

    # Unsupported distortion model must be rejected.
    raw["distortion_model"] = "rational_polynomial"
    raw_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="plumb_bob or equidistant"):
        Rectifier(tmp_path, "forward")


def test_standard_accepted_platform_calibration(tmp_path):
    calibration(tmp_path)
    cam = "forward"
    raw = tmp_path / "intrinsics/forward.yaml"
    info = yaml.safe_load(raw.read_text())
    info.pop("image_geometry")
    raw.write_text(yaml.safe_dump(info))
    (tmp_path / "intrinsics/forward_rectified.yaml").unlink()
    path = tmp_path / "extrinsics/forward.yaml"
    doc = yaml.safe_load(path.read_text())
    matrix = doc.pop("T_base_from_camera_optical")
    doc.update(optical_frame=info["frame_id"], status="accepted_hand_eye")
    from alohamini.kinematics.arm import matrix_to_quaternion

    doc["T_parent_from_camera_optical"].update(
        xyz_m=[r[-1] for r in matrix[:3]],
        quaternion_xyzw=matrix_to_quaternion(np.asarray(matrix)[:3, :3]),
    )
    path.write_text(yaml.safe_dump(doc))
    camera = Rectifier(tmp_path, cam)
    np.testing.assert_allclose(camera.T, matrix)
    assert camera.source.matches(camera.K, camera.T, (480, 640))
    path.write_text(yaml.safe_dump({k: v for k, v in doc.items() if k != "optical_frame"}))
    with pytest.raises(ValueError, match="Expected calibration"):
        Rectifier(tmp_path, cam)
    for changed in (
        dict(parent_frame="gripper"),
        dict(optical_frame="chest_optical"),
        dict(T_base_from_camera_optical=np.eye(4).tolist()),
        dict(
            T_parent_from_camera_optical={**doc["T_parent_from_camera_optical"], "xyz_m": [0, 0, 0]}
        ),
    ):
        path.write_text(yaml.safe_dump({**doc, **changed}))
        with pytest.raises(ValueError):
            Rectifier(tmp_path, cam)


def mock_inputs(
    tmp_path, monkeypatch, mode, *, model="alohamini2pro", waypoint="forward", mounts=None
):
    live = mode != "observe"
    from alohamini.navigation import native, perception
    from alohamini.navigation.state import Pose

    calibration(tmp_path / "cal", mounts=mounts)
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    image = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    depth = np.ones((480, 640), "<f4")
    monkeypatch.setattr(perception, "rectified_depth", lambda url, camera, bgr: depth)
    monkeypatch.setattr(
        perception.Perception, "_predict", lambda self, jpeg: (Pose(0.5, 0.0, 0.0),) * 10
    )
    sent = []
    clock_origin = time.monotonic()

    class FakeHost:
        client_id = "fixture-client"
        ack = {}
        last_send = 0.0

        def __init__(self, *a, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def connect_control(self):
            assert live
            if mode == "staged":
                (tmp_path / "connected").touch()

        def read(self, include_images=False):
            time.sleep(0.012)
            now = time.monotonic()
            host_now = 10.0 + (now - clock_origin)
            s = observation(host_now - 0.003, now - 0.002, now)
            s.payload["_robot_metadata"].update(robot_model=model, cameras=[waypoint, "chest"])
            s.payload["_host_timing"]["camera_capture_monotonic_s"][waypoint] = s.payload[
                "_host_timing"
            ]["camera_capture_monotonic_s"]["forward"]
            s.payload["_safety"]["command"] = self.ack
            if self.ack:
                released = mode == "staged" and now - self.last_send >= 0.35
                s.payload["_safety"]["control_owner"] = None if released else self.client_id
            if include_images:
                s.images = {waypoint: image}
                if mode == "waypoint_lost" and any(cmd["x.vel"] > 0 for cmd in sent):
                    s.images.clear()
                if mode != "camera_lost" or not any(cmd["x.vel"] > 0 for cmd in sent):
                    s.images["chest"] = image
            return s

        def send_command(self, targets, *, based_on):
            assert live
            identity = CommandIdentity(self.client_id, len(sent) + 1, "fixture", 0)
            self.ack = asdict(identity)
            self.last_send = time.monotonic()
            sent.append(targets)
            if mode == "staged" and targets["x.vel"] > 0:
                (tmp_path / "moving").touch()
            return identity

    monkeypatch.setattr(native, "HostClient", FakeHost)
    return sent


def test_simulated_host_clock_on_fresh_runner(tmp_path, monkeypatch):
    from alohamini.navigation import native

    monkeypatch.setattr(time, "monotonic", lambda: 3.0)
    mock_inputs(tmp_path, monkeypatch, "observe")
    with native.HostClient("localhost") as host:
        snapshot = host.read()
    assert HostTimeline(0.12).feedback(snapshot, 3.0) is not None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux terminal input")
@pytest.mark.parametrize("mode", ["observe", "drive", "camera_lost"])
def test_native_navigation_session(tmp_path, monkeypatch, mode):
    from alohamini.navigation import native

    live = mode != "observe"
    sent = mock_inputs(tmp_path, monkeypatch, mode)
    output = tmp_path / "trial"
    states = []

    def state(value):
        states.append(value)

    def stopping():
        return (
            (mode == "drive" and any(s["x.vel"] > 0 for s in sent))
            if live
            else "observing" in states
        )

    args = navigation.parser().parse_args(
        [
            "run",
            "--instruction",
            "go",
            "--host",
            "localhost",
            "--config",
            str(PROFILE),
            "--calibration",
            str(tmp_path / "cal"),
            "--external-services",
            "--startup-timeout",
            "5",
        ]
        + ([] if live else ["--dry-run"])
    )
    args.color = None
    output.mkdir()
    rd, wr = os.pipe()
    with os.fdopen(rd) as input_stream, os.fdopen(wr, "w") as writer:
        monkeypatch.setattr(native.sys, "stdin", input_stream)
        writer.write("GO\n")
        writer.flush()
        deadline = time.monotonic() + 8

        def stop():
            if time.monotonic() > deadline:
                pytest.fail("session did not make progress")
            return stopping()

        if mode == "camera_lost":
            with pytest.raises(ValueError, match="camera or measured map expired"):
                native.run(args, output, stop, state)
        else:
            native.run(args, output, stop, state)
    if live:
        assert states == ["awaiting_GO", "enabled"]
        assert any(s["x.vel"] > 0 for s in sent)
        assert set(sent[-1].values()) == {0.0}
    else:
        assert states == ["observing"] and not sent
    assert list(output.glob("forward-*.jpg"))
    rows = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert {"control", "grid", "reference"} <= {r["event"] for r in rows}
    if live:
        assert rows[-1]["event"] == "shutdown" and rows[-1]["standstill"]
        assert rows[-1]["host_ack"] == asdict(
            CommandIdentity("fixture-client", len(sent), "fixture", 0)
        )


def test_status_estop_and_replay(tmp_path, monkeypatch, capsys):
    from alohamini.datasets.experience.storage import RunLock, atomic_json

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    active = tmp_path / "logs/navigation/active.json"
    record = {"session": "one", "directory": str(tmp_path), "state": "enabled"}
    atomic_json(active, record)
    with RunLock(active.with_suffix(".lock")):
        assert navigation.main(["estop"]) == 0
        assert (tmp_path / "stop.request").is_file()
    assert navigation.main(["status"]) == 0
    assert '"interrupted"' in capsys.readouterr().out
    assert navigation.main(["estop"]) == 1
    (tmp_path / "events.jsonl").write_text(
        '{"event":"control"}\n{"event":"shutdown","standstill":true}\n'
    )
    assert navigation.main(["replay", str(tmp_path), "--events", "shutdown"]) == 0
    assert json.loads(capsys.readouterr().out)["standstill"] is True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux staged session")
def test_staged_navigation_across_terminals(tmp_path, monkeypatch):
    from alohamini.navigation import staged

    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            [str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")]
        ),
    )
    cli = [sys.executable, "-m", "alohamini.apps.navigation"]
    active = tmp_path / "logs/navigation/active.json"
    original_popen = subprocess.Popen

    # Only replace the detached worker's sensor and model inputs. The CLI, session lock,
    # socket, operator terminals, real controller and stop acknowledgement run normally.
    def simulated_worker(command, **kwargs):
        assert command[1:3] == ["-m", "alohamini.navigation.staged"]
        bootstrap = (
            "import os, runpy; from pathlib import Path; from pytest import MonkeyPatch; "
            "from tests.navigation.test_navigation_native import mock_inputs; "
            "mock_inputs(Path(os.environ['ALOHAMINI_WORKSPACE']), MonkeyPatch(), 'staged', "
            "waypoint='forward_left', "
            "mounts={'forward_left':'base_link','chest':'vertical_link'}); "
            "runpy.run_module('alohamini.navigation.staged',run_name='__main__')"
        )
        return original_popen([command[0], "-c", bootstrap, *command[3:]], **kwargs)

    def invoke(*args, check=True):
        return subprocess.run(
            [*cli, *args], capture_output=True, text=True, timeout=15, check=check
        )

    def wait_for(check):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if check():
                return
            time.sleep(0.025)
        pytest.fail(f"Navigation transition timed out: {active.read_text()}")

    with monkeypatch.context() as patch:
        patch.setattr(staged.subprocess, "Popen", simulated_worker)
        assert (
            navigation.main(
                [
                    "start",
                    "--host",
                    "localhost",
                    "--instruction",
                    "go",
                    "--waypoint-camera",
                    "forward_left",
                    "--obstacle-cameras",
                    "forward_left",
                    "chest",
                    "--calibration",
                    str(tmp_path / "cal"),
                    "--external-services",
                ]
            )
            == 0
        )
    folder = Path(json.loads(active.read_text())["directory"])
    try:
        assert json.loads((folder / "config.json").read_text())["cameras"] == {
            "waypoint": "forward_left", "obstacle_grid": ["forward_left", "chest"]
        }
        assert "preflight_passed" in invoke("preflight").stdout
        assert not (tmp_path / "connected").exists()
        assert (
            invoke(
                "start",
                "--host",
                "localhost",
                "--instruction",
                "go",
                "--external-services",
                check=False,
            ).returncode
            != 0
        )
        for disconnect in (True, False):
            (tmp_path / "moving").unlink(missing_ok=True)
            with original_popen(
                [*cli, "drive"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ) as driver:
                try:
                    wait_for(lambda: json.loads(active.read_text())["state"] == "awaiting_GO")
                    assert not (tmp_path / "moving").exists()
                    assert invoke("preflight", check=False).returncode != 0
                    driver.stdin.write("GO\n")
                    driver.stdin.flush()
                    wait_for(lambda: (tmp_path / "moving").is_file())
                    if disconnect:
                        driver.kill()
                        driver.wait(timeout=5)
                        wait_for(lambda: json.loads(active.read_text())["state"] == "ready")
                    else:
                        invoke("stop")
                        assert driver.wait(timeout=5) == 0
                finally:
                    if driver.poll() is None:
                        driver.kill()
        assert json.loads(invoke("status").stdout)["state"] == "ended"
        assert invoke("stop").returncode == 0
        assert invoke("drive", check=False).returncode != 0
        results = list(folder.glob("drive-*/events.jsonl"))
        assert len(results) == 2
        for events in results:
            last = json.loads(events.read_text().splitlines()[-1])
            assert last["event"] == "shutdown" and last["standstill"] and last["host_ack"]
            assert last["control_released"] is True
    finally:
        (folder / "stop.request").touch()

@pytest.mark.parametrize("model", ["alohamini2", "alohamini2pro", "alohamini2edu"])
@pytest.mark.parametrize("follow", [False, True])
def test_host_chassis_and_camera_roles(tmp_path, model, follow):
    from alohamini.navigation.configuration import check_host, required_cameras, resolve
    from alohamini.navigation.output import actuator_enabled

    source = tmp_path / "vln.yaml"
    source.write_text(
        "cameras:\n  waypoint: forward_left\n  obstacle_grid: [forward_left, chest]\n"
    )
    config = resolve(source, model, follow)
    assert config["robot_model"] == model
    assert required_cameras(config["cameras"]) == ("forward_left", "chest")
    assert actuator_enabled(False, True, "measured_metric", source, config, model)
    snapshot = observation(1.0, 2.0, 2.01)
    snapshot.payload["_robot_metadata"].update(robot_model=model, cameras=["chest"])
    with pytest.raises(ValueError, match="missing.*forward_left"):
        check_host(snapshot, config)
    snapshot.payload["_robot_metadata"]["cameras"].append("forward_left")
    check_host(snapshot, config)
    if model == "alohamini2edu":
        assert config["limits"]["brake_m_s2"] == 0.20
        config["footprint_m"] = resolve(None, "alohamini2pro", follow)["footprint_m"]
        with pytest.raises(ValueError, match="footprint"):
            actuator_enabled(False, True, "measured_metric", source, config, model)


def test_moved_camera_uses_calibrated_mount(tmp_path):
    calibration(tmp_path)
    assert Rectifier(tmp_path, "chest").on_lift
    calibration(tmp_path, mounts={"chest": "base_link", "forward_left": "vertical_link"})
    assert not Rectifier(tmp_path, "chest").on_lift
    assert Rectifier(tmp_path, "forward_left").on_lift
    calibration(tmp_path, mounts={"chest": "missing_link"})
    with pytest.raises(ValueError, match="mount"):
        Rectifier(tmp_path, "chest")


def test_dedicated_waypoint_loss_stops_native_base(tmp_path, monkeypatch):
    from alohamini.navigation import native
    from alohamini.navigation.configuration import from_host

    sent = mock_inputs(
        tmp_path,
        monkeypatch,
        "waypoint_lost",
        model="alohamini2edu",
        waypoint="forward_left",
        mounts={"forward_left": "base_link", "chest": "base_link"},
    )
    source = tmp_path / "vln.yaml"
    source.write_text("cameras: {waypoint: forward_left, obstacle_grid: [chest]}\n")
    cfg = from_host("localhost", source, False, client_factory=native.HostClient)
    source = tmp_path / "resolved.json"
    source.write_text(json.dumps(cfg))
    args = navigation.parser().parse_args(
        [
            "run",
            "--host",
            "localhost",
            "--instruction",
            "go",
            "--config",
            str(source),
            "--calibration",
            str(tmp_path / "cal"),
            "--startup-timeout",
            "5",
        ]
    )
    args.color = None
    directory = tmp_path / "run"
    directory.mkdir()
    with pytest.raises(ValueError, match="camera or measured map expired"):
        native.run(args, directory, lambda: False, lambda state: None, approval=lambda: True)
    assert any(c["x.vel"] > 0 for c in sent)
    assert set(sent[-1].values()) == {0.0}
    rows = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    for event, name in (("reference", "forward_left"), ("grid", "chest")):
        matches = [r for r in rows if r["event"] == event]
        assert matches and all(
            r["camera"] == name and (directory / r["image"]).is_file() for r in matches
        )

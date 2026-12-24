# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Rerun live visualization, migrated from LeRobot's rerun_visualization.py."""

import logging
import numbers
import os
import socket
import subprocess
import threading
import time
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import numpy as np

from alohamini._validation import finite_number
from alohamini.apps.preview_config import preview_config_path, read_vulkan_driver
from alohamini.protocol import HostSnapshot, parse_camera_message

# Wire/view names and depth-unit inference retained from the source constants/config.
OBS_STR = "observation"
OBS_PREFIX = OBS_STR + "."
ACTION = "action"
ACTION_PREFIX = ACTION + "."
DEPTH_METER_UNIT = "m"
DEPTH_MILLIMETER_UNIT = "mm"
_VIEWER_START_TIMEOUT_S = 5.0
_VIEWER_STOP_TIMEOUT_S = 1.0
_viewer_process: subprocess.Popen | None = None


def _viewer_executable() -> str:
    executable = os.environ.get("RERUN_CLI_PATH")
    if not executable:
        package = files("rerun_cli")
        bundle = package.joinpath("Rerun.app", "Contents", "MacOS", "Rerun")
        if bundle.is_file():
            return str(bundle)
        executable = str(package.joinpath("rerun"))
    if os.name == "nt" and not executable.endswith(".exe"):
        executable += ".exe"
    if not Path(executable).is_file():
        raise FileNotFoundError(f"Rerun viewer executable not found: {executable}")
    return executable


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reservation:
        reservation.bind(("127.0.0.1", 0))
        return reservation.getsockname()[1]


def _wait_for_viewer(process: subprocess.Popen, port: int) -> None:
    deadline = time.monotonic() + _VIEWER_START_TIMEOUT_S
    while True:
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"Rerun viewer failed to start (exit code {code})")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for Rerun viewer to start on 127.0.0.1:{port}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=min(0.1, remaining)):
                code = process.poll()
                if code is not None:
                    raise RuntimeError(f"Rerun viewer failed to start (exit code {code})")
                return
        except OSError:
            time.sleep(min(0.02, remaining))


def _viewer_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["RERUN_APP_ONLY"] = "true"
    environment.setdefault("RUST_LOG", "warn")
    # GPU preferences belong to this workstation and to the Viewer child only.
    # Honor explicit Vulkan loader settings for diagnostics and custom launchers.
    if {"VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES"} & environment.keys():
        return environment
    driver = read_vulkan_driver(preview_config_path())
    if driver is not None:
        environment["VK_DRIVER_FILES"] = str(driver)
        environment.setdefault("WGPU_BACKEND", "vulkan")
    return environment


def _start_local_viewer(memory_limit: str) -> str:
    global _viewer_process
    executable = _viewer_executable()
    port = _unused_local_port()
    # Launch the native binary directly: the rerun_cli Python entry point creates
    # another child, which would survive termination of its wrapper process.
    _viewer_process = subprocess.Popen(
        [
            executable,
            "--bind=127.0.0.1",
            f"--port={port}",
            f"--memory-limit={memory_limit}",
            "--server-memory-limit=0B",
            "--expect-data-soon",
        ],
        stdin=subprocess.DEVNULL,
        env=_viewer_environment(),
        start_new_session=True,
    )
    _wait_for_viewer(_viewer_process, port)
    return f"rerun+http://127.0.0.1:{port}/proxy"


def _stop_owned_viewer() -> None:
    global _viewer_process
    process = _viewer_process
    if process is None:
        return
    if process.poll() is None:
        try:
            process.terminate()
        except ProcessLookupError:
            pass  # The viewer may have exited between poll and terminate.
    try:
        process.wait(timeout=_VIEWER_STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        process.wait(timeout=_VIEWER_STOP_TIMEOUT_S)
    _viewer_process = None


def infer_depth_unit(dtype: np.dtype | type) -> str:
    """Floating-point depth is in metres; integer depth is in millimetres."""
    return (
        DEPTH_METER_UNIT if np.issubdtype(np.dtype(dtype), np.floating) else DEPTH_MILLIMETER_UNIT
    )


def _is_scalar(x):
    return isinstance(x, (float | numbers.Real | np.integer | np.floating)) or (
        isinstance(x, np.ndarray) and x.ndim == 0
    )


def init_rerun(
    session_name: str = "alohamini_teleop", ip: str | None = None, port: int | None = None
) -> None:
    """
    Initializes the Rerun SDK for visualizing the control loop.

    Args:
        session_name: Name of the Rerun session.
        ip: Optional IP for connecting to a Rerun server.
        port: Optional port for connecting to a Rerun server.
    """

    import rerun as rr

    if _viewer_process is not None:
        shutdown_rerun()
    log_rerun_data.blueprint = None  # Reset blueprint cache for new session
    log_rerun_data.paths = (set(), set(), set())

    batch_size = os.getenv("RERUN_FLUSH_NUM_BYTES", "8000")
    os.environ["RERUN_FLUSH_NUM_BYTES"] = batch_size
    try:
        rr.init(session_name)
        if ip and port:
            url = f"rerun+http://{ip}:{port}/proxy"
        else:
            # Queue the active layout with the opening messages so a layout
            # saved by an earlier session is replaced before new frames arrive.
            rr.send_blueprint(_build_blueprint(set(), set(), set()))
            memory_limit = os.getenv("ALOHAMINI_RERUN_MEMORY_LIMIT", "10%")
            url = _start_local_viewer(memory_limit)
        rr.connect_grpc(url=url)
    except BaseException as exc:
        try:
            shutdown_rerun(type(exc), exc, exc.__traceback__)
        except BaseException as cleanup:
            logging.warning(
                "Cleanup after Rerun initialization failure did not complete: %s", cleanup
            )
        raise


def shutdown_rerun(_exc_type=None, exc=None, _traceback=None) -> bool:
    """Disconnect the SDK and reap only the viewer launched by this application."""
    failures = []
    try:
        import rerun as rr

        rr.rerun_shutdown()
    except BaseException as error:
        failures.append(("Rerun SDK", error))
    try:
        _stop_owned_viewer()
    except BaseException as error:
        failures.append(("Rerun viewer process", error))
    if failures:
        if exc is not None and all(isinstance(error, Exception) for _, error in failures):
            for label, error in failures:
                logging.warning("%s cleanup failed: %s", label, error)
        else:
            failure = next(
                (error for _, error in failures if not isinstance(error, Exception)),
                failures[0][1],
            )
            for label, error in failures:
                if error is not failure:
                    if hasattr(failure, "add_note"):
                        failure.add_note(f"{label} cleanup failed: {error}")
                    else:
                        logging.warning("%s cleanup failed: %s", label, error)
            raise failure
    return False


def _build_blueprint(observation_paths: set[str], action_paths: set[str], image_paths: set[str]):
    """Lay out camera images, observation and action scalars in separate views.

    Camera images, observation and action scalars are arranged in a grid.
    """

    import rerun.blueprint as rrb

    views = [rrb.Spatial2DView(origin=path, name=path) for path in sorted(image_paths)]

    if observation_paths:
        views.append(rrb.TimeSeriesView(name="observation", contents=sorted(observation_paths)))
    if action_paths:
        views.append(rrb.TimeSeriesView(name="action", contents=sorted(action_paths)))

    return rrb.Blueprint(rrb.Grid(*views), auto_layout=False, auto_views=False)


def _ensure_blueprint(
    observation_paths: set[str], action_paths: set[str], image_paths: set[str]
) -> None:
    """Retain existing views and add cameras that arrive after the first state."""
    previous = getattr(log_rerun_data, "paths", (set(), set(), set()))
    paths = tuple(
        old | new
        for old, new in zip(previous, (observation_paths, action_paths, image_paths), strict=True)
    )
    if paths == previous:
        return

    import rerun as rr

    blueprint = _build_blueprint(*paths)
    log_rerun_data.blueprint = blueprint
    log_rerun_data.paths = paths
    rr.send_blueprint(blueprint)


def log_rerun_data(
    observation: dict | None = None,
    action: dict | None = None,
    compress_images: bool = False,
) -> None:
    """
    Logs observation and action data to Rerun for real-time visualization.

    Send the observation and action dictionaries to the Rerun viewer:
    - Scalars values (floats, ints) are logged as `rr.Scalars`.
    - 3D NumPy arrays that resemble images (e.g., with 1, 3, or 4 channels first) are transposed
      from CHW to HWC format, optionally compressed to JPEG and logged as images.
    - 1D NumPy arrays are logged as a single `rr.Scalars` batch under one entity path, so that every
      dimension shares the same view instead of being split across one view per element.
    - Multi-dimensional **action** arrays are flattened and logged as a single `rr.Scalars` batch.

    Keys are automatically namespaced with "observation." or "action." if not already present.

    Observation/action scalars have separate time-series views and each image its own spatial view.
    Later camera arrivals extend the layout without removing existing views.

    Args:
        observation: An optional dictionary containing observation data to log.
        action: An optional dictionary containing action data to log.
        compress_images: Compress images to trade CPU/quality for bandwidth and memory.
    """

    import rerun as rr

    observation_paths: set[str] = set()
    action_paths: set[str] = set()
    image_paths: set[str] = set()

    if observation:
        for k, v in observation.items():
            if v is None:
                continue
            key = k if str(k).startswith(OBS_PREFIX) else f"{OBS_STR}.{k}"

            if _is_scalar(v):
                rr.log(key, rr.Scalars(float(v)))
                observation_paths.add(key)
            elif isinstance(v, np.ndarray):
                arr = v
                # Convert CHW -> HWC when needed
                if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                    arr = np.transpose(arr, (1, 2, 0))
                if arr.ndim == 1:
                    rr.log(key, rr.Scalars(arr.astype(float)))
                    observation_paths.add(key)
                else:
                    if arr.shape[-1] == 1:
                        # At record time, the depth unit is inferred from the frame type.
                        depth_unit = infer_depth_unit(arr.dtype)
                        img_entity = rr.DepthImage(
                            arr,
                            meter=1000.0 if depth_unit == DEPTH_MILLIMETER_UNIT else 1.0,
                            colormap=rr.components.Colormap.Viridis,
                        )
                    else:
                        img_entity = rr.Image(arr).compress() if compress_images else rr.Image(arr)
                    rr.log(key, entity=img_entity)
                    image_paths.add(key)

    if action:
        for k, v in action.items():
            if v is None:
                continue
            key = k if str(k).startswith(ACTION_PREFIX) else f"{ACTION}.{k}"

            if _is_scalar(v):
                rr.log(key, rr.Scalars(float(v)))
                action_paths.add(key)
            elif isinstance(v, np.ndarray):
                # Flatten any (incl. higher-dimensional) array into a single batched Scalars
                rr.log(key, rr.Scalars(v.reshape(-1).astype(float)))
                action_paths.add(key)

    _ensure_blueprint(observation_paths, action_paths, image_paths)


def _log_camera_jpegs(images: dict[str, bytes]) -> None:
    """Replace each live camera's image with its latest standard 5557 JPEG.

    Legacy 5556 snapshot JPEGs have different channel semantics and continue
    through log_snapshot. The Viewer decodes the JPEG, while static logging
    replaces the previous image instead of appending it to a timeline.
    """
    import rerun as rr

    image_paths = set()
    for name, jpeg in images.items():
        key = f"{OBS_PREFIX}{name}"
        rr.log(key, rr.EncodedImage(contents=jpeg, media_type="image/jpeg"), static=True)
        image_paths.add(key)
    _ensure_blueprint(set(), set(), image_paths)


def _decode_images(images: dict) -> dict:
    import cv2

    observation = {}
    for name, jpeg in images.items():
        # Deployed 5556 JPEGs decode directly to RGB; no second channel swap.
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            observation[name] = frame
    return observation


def log_snapshot(snapshot: HostSnapshot | None, action: dict) -> None:
    """Display Host state and JPEG frames without synthesizing images."""
    observation = {}
    if snapshot is not None:
        observation.update({k: v for k, v in snapshot.payload.items() if not k.startswith("_")})
        if snapshot.images:
            observation.update(_decode_images(snapshot.images))
    log_rerun_data(observation, action)


class TeleopPreview:
    """Latest-only viewer worker; the camera subscriber never supplies control state.

    Images are displayed independently, not paired into recording samples. The
    socket and Rerun submissions stay in this worker; submit only replaces one
    pending state/action pair, so a slow viewer cannot accumulate old commands.
    """

    def __init__(self, host: str | None, robot_model: str, *, fps: float):
        finite_number(fps, "preview fps")
        if not 0 < fps <= 50:
            raise ValueError("Preview fps must be in (0, 50]")
        self._host, self._model = host, robot_model
        self._interval = 1.0 / fps
        self._lock = threading.Lock()
        self._pending = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="teleop-preview", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        self._thread.join(timeout=1.0)
        if self._thread.is_alive():
            logging.warning(
                "Teleop preview did not exit in time; control transmission has stopped."
            )

    def submit(self, snapshot: HostSnapshot | None, action: dict) -> None:
        with self._lock:
            self._pending = (snapshot, dict(action))

    def _run(self):
        context = socket = None
        report_time = -float("inf")
        sequences = {}
        session = None
        try:
            if self._host is not None:
                import zmq

                context = zmq.Context()
                socket = context.socket(zmq.SUB)
                socket.setsockopt(zmq.LINGER, 0)
                socket.setsockopt(zmq.MAXMSGSIZE, 8 * 1024 * 1024)
                socket.setsockopt(zmq.RCVHWM, 32)
                socket.setsockopt(zmq.SUBSCRIBE, b"camera/")
                socket.connect(f"tcp://{self._host}:5557")
            while not self._stop.is_set():
                started = time.monotonic()
                with self._lock:
                    pending, self._pending = self._pending, None
                if pending is not None:
                    snapshot, action = pending
                    if snapshot is not None and snapshot.robot_model != self._model:
                        raise ValueError("Preview robot_model does not match control state")
                    # Recorded 5556 JPEGs belong to the dataset. Online preview
                    # uses standard 5557 JPEGs, without decoding the legacy copy
                    # or changing the snapshot retained by the recorder.
                    state = (
                        replace(snapshot, images={})
                        if socket is not None and snapshot is not None and snapshot.images
                        else snapshot
                    )
                    log_snapshot(state, action)
                    if socket is not None and snapshot is not None:
                        expected_session = snapshot.payload["_safety"]["host_session_id"]
                        if session != expected_session:
                            session = expected_session
                            sequences.clear()
                        names = snapshot.payload["_robot_metadata"].get("cameras", ())
                        latest = {}
                        # Bounded draining retains only each camera's newest frame.
                        for _ in range(32):
                            try:
                                parts = socket.recv_multipart(flags=zmq.NOBLOCK)
                            except zmq.Again:
                                break
                            try:
                                frame = parse_camera_message(parts)
                            except ValueError as exc:
                                if started - report_time >= 5.0:
                                    logging.warning("Ignoring invalid preview image: %s", exc)
                                    report_time = started
                                continue
                            if (
                                frame.host_session_id != session
                                or frame.camera_name not in names
                                or frame.sequence <= sequences.get(frame.camera_name, 0)
                                or snapshot.payload.get("_host_timing", {}).get(
                                    "state_sample_monotonic_s", frame.capture_monotonic_s
                                )
                                - frame.capture_monotonic_s
                                > 0.5
                            ):
                                continue
                            sequences[frame.camera_name] = frame.sequence
                            latest[frame.camera_name] = frame.jpeg
                        if latest and not self._stop.is_set():
                            _log_camera_jpegs(latest)
                self._stop.wait(max(0, self._interval - (time.monotonic() - started)))
        except Exception:
            logging.exception("Teleop preview stopped; control connection is unaffected.")
        finally:
            if socket is not None:
                socket.close(linger=0)
            if context is not None:
                context.term()

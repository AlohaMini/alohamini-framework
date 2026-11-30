"""Check RViz shutdown without hardware (requires an X display and python-xlib)."""

import argparse
import json
import os
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from Xlib import X, display, error, protocol


@contextmanager
def replay(bag, output):
    if bag is None:
        yield
        return
    # Replay only observations, never commands, initial poses or action goals.
    topics = [
        "/tf", "/tf_static", "/map", "/scan_filtered", "/odom", "/plan", "/local_plan",
        "/global_costmap/costmap", "/local_costmap/costmap", "/alohamini/robot_description",
        "/alohamini/cameras/forward_left/image_raw/compressed",
    ]
    with (output / "replay.log").open("w") as stream:
        player = subprocess.Popen(
            ["ros2", "bag", "play", str(bag), "--loop", "--clock", "50",
             "--disable-keyboard-controls", "--topics", *topics],
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            time.sleep(1)
            assert player.poll() is None, (output / "replay.log").read_text()
            yield
            assert player.poll() is None, (output / "replay.log").read_text()
        finally:
            if player.poll() is None:
                player.send_signal(signal.SIGINT)
                try:
                    player.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(player.pid, signal.SIGKILL)
                    player.wait()


def close_window(pid):
    connection = display.Display()
    try:
        atom = connection.intern_atom("_NET_WM_PID")
        delete = connection.intern_atom("WM_DELETE_WINDOW")
        windows = list(connection.screen().root.query_tree().children)
        while windows:
            window = windows.pop()
            try:
                # Desktop window managers can reparent client windows; Xvfb
                # without a window manager usually leaves them at the root.
                windows.extend(window.query_tree().children)
                value = window.get_full_property(atom, X.AnyPropertyType)
                visible = window.get_attributes().map_state == X.IsViewable
                protocols = window.get_wm_protocols() or []
            except error.BadWindow:
                continue
            if (
                value is not None
                and int(value.value[0]) == pid
                and visible
                and delete in protocols
            ):
                window.send_event(
                    protocol.event.ClientMessage(
                        window=window,
                        client_type=connection.intern_atom("WM_PROTOCOLS"),
                        data=(32, [delete, X.CurrentTime, 0, 0, 0]),
                    ),
                    event_mask=0,
                )
                connection.sync()
                return
        raise AssertionError(f"RViz window not found for PID {pid}")
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--bag", type=Path, help="Replay measured observations during shutdown checks")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    if args.bag is not None and not (args.bag / "metadata.yaml").is_file():
        parser.error("bag must be a rosbag directory with metadata.yaml")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    with replay(args.bag, output):
        check_shutdown(args, output)


def check_shutdown(args, output):
    executable = Path(get_package_prefix("alohamini_rviz")) / "lib/alohamini_rviz/rviz"
    plugin = (Path(get_package_prefix("nav2_rviz_plugins")) / "lib/libnav2_rviz_plugins.so").resolve()
    image_plugin = (Path(get_package_prefix("alohamini_rviz")) / "lib/libalohamini_rviz.so").resolve()
    config = Path(get_package_share_directory("alohamini_navigation")) / "config/navigation.rviz"
    assert not str(plugin).startswith("/opt/ros/"), (
        "Source the workspace containing the patched plugin"
    )
    results = []
    for method in ("SIGINT", "SIGTERM", "window_close"):
        for iteration in range(args.repetitions):
            log = output / f"{method}-{iteration}.log"
            with log.open("w") as stream:
                process = subprocess.Popen(
                    [str(executable), "-d", str(config), "--ros-args", "-p",
                     f"use_sim_time:={str(args.bag is not None).lower()}"],
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
                try:
                    deadline = time.monotonic() + 15
                    while time.monotonic() < deadline:
                        assert process.poll() is None, log.read_text()
                        loaded = Path(f"/proc/{process.pid}/maps").read_text()
                        if str(plugin) in loaded and str(image_plugin) in loaded:
                            break
                        time.sleep(0.1)
                    else:
                        raise AssertionError("RViz did not load the patched plugin")
                    time.sleep(2)
                    start = time.monotonic()
                    if method == "window_close":
                        close_window(process.pid)
                    else:
                        process.send_signal(getattr(signal, method))
                    code = process.wait(timeout=5)
                    results.append(
                        {
                            "method": method,
                            "iteration": iteration,
                            "returncode": code,
                            "seconds": time.monotonic() - start,
                        }
                    )
                    (output / "result.json").write_text(json.dumps(results, indent=2) + "\n")
                    assert code == 0, log.read_text()
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

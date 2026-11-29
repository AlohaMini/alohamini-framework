"""Bounded LightNav and depth workers; the control thread owns the controller."""

import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .configuration import required_cameras
from .lightnav import exchange, request_prediction
from .local_grid import RollingLocalGrid
from .output import StopDebounce
from .rgb_navigation import HSVContact, Rectifier, TargetMemory
from .state import Arrival, Pose, Reference


class Perception:
    def __init__(self, config, calibration, color, instruction, lightnav_url, depth_url, directory):
        self.config = config
        roles = config["cameras"]
        self.waypoint = roles["waypoint"]
        self.grid_cameras = tuple(roles["obstacle_grid"])
        self.cameras = {
            c: Rectifier(calibration, c, config["robot_model"]) for c in required_cameras(roles)
        }
        self.waypoint_frame = None
        self.color = HSVContact(color) if color else None
        self.memory = TargetMemory(color, config["footprint_m"], confirm_pair=True)
        self.instruction = instruction
        self.url = lightnav_url
        self.depth = depth_url.rstrip("/")
        self.directory = directory
        self.socket = None
        self.seq = 0
        grid = config["rgb_grid"]
        self.mapper = RollingLocalGrid(
            stride=4,
            min_occupied_points=grid["min_occupied_points"],
            min_hit_frames=grid.get("min_hit_frames", 1),
            obstacle_min_z_m=grid["obstacle_min_z_m"],
        )
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="navigation")
        self.jobs = {}
        self.frames = {}
        self.last = {}
        self.last_grid = -math.inf
        self.served = {}
        self.accepted = {}
        self.debounce = StopDebounce(2)

    def _predict(self, jpeg):
        import websocket

        from alohamini.datasets.images import prepare_recording_image

        if prepare_recording_image(jpeg)[1] != (480, 640, 3):
            raise ValueError(f"{self.waypoint}: image size differs from calibration")

        if self.socket is None:
            self.socket = websocket.create_connection(self.url, timeout=4)
            exchange(self.socket, "login", {"clientId": "alohamini-navigation"})
            exchange(self.socket, "reset", {})
        self.seq += 1
        reply = request_prediction(
            self.socket,
            self.seq,
            jpeg,
            self.instruction,
            continuous_follow=self.config["control"]["continuous_follow"],
        )
        if (
            type(reply.get("seq")) is not int
            or reply["seq"] != self.seq
            or type(reply.get("stop")) is not bool
        ):
            raise ValueError("invalid LightNav sequence or STOP")
        if reply["stop"]:
            return None
        rows = np.asarray(reply["actions"]["actions"], dtype=float)
        if rows.shape != (10, 3) or not np.isfinite(rows).all():
            raise ValueError("invalid LightNav path")
        return tuple(Pose(*row) for row in rows.tolist())

    def _map(self, cam, jpeg, t, pose, lift):
        camera = self.cameras[cam]
        image = camera.decode(jpeg)
        request = urllib.request.Request(f"{self.depth}/rectified/{cam}", data=image.tobytes())
        with urllib.request.urlopen(request, timeout=2) as response:
            depth = np.frombuffer(response.read(640 * 480 * 4 + 1), "<f4").reshape(480, 640)
        fit = self.mapper.update(
            depth,
            camera.K,
            camera.T,
            stamp=t,
            pose_odom=pose,
            self_mask=camera.excluded,
            lift_height_m=lift,
            calibration=camera.source,
            self_footprint_m=self.config["footprint_m"],
            max_range_m=self.config["rgb_grid"].get("chest_max_range_m")
            if camera.view == "chest"
            else None,
        )
        if not fit.accepted:
            return None, None
        if self.color:
            self.memory.observe(t, pose, self.color(image, camera.arrival_excluded), camera, lift)
        return self.mapper.export(t), self.memory.last

    def update(self, snapshot, timeline, lift, core, now, log):
        for name in self.cameras:
            if name in snapshot.images:
                stamp = timeline.camera_stamp(snapshot, name)
                if stamp > self.last.get(name, -math.inf) and -0.002 <= now - stamp < 0.4:
                    self.last[name] = stamp
                    # Retain a frame until odometry brackets its capture.
                    frame = (stamp, snapshot.images[name])
                    if name == self.waypoint:
                        self.waypoint_frame = frame
                    if name in self.grid_cameras:
                        self.frames.setdefault(name, frame)
        for role, (future, cam, stamp) in list(self.jobs.items()):
            if not future.done():
                continue
            result = future.result()
            del self.jobs[role]
            if role == "brain":
                if now - stamp >= core.c["reference_ttl_s"]:
                    continue
                if self.debounce.observe(result is None):
                    core.stop(received=now)
                elif result is not None:
                    core.set_reference(Reference(stamp, now, result))
                log.write(
                    {
                        "event": "reference",
                        "stamp": stamp,
                        "stop": result is None,
                        "camera": cam,
                        "image": f"{cam}-{round(stamp * 1e9)}.jpg",
                        "path": [] if result is None else [(p.x, p.y, p.yaw) for p in result],
                    }
                )
            else:
                grid, contact = result
                if (
                    grid is not None
                    and grid.source == "measured_metric"
                    and now - stamp < core.c["map_ttl_s"]
                ):
                    core.set_map(grid)
                    self.accepted[cam] = stamp
                    log.write(
                        {
                            "event": "grid",
                            "stamp": stamp,
                            "camera": cam,
                            "image": f"{cam}-{round(stamp * 1e9)}.jpg",
                            "origin": grid.origin,
                            "resolution": grid.resolution,
                            "cells": [[x, y, int(v)] for (x, y), v in grid.cells.items()],
                        }
                    )
                    if contact:
                        observed, world, _ = contact
                        _, pose = core.odom.history[-1]
                        dx, dy = world.x - pose.x, world.y - pose.y
                        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
                        x, y = c * dx + s * dy, -s * dx + c * dy
                        if x > 0:
                            clearance = math.hypot(
                                max(0, x - self.memory.front),
                                max(0, abs(y) - self.memory.half_width),
                            )
                            core.set_arrival(
                                Arrival(observed, True, clearance, "measured_metric", world)
                            )
        if "brain" not in self.jobs and self.waypoint_frame is not None:
            t, jpeg = self.waypoint_frame
            if t > getattr(self, "brain_stamp", -math.inf) and 0 <= now - t < 0.4:
                self.brain_stamp = t
                self.jobs["brain"] = (
                    self.pool.submit(
                        self._record_and_run, self.waypoint, t, jpeg, self._predict, jpeg
                    ),
                    self.waypoint,
                    t,
                )
        if "map" in self.jobs:
            return
        for cam in sorted(self.grid_cameras, key=lambda name: self.served.get(name, -math.inf)):
            if cam not in self.frames:
                continue
            t, jpeg = self.frames[cam]
            if now - t >= 0.4 or t <= self.last_grid:
                del self.frames[cam]
                continue
            pose = core.odom.at(t)
            delta = lift.delta(t) if self.cameras[cam].on_lift else 0.0
            if pose is None or delta is None:
                continue
            del self.frames[cam]
            self.served[cam] = t
            self.last_grid = t
            self.jobs["map"] = (
                self.pool.submit(
                    self._record_and_run, cam, t, jpeg, self._map, cam, jpeg, t, pose, delta
                ),
                cam,
                t,
            )
            break

    def _record_and_run(self, cam, t, jpeg, operation, *args):
        path = self.directory / f"{cam}-{round(t * 1e9)}.jpg"
        try:
            with path.open("xb") as stream:
                stream.write(jpeg)
        except FileExistsError:
            pass
        return operation(*args)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.socket is not None:
            self.socket.close()

"""Load a measured tabletop scene and play its source episode on one clock."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alohamini.simulation.assets.provenance import file_sha256

from .print_assets import asset_root
from .replay import ObjectTrack, replay_episode


def _transform(value):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 4×4 scene transform")
    rot = matrix[:3, :3]
    if not (
        np.allclose(matrix[3], [0, 0, 0, 1])
        and np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
        and np.isclose(np.linalg.det(rot), 1, atol=1e-5)
    ):
        raise ValueError("Scene transforms must be rigid and right handed")
    return matrix


@dataclass
class RecordedScene:
    dataset: str
    episode: int
    table_pose: np.ndarray
    environment: Path
    meshes: dict
    eye: np.ndarray
    target: np.ndarray
    up: np.ndarray
    size: tuple
    intrinsics: tuple
    names: tuple
    positions: np.ndarray
    times: np.ndarray
    tracks: dict

    @classmethod
    def load(cls, task, directory):
        directory = Path(directory).expanduser().resolve()
        manifest = directory / "recording.json"
        if not manifest.is_file():
            raise ValueError(
                f"Missing {task} recording at {manifest}. Select a prepared episode with "
                f"--recording DIRECTORY, or run 'alohamini sim demo {task}' for the physics task."
            )
        spec = json.loads(manifest.read_text(encoding="utf-8"))
        if spec.get("format") != "alohamini-tabletop-replay-v1" or spec.get("task") != task:
            raise ValueError(f"Expected a {task} tabletop replay bundle")

        def asset(relative):
            path = (directory / relative).resolve(strict=True)
            if not path.is_relative_to(directory) or not path.is_file():
                raise ValueError(f"Invalid recording asset {relative!r}")
            if file_sha256(path) != spec["sha256"].get(relative):
                raise ValueError(f"Recording asset {relative!r} does not match this episode")
            return path

        table = _transform(spec["T_base_from_table"])
        camera = spec["cameras"]["forward"]
        optical = table @ np.linalg.inv(_transform(camera["T_camera_from_table"]))
        eye, axes = optical[:3, 3], optical[:3, :3]
        size, intrinsics = tuple(camera["size"]), tuple(camera["intrinsics"])
        if len(size) != 2 or not all(type(x) is int and x > 0 for x in size):
            raise ValueError("Recorded camera requires positive width and height")
        if len(intrinsics) != 4 or not np.isfinite(intrinsics).all() or min(intrinsics[:2]) <= 0:
            raise ValueError("Recorded camera requires valid fx, fy, cx and cy")
        meshes = {name: asset(path) for name, path in spec["objects"].items()}
        with np.load(asset(spec["motion"]), allow_pickle=False) as motion:
            dataset, episode = str(motion["dataset"].item()), int(motion["episode"].item())
            if (dataset, episode) != (spec["dataset"], spec["episode"]):
                raise ValueError("Scene and motion belong to different episodes")
            times, positions = motion["timestamps_s"], motion["qpos"]
            names = tuple(motion["joint_names"].tolist())
            uids = motion["object_names"].tolist()
            poses, visible = motion["object_poses"], motion["object_visible"]
        if (
            times.shape != (spec["frame_count"],)
            or not len(times)
            or positions.shape != (len(times), len(names))
            or set(uids) != set(meshes)
            or len(uids) != len(meshes)
            or poses.shape != (len(times), len(uids), 7)
            or visible.shape != (len(times), len(uids))
            or visible.dtype != np.bool_
        ):
            raise ValueError("Scene assets and episode sample dimensions do not match")
        tracks = {uid: ObjectTrack(poses[:, i], visible[:, i]) for i, uid in enumerate(uids)}
        return cls(
            dataset,
            episode,
            table,
            asset(spec["environment"]),
            meshes,
            eye,
            eye + axes[:, 2],
            -axes[:, 1],
            size,
            intrinsics,
            names,
            positions,
            times,
            tracks,
        )

    def install(self, sim):
        from embodichain.lab.sim.cfg import VisualObjectCfg
        from embodichain.lab.sim.shapes import MeshCfg

        sim.add_visual_object(
            VisualObjectCfg(
                uid="recorded_environment",
                shape=MeshCfg(fpath=str(self.environment)),
                init_local_pose=self.table_pose,
            )
        )
        for name, path in self.meshes.items():
            sim.add_visual_object(
                VisualObjectCfg(uid=name, shape=MeshCfg(fpath=str(path)), visible=False)
            )

    def play(self, world, *, viewer=False, on_frame=None):
        result = replay_episode(
            world,
            timestamps_s=self.times,
            joint_names=self.names,
            qpos=self.positions,
            objects=self.tracks,
            viewer=viewer,
            on_frame=on_frame,
        )
        return dict(dataset=self.dataset, episode=self.episode, **result)


def demo_recording(task, *, directory=None, asset_dir=None, viewer=True):
    from .runtime import open_world
    from .viewer import wait_for_viewer_close

    recording = RecordedScene.load(task, directory or asset_root(asset_dir) / task / "recording")
    with open_world(recording=recording, viewer=viewer) as world:
        result = recording.play(world, viewer=viewer)
        if viewer:
            wait_for_viewer_close(world.sim)
        return result

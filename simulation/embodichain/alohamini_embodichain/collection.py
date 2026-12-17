"""Publish complete, successful simulation episodes as a local LeRobot v3 dataset."""

import json
from importlib.metadata import version
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

from alohamini.calibration.joint_space import StandardJointSpace
from alohamini.datasets.lerobot_images import ImageDatasetWriter

from . import TASKS
from .runtime import BASE_XYZ, FPS, MODEL, PHYSICS_HZ, open_world, workspace_camera
from .scene import make_scene
from .tasks import rollout


def collect(
    output: Path,
    task: str,
    seed: int,
    ordinal: int,
    episodes: int,
    *,
    visual_prop=None,
    asset_dir=None,
):
    if episodes < 1 or task not in TASKS:
        raise ValueError("Select a known task and a positive episode count")
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"Choose a new dataset directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    scenes = (make_scene(task, seed, ordinal + i, asset_dir) for i in range(episodes))
    first_scene = next(scenes)
    camera = workspace_camera(first_scene)
    width, height = camera.size
    space = StandardJointSpace.from_model(MODEL)
    numeric = dict(
        dtype="float32",
        shape=[len(space.joints)],
        names=list(space.joints),
        units=[j.unit for j in space.joints.values()],
    )
    features = {
        "action": numeric.copy(),
        "observation.state": numeric.copy(),
        "observation.images.workspace": dict(
            dtype="image", shape=[height, width, 3], names=["height", "width", "channels"]
        ),
    }
    episodes_info = []
    with TemporaryDirectory(prefix=".alohamini-sim-", dir=output.parent) as staging:
        root = Path(staging) / "dataset"
        with ImageDatasetWriter(
            root, robot_type=MODEL, task=TASKS[task], fps=FPS, features=features
        ) as ds:

            def add(state, target, rgb):
                ds.add_frame(
                    {
                        "observation.state": state,
                        "action": target,
                        "observation.images.workspace": rgb,
                    }
                )

            for index, scene in enumerate(chain((first_scene,), scenes)):
                with open_world(
                    scene, camera=True, show_goal=task == "push", visual_prop=visual_prop
                ) as world:
                    result = rollout(world, scene, task, capture=add)
                if not result["success"]:
                    raise RuntimeError(f"Episode {index} failed its task check: {result}")
                ds.save_episode(expected_frames=result["frames"])
                episodes_info.append(dict(episode_index=index, **result))
        metadata = dict(
            format="alohamini-embodichain-v1",
            backend="EmbodiChain",
            sdk_version=version("embodichain"),
            engine_version=version("dexsim-engine"),
            physics_hz=PHYSICS_HZ,
            fps=FPS,
            frame="pre_action",
            base_mode="fixed",
            base_xyz_m=BASE_XYZ,
            coordinate_system="urdf_joint_positions",
            model=space.descriptor,
            visual_prop=visual_prop.description() if visual_prop else None,
            camera=dict(
                name="workspace",
                size=camera.size,
                eye_m=camera.eye_m,
                look_at_m=camera.look_at_m,
                intrinsics=camera.intrinsics,
            ),
            episodes=episodes_info,
        )
        (root / "meta/simulation.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        )
        if output.exists():
            raise FileExistsError(f"Dataset directory appeared during collection: {output}")
        root.rename(output)
    return {
        "dataset": str(output),
        "episodes": episodes,
        "frames": sum(e["frames"] for e in episodes_info),
    }

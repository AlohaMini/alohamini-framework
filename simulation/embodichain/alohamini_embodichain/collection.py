"""Publish complete, successful simulation episodes as a local LeRobot v3 dataset."""

import json
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from alohamini.calibration.joint_space import StandardJointSpace
from alohamini.datasets.lerobot_images import ImageDatasetWriter

from . import TASKS
from .cameras import MOUNTS, SIZE, RobotCameras
from .color_sort import SortOptions
from .coordinates import HostCoordinates
from .manipulation import UnreachablePose
from .runtime import (
    BASE_XYZ,
    FPS,
    MODEL,
    PHYSICS_HZ,
    host_drive_limits,
    host_initial_positions,
    open_world,
    workspace_camera,
)
from .scene import make_scene
from .tasks import rollout


def _views(scene, cameras, camera_rig):
    if cameras == "alohamini4":
        rig = RobotCameras(camera_rig, model=MODEL)
        return rig, dict(name=cameras, size=SIZE, cameras=rig.definitions, axes="opencv_optical")
    if cameras != "workspace" or camera_rig is not None:
        raise ValueError("Select workspace or alohamini4. A camera rig requires alohamini4")
    camera = workspace_camera(scene)
    return None, dict(
        name="workspace",
        size=camera.size,
        eye_m=camera.eye_m,
        look_at_m=camera.look_at_m,
        intrinsics=camera.intrinsics,
    )


def collect(
    output: Path,
    task: str,
    seed: int,
    ordinal: int,
    episodes: int,
    *,
    visual_prop=None,
    asset_dir=None,
    sort=None,
    regimes=None,
    cameras=None,
    coordinates=None,
    camera_rig=None,
    max_attempts=1,
):
    if type(episodes) is not int or episodes < 1 or task not in TASKS:
        raise ValueError("Select a known task and a positive episode count")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    if task == "color-sort":
        sort = sort or SortOptions()
    elif sort is not None or regimes is not None:
        raise ValueError("Sorting options require color-sort")
    if regimes is not None and len(regimes) != episodes:
        raise ValueError("Provide one regime per requested episode")
    host_default = task in ("color-sort", "mug-tree")
    if cameras is None:
        cameras = "alohamini4" if host_default else "workspace"
    if coordinates is None:
        coordinates = "host" if host_default else "urdf"
    if coordinates not in ("urdf", "host"):
        raise ValueError("Select host or urdf coordinates")
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"Choose a new dataset directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    def scene_at(index, attempt=0):
        number = ordinal + index
        options = None
        if sort:
            options = replace(
                sort,
                regime=regimes[index] if regimes is not None else sort.regime,
                variation=sort.variation + attempt,
            )
        else:
            number += episodes * attempt
        return make_scene(task, seed, number, asset_dir, options)

    first_scene = scene_at(0)
    rig, camera = _views(first_scene, cameras, camera_rig)
    width, height = camera["size"]
    space = StandardJointSpace.from_model(MODEL)
    numeric = dict(
        dtype="float32",
        shape=[len(space.joints)],
        names=list(space.joints),
        units=[j.unit for j in space.joints.values()],
    )
    host = None
    initial = None
    if coordinates == "host":
        initial = getattr(first_scene, "initial", None) or host_initial_positions()
        lift_target = (
            None if getattr(first_scene, "dynamic_lift", False) else initial["vertical_move"]
        )
        host = HostCoordinates(MODEL, space.joints, lift_target)
    primary = host.feature if host else numeric
    features = {"action": primary.copy(), "observation.state": primary.copy()}
    if host:
        features.update({"simulation.qpos": numeric.copy(), "simulation.target": numeric.copy()})
    for name in MOUNTS if rig else ("workspace",):
        features[f"observation.images.{name}"] = dict(
            dtype="video" if rig else "image",
            shape=[height, width, 3],
            names=["height", "width", "channels"],
        )
    episodes_info, rejected = [], []
    with TemporaryDirectory(prefix=".alohamini-sim-", dir=output.parent) as staging:
        root = Path(staging) / "dataset"
        with ImageDatasetWriter(
            root, robot_type=MODEL, task=TASKS[task], fps=FPS, features=features
        ) as ds:

            def add(state, target, rgb):
                frames = rig.images(rgb) if rig else {"workspace": rgb}
                values = (
                    host.frame(state, target)
                    if host
                    else {"observation.state": state, "action": target}
                )
                ds.add_frame(
                    {
                        **values,
                        **{f"observation.images.{k}": v for k, v in frames.items()},
                    }
                )

            for index in range(episodes):
                scene = first_scene if index == 0 else scene_at(index)
                for attempt in range(max_attempts):
                    if attempt:
                        scene = scene_at(index, attempt)
                    with open_world(
                        scene,
                        camera=rig is None,
                        show_goal=task == "push",
                        visual_prop=visual_prop,
                        initial=initial,
                        host_coordinates=host,
                    ) as world:
                        if rig is not None:
                            rig.attach(world)
                        try:
                            result = rollout(world, scene, task, capture=add)
                        except UnreachablePose as exc:
                            result = dict(**scene.description(), success=False, reason=str(exc))
                        if initial is not None:
                            result["initial_joint_positions"] = initial
                    if result["success"]:
                        ds.save_episode(expected_frames=result["frames"])
                        episodes_info.append(dict(episode_index=index, **result))
                        break
                    ds.discard_episode()
                    rejected.append(dict(episode_index=index, attempt=attempt, **result))
                else:
                    invalid = [k for k, v in result.get("placements", {}).items() if not v["valid"]]
                    reason = result.get("reason") or ", ".join(invalid) or "goal not reached"
                    raise RuntimeError(
                        f"Episode {index} failed its task check after {max_attempts} attempts "
                        f"({output.name}, {task}, seed={seed}, ordinal={scene.ordinal}): {reason}"
                    )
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
            drive=(
                dict(interpolation="linear", limits_si=host_drive_limits())
                if host or host_default
                else dict(interpolation="hold")
            ),
            coordinate_system="host_reference" if host else "urdf_joint_positions",
            host=host.description if host else None,
            task_prompt=TASKS[task],
            model=space.descriptor,
            visual_prop=visual_prop.description() if visual_prop else None,
            camera=camera,
            episodes=episodes_info,
            rejected_attempts=rejected,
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
        "rejected": len(rejected),
    }

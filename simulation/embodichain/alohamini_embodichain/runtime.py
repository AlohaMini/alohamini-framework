"""A fixed-base AlohaMini world with named physical joint coordinates."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import torch
from embodichain.extensions.robots import AlohaMiniCfg
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import RenderCfg, UsdImportCfg, UsdSourceCfg, VisualObjectCfg
from embodichain.lab.sim.sensors import CameraCfg

from alohamini.calibration.joint_space import StandardJointSpace
from alohamini.model import get_robot_model
from alohamini.model.joint_spec import ModelJointSpecification
from alohamini.perception.projection import CameraView
from alohamini.simulation.actuators import ActuatorProfile
from alohamini.simulation.base import BaseKinematics
from alohamini.simulation.description import Description

from .appearance import apply_robot_finishes
from .coordinates import HostCoordinates
from .scene import GOAL_HALF, TABLE_Z, box
from .viewer import display_backend, open_task_viewer

MODEL = "alohamini2pro"
FPS = 30
SUBSTEPS = 10
PHYSICS_HZ = FPS * SUBSTEPS
SETTLING_FRAMES = ceil(0.25 * FPS)
_DESCRIPTION = Description(get_robot_model(MODEL), inertial_only=True)
BASE_XYZ = (-0.089, 0.0, BaseKinematics(_DESCRIPTION).support_height_m)


@cache
def _joint_specification():
    return ModelJointSpecification.from_model(MODEL)


@cache
def host_drive_limits():
    """Named SI limits for the parked follower, independent of SDK joint order."""
    model = _DESCRIPTION.robot_model
    profile = ActuatorProfile.load(model.asset_path("config/actuators/arm_stock.json"))
    joints = _joint_specification().joints
    if profile.robot_model != MODEL or profile.joints.keys() != joints.keys() - {"vertical_move"}:
        raise ValueError("Stock actuator profile does not cover the follower's arm joints")
    velocity, effort, acceleration = {}, {}, {}
    for name in joints:
        physical = _DESCRIPTION.joints[name]
        velocity[name], effort[name] = physical.velocity, physical.effort
        if name in profile.joints:
            motor = profile.joints[name]
            velocity[name] = min(physical.velocity, motor.velocity_rad_s)
            acceleration[name] = motor.acceleration_rad_s2
            # The arm can briefly exceed rated effort. Keep jaw pressure
            # bounded by continuous effort throughout a grasp.
            if not name.endswith("_gripper"):
                effort[name] = motor.peak_effort_Nm
    return dict(velocity=velocity, effort=effort, acceleration=acceleration)


def tabletop_initial_positions():
    """Use the arms' calibration capture pose and the tabletop lift setting in URDF metres."""
    # At this height the folded fingers clear the 750 mm table as the jaws open.
    return {**_joint_specification().capture_positions, "vertical_move": 0.54}


def host_initial_positions():
    """Folded Host command pose at the 600 mm tabletop setting."""
    spec = _joint_specification()
    pose = dict(spec.capture_positions)
    for side in ("left", "right"):
        shoulder, elbow = f"{side}_shoulder_lift", f"{side}_elbow_flex"
        pose[shoulder] = spec.joints[shoulder].command_limits[1]
        pose[elbow] = spec.joints[elbow].command_limits[0]
    return {**pose, "vertical_move": 0.6}


@dataclass(frozen=True)
class WorkspaceCamera:
    size: tuple[int, int]
    focal_px: float
    eye_m: tuple[float, float, float]
    look_at_m: tuple[float, float, float]

    @property
    def intrinsics(self):
        width, height = self.size
        return self.focal_px, self.focal_px, (width - 1) / 2, (height - 1) / 2


TABLETOP_CAMERA = WorkspaceCamera((320, 240), 260, (0.74, -0.80, 1.32), (0.16, -0.07, 0.78))
STUDIO_CAMERA = WorkspaceCamera((640, 480), 520, (0.035, 0.0, 1.45), (0.30, 0.0, 0.785))


def workspace_camera(scene):
    if getattr(scene, "studio", None) is None:
        return TABLETOP_CAMERA
    dz = float(getattr(scene, "table_z", TABLE_Z)) - TABLE_Z
    if abs(dz) < 1e-6:
        return STUDIO_CAMERA
    eye = (STUDIO_CAMERA.eye_m[0], STUDIO_CAMERA.eye_m[1], STUDIO_CAMERA.eye_m[2] + dz)
    look_at = (
        STUDIO_CAMERA.look_at_m[0],
        STUDIO_CAMERA.look_at_m[1],
        STUDIO_CAMERA.look_at_m[2] + dz,
    )
    return WorkspaceCamera(STUDIO_CAMERA.size, STUDIO_CAMERA.focal_px, eye, look_at)


def _import_urdf(model, directory, *, parked=False):
    # DexSim drops leading "../" when importing meshes. Keep canonical geometry and
    # give all importers the same URDF with assets reachable below its parent.
    source = model.description_source_path("collision")
    tree = model.description_tree("collision")
    if parked:
        # A fixed chassis cannot respond to wheel-ground normal impulses.
        # Apply the parking brake in the local import, retaining all shapes.
        for joint in tree.findall("joint"):
            if joint.get("name") in BaseKinematics.names:
                joint.set("type", "fixed")
                joint.remove(joint.find("axis"))
                joint.remove(joint.find("limit"))
    mesh_root = (model.directory / "meshes").resolve(strict=True)
    mesh_root.relative_to(model.directory.resolve())
    for mesh in tree.iter("mesh"):
        resource = (source.parent / mesh.attrib["filename"]).resolve(strict=True)
        mesh.set("filename", (Path("meshes") / resource.relative_to(mesh_root)).as_posix())
    (directory / "meshes").symlink_to(mesh_root, target_is_directory=True)
    path = directory / source.name
    ET.ElementTree(tree).write(path, encoding="utf-8", xml_declaration=True)
    return path, [j.attrib["name"] for j in tree.findall("joint") if j.attrib["type"] != "fixed"]


def control_step(world, target, *, capture, viewer):
    """Pair a pre-action observation with the command for the coming control period."""
    if (host := getattr(world, "host_coordinates", None)) is not None:
        target = host.drive_target(target)
    if capture is not None:
        capture(world.joints(), target.copy(), world.rgb())
    if host is None:
        world.command(target)
        world.sim.update(step=SUBSTEPS, render_final_step=viewer)
        return
    # Interpolate drive targets, never measured positions. In particular a
    # blocked jaw must keep applying pressure across command boundaries.
    previous = world.drive[0, world.indices].cpu().numpy().copy()
    for i in range(1, SUBSTEPS + 1):
        goal = target if i == SUBSTEPS else previous + (target - previous) * (i / SUBSTEPS)
        world.command(goal)
        world.sim.update(step=1, render_final_step=viewer and i == SUBSTEPS)


class World:
    def __init__(self, sim, robot, space, objects, camera, imported):
        self.sim, self.robot, self.space = sim, robot, space
        self.objects, self.camera = objects, camera
        self.rgb_cameras = {}
        self.block = objects.get("block")
        self.imported = imported
        self.names = tuple(space.joints)
        self.host_coordinates = None
        self.command_limits = {name: row.position_limits for name, row in space.joints.items()}
        self.velocity_limits = np.array([_DESCRIPTION.joints[n].velocity for n in self.names])
        self.indices = [robot.joint_names.index(n) for n in self.names]
        self.drive = robot.get_qpos().clone()

    def joints(self):
        return self.robot.get_qpos()[0, self.indices].cpu().numpy().copy()

    def command(self, positions):
        self.drive[0, self.indices] = torch.as_tensor(positions, dtype=self.drive.dtype)
        self.robot.set_qpos(self.drive, target=True)

    def rgb(self):
        if self.rgb_cameras:
            sensors = self.rgb_cameras
            self.sim.render_camera_group([g for s in sensors.values() for g in s.group_ids])
            frames = {}
            for name, sensor in sensors.items():
                sensor.update(fetch_only=True)
                frames[name] = sensor.get_data()["color"][0, :, :, :3].cpu().numpy().copy()
            return frames
        self.sim.sync_render_state()
        self.camera.update()
        return self.camera.get_data()["color"][0, :, :, :3].cpu().numpy().copy()

    def wrist_camera(self, role, link, *, size=(320, 240), depth=True, robot_mask=None):
        # The optical axis is local +Z. The opaque camera housing extends to 19.1 mm along +Z.
        width, height = size
        focal = height / 2 / np.tan(np.deg2rad(30))
        if robot_mask is None:
            robot_mask = self.camera is not None and self.camera.cfg.enable_mask
        sensor = self.sim.add_sensor(
            CameraCfg(
                uid=role,
                width=width,
                height=height,
                intrinsics=(focal, focal, width / 2, height / 2),
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    parent=link, eye=(0.0, 0.0, 0.020), target=(0.0, 0.0, 1.0), up=(0.0, -1.0, 0.0)
                ),
                enable_depth=depth,
                enable_mask=robot_mask,
            )
        )
        if not sensor.is_attached:
            raise RuntimeError(f"Camera {role} failed to attach to {link}")
        return sensor

    def camera_views(self, wrists):
        """Capture aligned RGB-D and optical poses at one physics step."""
        sensors = {"head": self.camera, **wrists}
        self.sim.render_camera_group([g for s in sensors.values() for g in s.group_ids])
        robot_ids = None
        views = {}
        for name, sensor in sensors.items():
            sensor.update(fetch_only=True)
            data = sensor.get_data()
            rgb = data["color"][0, :, :, :3].cpu().numpy().copy()
            depth = data["depth"][0].cpu().numpy().copy()
            intrinsics = sensor.get_intrinsics()[0].cpu().numpy().copy()
            # DexSim samples at (column + .5, row + .5), CameraView at integer centres.
            intrinsics[:2, 2] -= 0.5
            pose = sensor.get_arena_pose(to_matrix=True)[0].cpu().numpy().copy()
            pose[:3, 1:3] *= -1  # OpenGL to OpenCV optical axes.
            robot_mask = None
            if "mask" in data:
                # Only self-occlusion leaves the simulator. Scene instance IDs stay private.
                if robot_ids is None:
                    robot_ids = self.robot.get_user_ids()[0].cpu().numpy()
                robot_mask = np.isin(data["mask"][0].cpu().numpy(), robot_ids)
            views[name] = CameraView(rgb, intrinsics, pose, depth, robot_mask=robot_mask)
        return views

    def link_pose(self, link):
        return self.robot.get_link_pose(link, to_matrix=True)[0].cpu().numpy().copy()

    def tcp_xyz(self, side="right"):
        return self.robot.get_link_pose(f"{side}_tcp")[0, :3].cpu().numpy().copy()

    def block_xyz(self):
        return self.block.get_local_pose()[0, :3].cpu().numpy().copy()


@contextmanager
def open_world(
    scene=None,
    *,
    camera: bool | WorkspaceCamera | str = False,
    depth=False,
    robot_mask=False,
    viewer=False,
    physics_only=False,
    limit_gripper_effort=False,
    host_coordinates=None,
    initial=None,
    show_goal=False,
    scene_asset=None,
    scene_pose=None,
    visual_prop=None,
    recording=None,
):
    """Release the native world before removing its resolved URDF."""
    if physics_only and (camera or viewer or show_goal or visual_prop or scene_asset or recording):
        raise ValueError("Physics-only mode cannot use cameras, a viewer or visual assets")
    model = get_robot_model(MODEL)
    space = StandardJointSpace.from_model(MODEL)
    pose = tabletop_initial_positions()
    pose.update(getattr(scene, "initial", {}) or {})
    pose.update(initial or {})
    if isinstance(camera, str) and camera not in ("left_wrist", "right_wrist"):
        raise ValueError(f"Unsupported wrist camera {camera!r}")
    view = camera if isinstance(camera, WorkspaceCamera) else workspace_camera(scene)
    eye, target, up = np.asarray(view.eye_m), np.asarray(view.look_at_m), np.array([0.0, 0.0, 1.0])
    size, intrinsics = view.size, view.intrinsics
    if recording is not None:
        pose.update(zip(recording.names, recording.positions[0], strict=True))
        eye, target, up = recording.eye, recording.target, recording.up
        size, intrinsics = recording.size, recording.intrinsics
    with display_backend(viewer), TemporaryDirectory(prefix="alohamini-embodichain-") as tmp:
        parked = recording is None
        urdf, names = _import_urdf(model, Path(tmp), parked=parked)
        cfg = AlohaMiniCfg.from_dict(
            dict(
                fpath=str(urdf),
                init_pos=list(BASE_XYZ) if recording is None else [0.0, 0.0, 0.0],
                init_qpos_joint_names=names,
                init_qpos=[pose.get(n, 0.0) for n in names],
            )
        )
        if parked:
            props = cfg.joint_drive_props
            for values in (props.stiffness, props.damping, props.max_effort):
                values.pop("wheel[1-3]_joint", None)
        if host_coordinates is None and getattr(scene, "host_commands", False):
            lift_target = None if getattr(scene, "dynamic_lift", False) else pose["vertical_move"]
            host_coordinates = HostCoordinates(MODEL, space.joints, lift_target)
        if parked and host_coordinates is not None:
            limits = host_drive_limits()
            props.max_velocity = limits["velocity"].copy()
            props.max_effort = limits["effort"].copy()
            # Resolve opposed pad and rim contacts within the same physics step.
            cfg.root_props.min_position_iters = 16
            cfg.root_props.min_velocity_iters = 4
        elif limit_gripper_effort:
            # Contact can occur anywhere in the jaw stroke.
            joints = _DESCRIPTION.joints
            efforts = cfg.joint_drive_props.max_effort
            for side in ("left", "right"):
                part = f"{side}_eef"
                efforts[part] = min(efforts[part], joints[f"{side}_gripper"].effort)
        studio = getattr(scene, "studio", None)
        # DexSim keeps the process renderer after closing a world. Only opt out
        # when the caller will never open another world with cameras.
        render_cfg = None
        if physics_only:
            render_cfg = RenderCfg(renderer="no-render")
        elif studio is not None:
            render_cfg = studio.render_cfg()
        sim = SimulationManager(
            SimulationManagerCfg(
                headless=True,
                device="cpu",
                num_envs=1,
                render_cfg=render_cfg,
                physics_dt=1 / PHYSICS_HZ,
                enable_ground_plane=recording is None,
            )
        )
        try:
            robot = sim.add_robot(cfg)
            imported = None
            if scene_asset is not None:
                imported = sim.add_usd(
                    UsdImportCfg(
                        name="generated",
                        namespace="generated",
                        source=UsdSourceCfg(file_path=str(scene_asset.resolve(strict=True))),
                        pose=scene_pose,
                    )
                )
            if visual_prop is not None:
                sim.add_visual_object(visual_prop.config())
            objects = {}
            if recording is not None:
                recording.install(sim)
            if scene is not None:
                for entity in scene.entities:
                    if isinstance(entity, VisualObjectCfg):
                        if sim.has_native_renderer:
                            sim.add_visual_object(entity)
                    else:
                        objects[entity.uid] = sim.add_rigid_object(entity)
                if show_goal:
                    sim.add_visual_object(
                        VisualObjectCfg(
                            uid="goal",
                            init_pos=[*scene.goal_xy, TABLE_Z + 0.0005],
                            shape=box((2 * GOAL_HALF, 2 * GOAL_HALF, 0.001), (0.95, 0.49, 0.06)),
                        )
                    )
            if studio is not None and sim.has_native_renderer:
                sim.set_ground_plane_visibility(False)
                sim.add_visual_object(studio.floor())
                studio.configure_lighting(sim)
                for light in studio.lights():
                    sim.add_light(light)
            sim.prepare()
            if sim.has_native_renderer:
                apply_robot_finishes(
                    sim,
                    robot,
                    studio=studio is not None,
                    is_rt=render_cfg is not None and render_cfg.renderer == "rt",
                )
                if studio is not None:
                    studio.bind_materials(sim, Path(tmp))
            reset = robot.get_qpos().clone()
            for name in space.joints:
                reset[0, robot.joint_names.index(name)] = pose.get(name, 0.0)
            robot.set_qpos(reset, target=False)
            robot.set_qpos(reset)
            world = World(sim, robot, space, objects, None, imported)
            if parked and host_coordinates is not None:
                world.host_coordinates = host_coordinates
                world.velocity_limits = host_coordinates.velocity_limits(
                    [limits["velocity"][n] for n in world.names], FPS
                )
                world.acceleration_limits = np.array(
                    [limits["acceleration"].get(n, np.inf) for n in world.names]
                )
                world.command_limits = {
                    n: _joint_specification().joints[n].command_limits for n in world.names
                }
            if isinstance(camera, str):
                world.camera = world.wrist_camera(
                    camera,
                    camera.removesuffix("_wrist") + "_camera",
                    size=(1280, 960),
                    depth=depth,
                    robot_mask=robot_mask,
                )
            elif camera:
                world.camera = sim.add_sensor(
                    CameraCfg(
                        uid="workspace",
                        width=size[0],
                        height=size[1],
                        intrinsics=intrinsics,
                        enable_color=True,
                        enable_depth=depth,
                        enable_mask=robot_mask,
                        enable_normal=False,
                    )
                )
                world.camera.look_at(
                    *(torch.as_tensor(v[None], dtype=torch.float32) for v in (eye, target, up))
                )
            if viewer:
                open_task_viewer(
                    sim,
                    eye=eye,
                    target=target,
                    up=up,
                    table_pose=recording.table_pose if recording is not None else None,
                )
            yield world
        finally:
            try:
                sim.destroy(exit_process=False)
            finally:
                SimulationManager.flush_cleanup_queue()

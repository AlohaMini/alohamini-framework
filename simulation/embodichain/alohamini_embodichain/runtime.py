"""A fixed-base AlohaMini world with named physical joint coordinates."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import torch
from embodichain.extensions.robots import AlohaMiniCfg
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import UsdImportCfg, UsdSourceCfg, VisualObjectCfg
from embodichain.lab.sim.sensors import CameraCfg

from alohamini.calibration.joint_space import StandardJointSpace
from alohamini.model import get_robot_model

from .scene import GOAL_HALF, TABLE_Z, box

MODEL = "alohamini2pro"
PHYSICS_HZ = 200
FPS = 20
WIDTH, HEIGHT = 320, 240
INTRINSICS = (260.0, 260.0, (WIDTH - 1) / 2, (HEIGHT - 1) / 2)
BASE_XYZ = (-0.089, 0.0, 0.0)
EYE, LOOK_AT = (0.74, -0.80, 1.32), (0.16, -0.07, 0.78)


def _import_urdf(model, directory):
    # DexSim drops leading "../" when importing meshes. Keep canonical geometry and
    # give all importers the same URDF with assets reachable below its parent.
    source = model.description_source_path("collision")
    tree = model.description_tree("collision")
    mesh_root = (model.directory / "meshes").resolve(strict=True)
    mesh_root.relative_to(model.directory.resolve())
    for mesh in tree.iter("mesh"):
        resource = (source.parent / mesh.attrib["filename"]).resolve(strict=True)
        mesh.set("filename", (Path("meshes") / resource.relative_to(mesh_root)).as_posix())
    (directory / "meshes").symlink_to(mesh_root, target_is_directory=True)
    path = directory / source.name
    ET.ElementTree(tree).write(path, encoding="utf-8", xml_declaration=True)
    return path, [j.attrib["name"] for j in tree.findall("joint") if j.attrib["type"] != "fixed"]


class World:
    def __init__(self, sim, robot, space, block, camera, imported):
        self.sim, self.robot, self.space = sim, robot, space
        self.block, self.camera = block, camera
        self.imported = imported
        self.names = tuple(space.joints)
        self.indices = [robot.joint_names.index(n) for n in self.names]
        self.drive = robot.get_qpos().clone()

    def joints(self):
        return self.robot.get_qpos()[0, self.indices].cpu().numpy().copy()

    def command(self, positions):
        self.drive[0, self.indices] = torch.as_tensor(positions, dtype=self.drive.dtype)
        self.robot.set_qpos(self.drive)

    def rgb(self):
        self.sim.sync_render_state()
        self.camera.update()
        return self.camera.get_data()["color"][0, :, :, :3].cpu().numpy().copy()

    def tcp_xyz(self):
        return self.robot.get_link_pose("right_tcp")[0, :3].cpu().numpy().copy()

    def block_xyz(self):
        return self.block.get_local_pose()[0, :3].cpu().numpy().copy()


@contextmanager
def open_world(
    scene=None,
    *,
    camera=False,
    viewer=False,
    initial=None,
    show_goal=False,
    scene_asset=None,
    scene_pose=None,
    visual_prop=None,
):
    """Release the native world before removing its resolved URDF."""
    model = get_robot_model(MODEL)
    space = StandardJointSpace.from_model(MODEL)
    pose = {"vertical_move": 0.20, "right_gripper": -0.85}
    for side in ("left", "right"):
        pose.update(
            {
                f"{side}_shoulder_lift": -0.211,
                f"{side}_elbow_flex": 0.569,
                f"{side}_wrist_flex": 0.358,
            }
        )
    pose.update(initial or {})
    with TemporaryDirectory(prefix="alohamini-embodichain-") as tmp:
        urdf, names = _import_urdf(model, Path(tmp))
        cfg = AlohaMiniCfg.from_dict(
            dict(
                fpath=str(urdf),
                init_pos=list(BASE_XYZ),
                init_qpos_joint_names=names,
                init_qpos=[pose.get(n, 0.0) for n in names],
            )
        )
        sim = SimulationManager(
            SimulationManagerCfg(headless=True, device="cpu", num_envs=1, physics_dt=1 / PHYSICS_HZ)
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
            if scene is not None:
                objects = {c.uid: sim.add_rigid_object(c) for c in scene.entities}
                if show_goal:
                    sim.add_visual_object(
                        VisualObjectCfg(
                            uid="goal",
                            init_pos=[*scene.goal_xy, TABLE_Z + 0.0005],
                            shape=box((2 * GOAL_HALF, 2 * GOAL_HALF, 0.001), (0.95, 0.49, 0.06)),
                        )
                    )
            sim.prepare()
            reset = robot.get_qpos().clone()
            for name in space.joints:
                reset[0, robot.joint_names.index(name)] = pose.get(name, 0.0)
            robot.set_qpos(reset, target=False)
            robot.set_qpos(reset)
            sensor = None
            if camera:
                sensor = sim.add_sensor(
                    CameraCfg(
                        uid="workspace",
                        width=WIDTH,
                        height=HEIGHT,
                        intrinsics=INTRINSICS,
                        enable_color=True,
                        enable_depth=False,
                        enable_mask=False,
                        enable_normal=False,
                    )
                )
                sensor.look_at(torch.tensor([EYE]), torch.tensor([LOOK_AT]))
            if viewer:
                if not sim.open_viewer():
                    raise RuntimeError(
                        "Unable to open the EmbodiChain viewer. Use --headless for batch runs."
                    )
                sim.viewer.set_look_at(
                    eye=np.array(EYE), look_at=np.array(LOOK_AT), up=np.array([0.0, 0.0, 1.0])
                )
            yield World(sim, robot, space, objects.get("block"), sensor, imported)
        finally:
            try:
                sim.destroy(exit_process=False)
            finally:
                SimulationManager.flush_cleanup_queue()

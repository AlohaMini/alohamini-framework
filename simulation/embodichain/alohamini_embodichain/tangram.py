"""Move the three printed, handled pieces into their respective recesses."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import trimesh
from embodichain.lab.sim.cfg import (
    CollisionPropertiesCfg,
    MassPropertiesCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    VisualElementCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.shapes import CompoundShapeCfg, MeshCfg, MeshCollisionCfg, ShapePartCfg
from scipy.spatial import ConvexHull

from . import black_studio
from .runtime import FPS, tabletop_initial_positions
from .studio import TABLE_Z

# The Shape_shorter print has a 2 mm floor and 12 mm flanges under 57 mm knobs.
FLOOR = 0.002
FLANGE = 0.012
GRIP_HEIGHT = 0.035
BOARD_XY = (0.278, 0.130)
BOARD_ROTATION = np.array([[0.0, -1.0], [1.0, 0.0]])
PIECES = (
    ("circle", "green_circle", (0.21, 0.65, 0.09), 0.0),
    # The tip of the printed pentagon faces away from the tip of its slot in CAD.
    ("pentagon", "orange_pentagon", (1.0, 0.39, 0.035), -90.0),
    ("square", "purple_square", (0.46, 0.17, 0.72), 90.0),
)


def _section(mesh, height):
    section = mesh.section(plane_normal=(0, 0, 1), plane_origin=(0, 0, height))
    if section is None:
        raise ValueError(f"The printed mesh has no section at {height:g} m")
    return [loop[:, :2] for loop in section.discrete]


def _centroid(hull):
    polygon = hull.points[hull.vertices]
    nxt = np.roll(polygon, -1, axis=0)
    cross = polygon[:, 0] * nxt[:, 1] - nxt[:, 0] * polygon[:, 1]
    return ((polygon + nxt) * cross[:, None]).sum(axis=0) / (3 * cross.sum())


def _slots(mesh):
    # This cut crosses the straight slot walls, above the floor and below the lip bevel.
    loops = _section(mesh, 0.007)
    if len(loops) != 4:
        raise ValueError("Expected the board outline and three closed slot contours")
    hulls = [ConvexHull(loop @ BOARD_ROTATION.T + BOARD_XY) for loop in loops]
    # ConvexHull.volume is enclosed area for 2-D hulls. The outside contour surrounds all slots.
    holes = sorted(hulls, key=lambda hull: hull.volume)[:3]
    return sorted(holes, key=lambda hull: _centroid(hull)[1])


def _visual_mesh(path, color, approximation="convex_hull"):
    return MeshCfg(
        fpath=str(path),
        visual_material=VisualMaterialCfg(base_color=[*color, 1.0]),
        collision=MeshCollisionCfg(approximation=approximation),
    )


def _convex_part(points):
    hull = trimesh.convex.convex_hull(points)
    return ShapePartCfg(
        shape=MeshCfg(
            vertices=np.asarray(hull.vertices, dtype=np.float32),
            triangles=np.asarray(hull.faces, dtype=np.int32),
            collision=MeshCollisionCfg(approximation="convex_hull"),
        )
    )


@dataclass(frozen=True)
class Piece:
    uid: str
    initial_xy: tuple
    handle: np.ndarray
    width: float
    flange: np.ndarray
    bottom: np.ndarray
    slot_xy: np.ndarray
    half_spaces: np.ndarray
    start_yaw_deg: float = 0.0
    placement_yaw: float = 0.0

    def measure_seat(self, pose):
        """Maximum flange protrusion and bottom-to-floor error, at the measured pose."""
        flange = self.flange @ pose[:3, :3].T + pose[:3, 3]
        planes = self.half_spaces
        outside = (flange[:, :2] @ planes[:, :2].T + planes[:, 2]).max()
        bottom_z = self.bottom @ pose[2, :3] + pose[2, 3]
        floor_error = np.max(np.abs(bottom_z - (TABLE_Z + FLOOR)))
        return float(outside), float(floor_error), flange


@dataclass(frozen=True)
class TangramScene:
    studio: ClassVar[bool] = True
    environment: ClassVar = black_studio
    seed: int
    ordinal: int
    entities: tuple
    pieces: tuple
    source_hashes: dict

    def description(self):
        return {
            "recipe": "alohamini_printed_three_slot_v3",
            "environment": black_studio.description(),
            "initial_joint_positions": tabletop_initial_positions(),
            "seed": self.seed,
            "ordinal": self.ordinal,
            "table_z_m": TABLE_Z,
            "sources_sha256": self.source_hashes,
            "pieces": [
                {
                    "uid": p.uid,
                    "start_xy_m": list(p.initial_xy),
                    "start_yaw_deg": p.start_yaw_deg,
                    "slot_xy_m": p.slot_xy.tolist(),
                }
                for p in self.pieces
            ],
        }


def _loose_positions(rng):
    # Distribute the pieces freely in depth. Reserve just enough lateral space
    # between neighbours for their 86 mm centre clearance, then shuffle identities.
    for _ in range(12):
        x = rng.uniform(0.134, 0.191, 3)
        min_gaps = np.sqrt(0.086**2 - np.diff(x) ** 2)
        reserved = np.r_[0.0, np.cumsum(min_gaps)]
        y = reserved + np.sort(rng.uniform(-0.008, 0.253 - reserved[-1], 3))
        # Prefer a scatter over a row even when the first draw is nearly collinear.
        if abs(x[1] - np.interp(y[1], y[::2], x[::2])) >= 0.020:
            break
    return rng.permutation(np.column_stack((x, y)))


def make_scene(asset_dir: Path | None, seed: int, ordinal: int):
    from .print_assets import load_kit

    kit = load_kit(asset_dir, "tangram")
    slots = _slots(kit.mesh("board"))
    contact = CollisionPropertiesCfg(contact_offset=0.0005, rest_offset=0.0)
    entities = [
        *black_studio.furniture(),
        RigidObjectCfg(
            uid="board",
            body_type="static",
            init_pos=[*BOARD_XY, TABLE_Z],
            init_rot=[0, 0, 90],
            shape=_visual_mesh(kit.path("board"), (0.90, 0.90, 0.86), "triangle_mesh"),
            attrs=RigidBodyPhysicsCfg(collision_props=contact),
        ),
    ]
    rng = np.random.default_rng(np.random.SeedSequence([seed, ordinal]))
    starts = _loose_positions(rng)
    pieces = []
    for (name, uid, color, yaw), slot, xy in zip(PIECES, slots, starts, strict=True):
        mesh = kit.mesh(name)
        vertices = mesh.vertices
        (handle_section,) = _section(mesh, GRIP_HEIGHT)
        handle = _centroid(ConvexHull(handle_section))
        width = np.ptp(handle_section, axis=0).max()
        flange = vertices[vertices[:, 2] <= FLANGE + 1e-6]
        # The base and knob have separate convex contact shapes. Keeping the neck
        # accessible lets the jaws close on it without hitting a hull over the base.
        neck = np.linalg.norm(vertices[:, :2] - handle, axis=1) < 0.016
        knob = vertices[neck & (vertices[:, 2] >= FLANGE - 1e-6)]
        yaw_offset = float(rng.uniform(-12.0, 12.0))
        start_yaw = yaw + yaw_offset
        entities.append(
            RigidObjectCfg(
                uid=uid,
                body_type="dynamic",
                init_pos=[*xy, TABLE_Z],
                init_rot=[0, 0, start_yaw],
                shape=CompoundShapeCfg(parts=[_convex_part(flange), _convex_part(knob)]),
                visuals=[VisualElementCfg(representation=_visual_mesh(kit.path(name), color))],
                attrs=RigidBodyPhysicsCfg(
                    mass_props=MassPropertiesCfg(mass=0.035),
                    collision_props=contact,
                    material_props=RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6),
                ),
            )
        )
        pieces.append(
            Piece(
                uid,
                tuple(xy),
                np.r_[handle, GRIP_HEIGHT],
                float(width),
                flange,
                vertices[vertices[:, 2] < 1e-6],
                _centroid(slot),
                slot.equations,
                start_yaw,
                -np.deg2rad(yaw_offset) if name != "circle" else 0.0,
            )
        )
    return TangramScene(seed, ordinal, tuple(entities), tuple(pieces), kit.source_hashes)


def _confirm_seats(world, motion, pieces):
    samples = {p.uid: [] for p in pieces}
    for _ in range(5):
        motion.hold(1 / FPS)
        for piece in pieces:
            pose = world.objects[piece.uid].get_local_pose(to_matrix=True)[0].cpu().numpy()
            samples[piece.uid].append(piece.measure_seat(pose))
    results = {}
    for uid, window in samples.items():
        protrusion = max(m[0] for m in window)
        depth_error = max(m[1] for m in window)
        displacement = max(np.linalg.norm(m[2] - window[0][2], axis=1).max() for m in window)
        results[uid] = {
            "seated": bool(protrusion <= 0.0003 and depth_error <= 0.0015 and displacement < 0.001),
            "flange_protrusion_m": max(0.0, protrusion),
            "seat_height_error_m": depth_error,
            "settling_displacement_m": float(displacement),
        }
    return results


def rollout(world, scene, *, capture=None, viewer=False):
    from .manipulation import Manipulation

    motion = Manipulation(world, capture=capture, viewer=viewer)
    motion.hold(0.25)
    attempts = []
    for i, piece in enumerate(scene.pieces):
        pose = world.objects[piece.uid].get_local_pose(to_matrix=True)[0].cpu().numpy()
        grasp = pose[:3, :3] @ piece.handle + pose[:3, 3]
        release = np.r_[piece.slot_xy, TABLE_Z + FLOOR + GRIP_HEIGHT + 0.001]
        pick = motion.pick_place(
            "left",
            piece.uid,
            grasp,
            release,
            width_m=piece.width,
            clearance_z=TABLE_Z + GRIP_HEIGHT + 0.070,
            # The handles are round. Keep the fixed jaw towards +Y so the
            # left wrist stays on the same branch throughout the three slots.
            yaw=-np.pi / 2,
            tilt=np.deg2rad(22.0),
            placement_yaw=piece.placement_yaw,
        )
        seats = _confirm_seats(world, motion, scene.pieces[: i + 1])
        pose = world.objects[piece.uid].get_local_pose(to_matrix=True)[0].cpu().numpy()
        handle = pose[:3, :3] @ piece.handle + pose[:3, 3]
        clearance = float(np.linalg.norm(world.tcp_xyz("left") - handle))
        opening = float(world.joints()[world.names.index("left_gripper")])
        success = (
            pick["carried"]
            and pick["lifted_m"] >= 0.025
            and opening < -0.5
            and clearance >= 0.04
            and all(result["seated"] for result in seats.values())
        )
        attempts.append(
            {
                "uid": piece.uid,
                **pick,
                "gripper_after_release_rad": opening,
                "withdrawn_tcp_distance_m": clearance,
                "seats_after_release": seats,
                "success": success,
            }
        )
        if not success:
            break
    complete = len(attempts) == len(scene.pieces) and all(a["success"] for a in attempts)
    returned = motion.return_to_start() if complete else None
    final_seats = _confirm_seats(world, motion, scene.pieces) if complete else {}
    return {
        **scene.description(),
        "task": "tangram",
        "success": complete
        and returned["reached"]
        and all(p["seated"] for p in final_seats.values()),
        "return_to_start": returned,
        "final_seats": final_seats,
        "frames": motion.frames,
        "attempts": attempts,
    }

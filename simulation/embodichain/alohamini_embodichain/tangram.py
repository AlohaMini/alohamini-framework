"""Move the three printed, handled pieces into their respective recesses."""

from collections import deque
from dataclasses import dataclass
from functools import cache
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
    VisualObjectCfg,
)
from embodichain.lab.sim.shapes import CompoundShapeCfg, MeshCfg, MeshCollisionCfg, ShapePartCfg
from scipy.spatial import ConvexHull

from . import black_studio
from .appearance import pla_material
from .runtime import BASE_XYZ, FPS, SETTLING_FRAMES, tabletop_initial_positions
from .scene import TABLE_Z

# The Shape_shorter print has a 2 mm floor and 12 mm flanges under 57 mm knobs.
FLOOR = 0.002
FLANGE = 0.012
GRIP_HEIGHT = 0.035
_LIFT = 0.025
_RELEASE_ANGLE = -0.5
_WITHDRAWAL = 0.04
_SLOT_PAD_INSET = 0.0004
_SLOT_PAD_LIFT = 0.00035
# Keep the measured centre and align the long edge with the robot's lateral axis.
# Both the printed mesh and the sampled layouts use this board frame.
BOARD_XY = np.array(BASE_XYZ[:2]) + (0.276, 0.011)
BOARD_YAW_DEG = 90.0


def _rotation(degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


BOARD_ROTATION = _rotation(BOARD_YAW_DEG)
PIECES = (
    ("circle", "green_circle", (0.22, 0.65, 0.24), 0.0, 0.0),
    # The tip of the printed pentagon faces away from the tip of its slot in CAD.
    ("pentagon", "orange_pentagon", (0.93, 0.46, 0.13), BOARD_YAW_DEG - 180, 72.0),
    ("square", "purple_square", (0.47, 0.26, 0.70), BOARD_YAW_DEG, 90.0),
)
_BOARD_COLOR = (0.90, 0.895, 0.88)
_BOARD_SSS_COLOR = (0.90, 0.89, 0.86)
_PIECE_SSS_COLORS = {
    "circle": (0.28, 0.74, 0.30),
    "pentagon": (0.96, 0.56, 0.20),
    "square": (0.56, 0.35, 0.78),
}
_SLOT_PAD_COLORS = {
    "circle": (0.24, 0.67, 0.25),
    "pentagon": (0.88, 0.43, 0.12),
    "square": (0.42, 0.24, 0.64),
}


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


def _visual_mesh(path, material, approximation="convex_hull"):
    return MeshCfg(
        fpath=str(path),
        visual_material=material,
        collision=MeshCollisionCfg(approximation=approximation),
    )


def _slot_pad(name, slot, color, *, is_rt):
    """Build a visual-only colored inlay flush with the recessed floor of one board slot."""
    polygon = np.asarray(slot.points[slot.vertices], dtype=np.float64)
    # ConvexHull orders 2D vertices counterclockwise.
    center = _centroid(slot)
    offsets = polygon - center
    radii = np.linalg.norm(offsets, axis=1, keepdims=True)
    inset = polygon - offsets / np.maximum(radii, 1e-6) * _SLOT_PAD_INSET
    z = TABLE_Z + FLOOR + _SLOT_PAD_LIFT
    n = len(inset)
    xy = np.vstack([inset, center[None, :]])
    vertices = np.column_stack([xy, np.full(n + 1, z)]).astype(np.float32)
    triangles = np.column_stack(
        [np.full(n, n, dtype=np.int32), np.arange(n, dtype=np.int32), (np.arange(n) + 1) % n]
    ).astype(np.int32)
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n + 1, 1))
    material = pla_material(
        f"tangram_slot_pad_{name}",
        color,
        roughness=0.38,
        is_rt=is_rt,
        clearcoat=0.06,
        clearcoat_roughness=0.24,
        specular=0.45,
    )
    return VisualObjectCfg(
        uid=f"slot_pad_{name}",
        shape=MeshCfg(
            vertices=vertices,
            triangles=triangles,
            normals=normals,
            visual_material=material,
        ),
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
    slot_yaw_deg: float = 0.0
    symmetry_deg: float = 0.0

    def alignment(self, rotation):
        """Shortest turn in radians from the observed orientation to a fitting one."""
        if not self.symmetry_deg:
            return 0.0
        measured = np.arctan2(rotation[1, 0], rotation[0, 0])
        period = np.deg2rad(self.symmetry_deg)
        delta = np.deg2rad(self.slot_yaw_deg) - measured
        return (delta + period / 2) % period - period / 2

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
    studio: ClassVar = black_studio
    seed: int
    ordinal: int
    entities: tuple
    pieces: tuple
    source_hashes: dict
    layout_index: int

    def description(self):
        return {
            "recipe": "alohamini_printed_three_slot_v5",
            "layout_index": self.layout_index,
            "board_xy_m": BOARD_XY.tolist(),
            "board_yaw_deg": BOARD_YAW_DEG,
            "environment": self.studio.description(),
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
                    "slot_yaw_deg": p.slot_yaw_deg if p.symmetry_deg else None,
                    "slot_xy_m": p.slot_xy.tolist(),
                }
                for p in self.pieces
            ],
        }


@cache
def _layouts():
    # 46 jointly visible triplets in module_to_shape_14. In board coordinates
    # +X points to the square, +Y to the pentagon tip. Angles are offsets from
    # the printed pockets, reduced modulo pentagon and square symmetry.
    return np.loadtxt(
        Path(__file__).with_name("assets") / "tangram_layouts.csv", delimiter=",", skiprows=1
    )


def _layout(rng):
    layouts = _layouts()
    index = int(rng.integers(len(layouts)))
    row = layouts[index]
    # Perturb a complete layout within the observed camera registration error.
    # Bound each flange around its handle for all orientations (millimetres).
    xy = row[:6].reshape(3, 2) + rng.uniform(-12, 12, (512, 3, 2))
    radii = np.array([33, 35, 40])
    board_gap = np.linalg.norm(np.maximum(0, np.abs(xy) - [117.5, 45]), axis=2)
    spacing = np.linalg.norm(xy - np.roll(xy, 1, axis=1), axis=2)
    valid = (board_gap >= radii + 2) & (spacing >= radii + np.roll(radii, 1) + 2)
    candidates = np.flatnonzero(valid.all(axis=1))
    if not len(candidates):
        raise ValueError("No clear tangram layout around the sampled positions")
    handles = xy[candidates[0]] @ BOARD_ROTATION.T / 1000 + BOARD_XY
    # Keep the near-aligned group and the empirical mix of single and double turns.
    offsets = np.where(np.abs(row[6:]) <= 12, 0.0, row[6:])
    return index, handles, np.r_[0.0, offsets]


def make_scene(asset_dir: Path | None, seed: int, ordinal: int):
    from .print_assets import load_kit

    kit = load_kit(asset_dir, "tangram")
    slots = _slots(kit.mesh("board"))
    is_rt = TangramScene.studio.is_offline_rt()
    contact = CollisionPropertiesCfg(contact_offset=0.0005, rest_offset=0.0)
    board_mat = pla_material(
        "tangram_board",
        _BOARD_COLOR,
        roughness=0.37,
        is_rt=is_rt,
        clearcoat=0.10,
        clearcoat_roughness=0.24,
        specular=0.48,
        transmission=0.03,
        transmission_color=_BOARD_SSS_COLOR,
    )
    entities = [
        *TangramScene.studio.furniture(),
        RigidObjectCfg(
            uid="board",
            body_type="static",
            init_pos=[*BOARD_XY, TABLE_Z],
            init_rot=[0, 0, BOARD_YAW_DEG],
            shape=_visual_mesh(kit.path("board"), board_mat, "triangle_mesh"),
            attrs=RigidBodyPhysicsCfg(collision_props=contact),
        ),
    ]
    rng = np.random.default_rng(np.random.SeedSequence([seed, ordinal]))
    index, starts, offsets = _layout(rng)
    pieces = []
    for (name, uid, color, yaw, symmetry), slot, center, yaw_offset in zip(
        PIECES, slots, starts, offsets, strict=True
    ):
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
        start_yaw = float(yaw + yaw_offset)
        # The pentagon handle is offset from the mesh bounding-box centre.
        xy = center - _rotation(start_yaw) @ handle
        entities.append(_slot_pad(name, slot, _SLOT_PAD_COLORS[name], is_rt=is_rt))
        material = pla_material(
            f"tangram_{uid}",
            color,
            is_rt=is_rt,
            transmission=0.04,
            transmission_color=_PIECE_SSS_COLORS[name],
        )
        entities.append(
            RigidObjectCfg(
                uid=uid,
                body_type="dynamic",
                init_pos=[*xy, TABLE_Z],
                init_rot=[0, 0, start_yaw],
                shape=CompoundShapeCfg(parts=[_convex_part(flange), _convex_part(knob)]),
                visuals=[VisualElementCfg(representation=_visual_mesh(kit.path(name), material))],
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
                yaw,
                symmetry,
            )
        )
    return TangramScene(seed, ordinal, tuple(entities), tuple(pieces), kit.source_hashes, index)


def _pose(world, piece):
    return world.objects[piece.uid].get_local_pose(to_matrix=True)[0].cpu().numpy()


def _seat_result(window):
    if len(window) < SETTLING_FRAMES:
        return {"seated": False}
    protrusion = max(m[0] for m in window)
    depth_error = max(m[1] for m in window)
    displacement = max(np.linalg.norm(m[2] - window[0][2], axis=1).max() for m in window)
    return {
        "seated": bool(protrusion <= 0.0003 and depth_error <= 0.0015 and displacement < 0.001),
        "flange_protrusion_m": max(0.0, protrusion),
        "seat_height_error_m": depth_error,
        "settling_displacement_m": float(displacement),
    }


def _confirm_seats(world, motion, pieces):
    samples = {p.uid: [] for p in pieces}
    for _ in range(SETTLING_FRAMES):
        motion.hold(1 / FPS)
        for piece in pieces:
            samples[piece.uid].append(piece.measure_seat(_pose(world, piece)))
    return {uid: _seat_result(window) for uid, window in samples.items()}


class TangramScore:
    """Track ordered pick and place from physics samples, independently of agent calls."""

    def __init__(self, world, scene):
        self.world = world
        self.layout = scene.description()
        self.pieces = scene.pieces
        self.gripper = world.names.index("left_gripper")
        self.samples = {p.uid: deque(maxlen=SETTLING_FRAMES) for p in self.pieces}
        self.phase = dict.fromkeys(self.samples, "pending")

    def observe(self):
        tcp = self.world.tcp_xyz("left")
        opened = self.world.joints()[self.gripper] < _RELEASE_ANGLE
        active = True
        for piece in self.pieces:
            uid = piece.uid
            pose = _pose(self.world, piece)
            window = self.samples[uid]
            if opened and self.phase[uid] == "carried":
                window.clear()
            window.append(piece.measure_seat(pose))
            handle = pose[:3, :3] @ piece.handle + pose[:3, 3]
            over_slot = np.linalg.norm(handle[:2] - piece.slot_xy) <= 0.04
            lifted = pose[2, 3] - TABLE_Z >= _LIFT
            # A neighbouring insertion can rock a seated piece. Preserve its completed
            # grasp unless it leaves the slot, and always recheck the final settling window.
            if self.phase[uid] == "placed" and over_slot and not lifted:
                continue
            # A displaced piece needs a fresh attempt. Only the first unfinished
            # piece is eligible, even if another piece happens to fall into a slot.
            if not active:
                self.phase[uid] = "pending"
                continue
            active = False
            clearance = np.linalg.norm(tcp - handle)
            if not opened and clearance < _WITHDRAWAL:
                if lifted and over_slot:
                    self.phase[uid] = "carried"
                elif self.phase[uid] != "carried" or not over_slot:
                    self.phase[uid] = "pending"
            elif opened and over_slot and self.phase[uid] in ("carried", "released"):
                self.phase[uid] = "released"
                if clearance >= _WITHDRAWAL and _seat_result(window)["seated"]:
                    self.phase[uid] = "placed"
            else:
                self.phase[uid] = "pending"

    def report(self, returned):
        seats = {uid: _seat_result(window) for uid, window in self.samples.items()}
        return {
            "task": "tangram",
            "success": returned["reached"]
            and all(self.phase[uid] == "placed" and seat["seated"] for uid, seat in seats.items()),
            "placements": self.phase.copy(),
            "layout": self.layout,
            "return_to_start": returned,
            "final_seats": seats,
        }


def rollout(world, scene, *, capture=None, viewer=False):
    from .manipulation import Manipulation

    motion = Manipulation(world, capture=capture, viewer=viewer)
    return _assemble(world, scene, motion)


def _assemble(world, scene, motion):
    motion.hold(0.25)
    attempts = []
    for i, piece in enumerate(scene.pieces):
        pose = _pose(world, piece)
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
            placement_yaw=piece.alignment(pose[:3, :3]),
        )
        seats = _confirm_seats(world, motion, scene.pieces[: i + 1])
        pose = _pose(world, piece)
        handle = pose[:3, :3] @ piece.handle + pose[:3, 3]
        clearance = float(np.linalg.norm(world.tcp_xyz("left") - handle))
        opening = float(world.joints()[world.names.index("left_gripper")])
        success = (
            pick["carried"]
            and pick["lifted_m"] >= _LIFT
            and opening < _RELEASE_ANGLE
            and clearance >= _WITHDRAWAL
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

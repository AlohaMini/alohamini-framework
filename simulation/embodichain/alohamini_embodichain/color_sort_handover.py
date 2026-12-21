"""Bimanual bar sorting followed by a table-supported wedge handover."""

from collections import deque

import numpy as np
from embodichain.lab.sim.cfg import CollisionPropertiesCfg

from .color_sort import (
    _COLORS,
    _FLOOR,
    _MIN_RAISED_FRAMES,
    _RIM,
    SETTLING_FRAMES,
    Block,
    ColorSort,
    _basket_result,
    _points,
    _pose,
    _printed_body,
)
from .jaw_contacts import JawContacts
from .manipulation import Manipulation, closing_angle, grip_offset, grip_rotation
from .print_assets import load_kit
from .scene import TABLE_Z

_BASKETS = {"left": (0.345, 0.168), "right": (0.345, -0.168)}
_HANDOVER = (0.162, 0.015)
_BARS = {"left": "green_bar", "right": "blue_bar"}
_WEDGE = "green_wedge"
_WIDTH = 0.045


class HandoverScene(ColorSort):
    def description(self):
        result = super().description()
        result.update(
            recipe="alohamini_printed_color_sort_handover_v1",
            basket_xy_m=_BASKETS,
            handover_xy_m=_HANDOVER,
        )
        for entity in self.entities:
            if entity.uid in result["blocks"]:
                result["blocks"][entity.uid]["start_yaw_deg"] = entity.init_rot[2]
        return result


def make_scene(asset_dir, seed, ordinal):
    kit = load_kit(asset_dir, "color-sort-handover")
    rng = np.random.default_rng(np.random.SeedSequence([seed, ordinal]))
    entities = HandoverScene.studio.furniture()
    blocks = []

    def add(uid, color, part, xy, drop, yaw, mass, *, preloaded=False):
        if not preloaded:
            xy = tuple((np.asarray(xy) + rng.uniform(-0.003, 0.003, 2)).tolist())
        hull = np.asarray(kit.mesh(part).convex_hull.vertices)
        blocks.append(Block(uid, color, part, preloaded, xy, drop, hull, mass))
        z = TABLE_Z + (_FLOOR + 0.001 if preloaded else 0.0)
        body = _printed_body(kit, uid, part, xy, _COLORS[color], mass=mass, z=z)
        body.init_rot = [0.0, 0.0, yaw]
        body.attrs.collision_props = CollisionPropertiesCfg(contact_offset=0.0005, rest_offset=0.0)
        entities.append(body)

    for color, side in (("green", "left"), ("blue", "right")):
        x, y = _BASKETS[side]
        entities.append(_printed_body(kit, side + "_basket", "basket", (x, y), (0.89, 0.90, 0.88)))
        preset = (x + 0.064, y)
        add(color + "_example", color, "long_block", preset, preset, 90, 0.080, preloaded=True)
    add("green_bar", "green", "long_block", (0.155, 0.148), (0.308, 0.179), 5, 0.045)
    add("blue_bar", "blue", "long_block", (0.158, -0.082), (0.308, -0.168), -4, 0.045)
    add(_WEDGE, "green", "wedge", (0.155, -0.205), (0.308, 0.128), 3, 0.042)
    return HandoverScene(tuple(entities), tuple(blocks), seed, ordinal, kit.source_hashes)


class HandoverScore:
    """Track grasped objects independently of the controller's intended motion."""

    def __init__(self, world, scene):
        self.world, self.scene = world, scene
        self.contacts = JawContacts(world)
        # The contact sensor uses a separate ID space from the simulator's object IDs.
        self.ids = {b.uid: self.contacts.sensor.get_actor_ids(b.uid).item() for b in scene.blocks}
        self.samples = {b.uid: deque(maxlen=SETTLING_FRAMES) for b in scene.blocks}
        self.simultaneous = 0
        self.right_lift = self.left_lift = 0.0
        self.centre_frames = 0

    @property
    def at_centre(self):
        return self.centre_frames >= SETTLING_FRAMES

    def observe(self):
        raised = {}
        for b in self.scene.blocks:
            pose = _pose(self.world, b.uid)
            self.samples[b.uid].append(pose)
            if not b.preloaded:
                raised[b.uid] = float(_points(pose, b.hull)[:, 2].min() - TABLE_Z)
        held = self.contacts.held_ids
        if all(self.ids[uid] in held[side] and raised[uid] > _RIM for side, uid in _BARS.items()):
            self.simultaneous += 1
        if self.simultaneous < _MIN_RAISED_FRAMES:
            return

        wedge = self.ids[_WEDGE]
        pose = self.samples[_WEDGE][-1]
        if not self.at_centre:
            if wedge in held["right"]:
                self.right_lift = max(self.right_lift, raised[_WEDGE])
            released = (
                self.right_lift >= _RIM
                and wedge not in held["right"]
                and wedge not in held["left"]
                and np.linalg.norm(pose[:2, 3] - _HANDOVER) <= 0.04
                and abs(raised[_WEDGE]) <= 0.002
                and pose[2, 2] > 0.98
            )
            self.centre_frames = self.centre_frames + 1 if released else 0
        elif wedge in held["left"]:
            self.left_lift = max(self.left_lift, raised[_WEDGE])

    def report(self, returned):
        if len(self.samples[_WEDGE]) < SETTLING_FRAMES:
            return {"success": False}
        placements = {}
        for b in self.scene.blocks:
            basket = _pose(self.world, b.side + "_basket")
            placements[b.uid] = _basket_result(list(self.samples[b.uid]), basket, b.hull)
        success = (
            returned["reached"]
            and self.simultaneous >= _MIN_RAISED_FRAMES
            and self.at_centre
            and min(self.left_lift, self.right_lift) >= _RIM
            and all(
                p["inside"] and p["on_basket_floor"] and p["settled"] for p in placements.values()
            )
        )
        return {
            **self.scene.description(),
            "task": "color-sort-handover",
            "success": bool(success),
            "return_to_start": returned,
            "simultaneous_clear_frames": self.simultaneous,
            "wedge_lift_m": {"right": self.right_lift, "left": self.left_lift},
            "table_handover": self.at_centre,
            "placements": placements,
        }


def _transfer(motion, objects, targets, *, to_table=False):
    """Grasp across the 45 mm parallel faces, then align the long axis with the table."""
    rotations = {}
    pickups = {}
    for side, uid in objects.items():
        pose = _pose(motion.world, uid)
        yaw = np.arctan2(pose[1, 0], pose[0, 0])
        rotations[side] = grip_rotation(yaw - np.pi / 2, np.deg2rad(28))
        pickups[side] = pose[:2, 3]

    def move(points, height, seconds):
        motion.move_arms(
            {
                side: (
                    np.array([*xy, TABLE_Z + height]) - rotations[side] @ grip_offset(_WIDTH),
                    rotations[side],
                )
                for side, xy in points.items()
            },
            seconds,
        )

    carry = 0.158
    opened = dict.fromkeys(objects, -0.75)
    motion.set_grippers(opened, 0.25)
    move(pickups, carry, 1.0)
    if objects.get("left") == _WEDGE:
        # A single shoulder arc can sweep the fixed jaw into the wedge's sloping end.
        move(pickups, 0.08, 0.55)
        move(pickups, 0.031, 0.45)
    else:
        move(pickups, 0.031, 0.85)
    motion.set_grippers(dict.fromkeys(objects, closing_angle(_WIDTH, overtravel_m=0.0008)), 0.50)
    motion.hold(0.15)
    move(pickups, carry, 0.90)
    motion.hold(0.15)
    for side in objects:
        rotations[side] = grip_rotation(-np.pi / 2, np.deg2rad(28))
    move(targets, carry, 1.15)
    motion.hold(0.15)
    move(targets, 0.033 if to_table else _RIM + 0.038, 0.75)
    motion.hold(0.12)
    motion.set_grippers(dict.fromkeys(objects, closing_angle(_WIDTH, overtravel_m=-0.003)), 0.45)
    motion.set_grippers(opened, 0.4)
    motion.hold(0.25)
    move(targets, carry, 0.65)


def rollout(world, scene, *, capture=None, viewer=False):
    score = HandoverScore(world, scene)

    def observe():
        score.contacts.update(world)
        score.observe()

    motion = Manipulation(world, capture=capture, viewer=viewer, after_step=observe)
    drops = {b.uid: b.drop_xy for b in scene.blocks}
    motion.hold(0.55)
    phases = {"sort": motion.frames}
    _transfer(motion, _BARS, {side: drops[uid] for side, uid in _BARS.items()})
    motion.return_to_start()
    if score.simultaneous >= _MIN_RAISED_FRAMES:
        phases["right_transfer"] = motion.frames
        _transfer(motion, {"right": _WEDGE}, {"right": _HANDOVER}, to_table=True)
        motion.return_to_start(sides=("right",))
    if score.at_centre:
        phases["left_transfer"] = motion.frames
        _transfer(motion, {"left": _WEDGE}, {"left": drops[_WEDGE]})
    phases["return_to_start"] = motion.frames
    returned = motion.return_to_start()
    motion.hold(0.65)
    return {**score.report(returned), "frames": motion.frames, "phase_frames": phases}

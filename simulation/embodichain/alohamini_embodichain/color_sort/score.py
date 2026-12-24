"""Physical evidence for direct carries and table-supported transfers."""

from collections import deque
from dataclasses import dataclass
from math import ceil

import numpy as np

from ..jaw_contacts import JawContacts
from ..runtime import FPS
from ..scene import TABLE_Z
from .layout import FLOOR, INNER_HALF_XY, OUTER_HALF_XY, RIM, SIDES

SETTLING_FRAMES = ceil(0.35 * FPS)
MIN_CARRY = ceil(0.15 * FPS)


def pose(world, uid):
    return world.objects[uid].get_local_pose(to_matrix=True)[0].detach().cpu().numpy().copy()


def points(transform, hull):
    return hull @ transform[:3, :3].T + transform[:3, 3]


def basket_result(poses, basket_pose, hull):
    """Test every hull vertex over the entire settling window in the physical tray frame."""
    local = np.linalg.inv(basket_pose) @ np.asarray(poses)
    vertices = hull @ local[:, :3, :3].transpose(0, 2, 1) + local[:, None, :3, 3]
    bottom = vertices[:, :, 2].min(axis=1)
    movement = np.linalg.norm(vertices - vertices[:1], axis=2).max()
    margin = np.min(INNER_HALF_XY - np.abs(vertices[:, :, :2]))
    return dict(
        inside=bool(
            margin >= 0 and bottom.min() >= FLOOR - 0.002 and vertices[:, :, 2].max() < RIM
        ),
        on_basket_floor=bool((np.abs(bottom - FLOOR) <= 0.002).all()),
        settled=bool(movement <= 0.002),
        inner_margin_m=float(margin),
        settling_displacement_m=float(movement),
        end_xyz_m=poses[-1][:3, 3].tolist(),
    )


@dataclass
class Carry:
    high_ticks: int = 0
    lift_m: float = 0.0
    over_goal: bool = False
    streak: int = 0

    def update(self, held, bottom, near):
        if not held:
            self.streak = 0
            return
        self.lift_m = max(self.lift_m, float(bottom))
        self.streak = self.streak + 1 if bottom > RIM else 0
        self.high_ticks = max(self.high_ticks, self.streak)
        if bottom > RIM:
            self.over_goal = bool(near and self.streak >= MIN_CARRY)

    @property
    def valid(self):
        return self.high_ticks >= MIN_CARRY and self.over_goal


class SortScore:
    """Only measured contacts, poses and joint feedback contribute to success."""

    def __init__(self, world, scene, *, strict_order=True, require_sync=True):
        self.world = world
        self.scene = scene
        self.strict_order = strict_order
        self.require_sync = require_sync
        self.contacts = JawContacts(world)
        # Sensor IDs have their own namespace, distinct from the scene object indices.
        self.ids = {b.uid: self.contacts.sensor.get_actor_ids(b.uid).item() for b in scene.blocks}
        self.samples = {b.uid: deque(maxlen=SETTLING_FRAMES) for b in scene.blocks}
        self.presets = {
            b.uid: points(pose(world, b.uid), b.hull) for b in scene.blocks if b.preloaded
        }
        self.drift = dict.fromkeys(self.presets, 0.0)
        self.outbound = {b.uid: Carry() for b in scene.loose if b.cross}
        self.inbound = {b.uid: Carry() for b in scene.loose}
        self.staged = set()
        self.rim_gap = dict.fromkeys(self.inbound, np.inf)
        self.lowest = dict.fromkeys(self.inbound, np.inf)
        self.simultaneous = 0
        self.pairs = {
            (a.uid, b.uid): 0
            for a in scene.loose
            for b in scene.loose
            if not a.cross and not b.cross and a.side == "left" and b.side == "right"
        }
        self.paired = set()
        self.free_ticks = dict.fromkeys(self.ids, 0)

    def _at_centre(self, b):
        samples = self.samples[b.uid]
        if self.free_ticks[b.uid] < SETTLING_FRAMES or len(samples) < SETTLING_FRAMES:
            return False
        if np.linalg.norm(samples[-1][:2, 3] - self.scene.handover) > 0.035:
            return False
        vertices = np.array([points(p, b.hull) for p in samples])
        return (
            min(p[2, 2] for p in samples) > 0.98
            and np.abs(vertices[:, :, 2].min(axis=1) - TABLE_Z).max() <= 0.002
            and np.linalg.norm(vertices - vertices[0], axis=2).max() <= 0.002
        )

    def observe(self):
        held = self.contacts.held_ids
        high = set()
        for b in self.scene.blocks:
            uid = b.uid
            obj = pose(self.world, uid)
            self.samples[uid].append(obj)
            pts = points(obj, b.hull)
            free = all(self.ids[uid] not in held[arm] for arm in SIDES)
            self.free_ticks[uid] = self.free_ticks[uid] + 1 if free else 0
            if b.preloaded:
                delta = np.linalg.norm(pts - self.presets[uid], axis=1).max()
                self.drift[uid] = max(self.drift[uid], float(delta))
                continue
            bottom = float(pts[:, 2].min() - TABLE_Z)
            self.lowest[uid] = min(self.lowest[uid], bottom)
            if b.cross and uid not in self.staged:
                carry = self.outbound[uid]
                direct_complete = not self.strict_order or all(
                    self.inbound[p.uid].valid for p in self.scene.loose if not p.cross
                )
                carry.update(
                    direct_complete and self.ids[uid] in held[b.source],
                    bottom,
                    np.linalg.norm(obj[:2, 3] - self.scene.handover) < 0.035,
                )
                if carry.valid and self._at_centre(b):
                    self.staged.add(uid)
                continue
            xy = pts[:, :2] - self.scene.baskets[b.side]
            inside = (np.abs(xy) < INNER_HALF_XY).all()
            carrying = self.ids[uid] in held[b.side]
            self.inbound[uid].update(carrying, bottom, inside)
            if carrying and bottom > RIM:
                high.add(uid)
            overlap = (xy.min(axis=0) < OUTER_HALF_XY).all() and (
                xy.max(axis=0) > -OUTER_HALF_XY
            ).all()
            # The rim is at the top of the tray. A block already through the
            # opening can rock on the floor below it. Test its final footprint
            # separately over the full settling window.
            crossing = not self.inbound[uid].over_goal or pts[:, 2].max() >= TABLE_Z + RIM
            if overlap and not inside and crossing:
                self.rim_gap[uid] = min(self.rim_gap[uid], bottom - RIM)
        for pair in self.pairs:
            if set(pair) <= high:
                self.pairs[pair] += 1
                self.simultaneous += 1
                if self.pairs[pair] >= MIN_CARRY:
                    self.paired.add(pair)
            else:
                self.pairs[pair] = 0

    def report(self, returned):
        checks = {}
        if any(len(window) < SETTLING_FRAMES for window in self.samples.values()):
            return {"success": False}
        for b in self.scene.blocks:
            uid = b.uid
            basket = pose(self.world, b.side + "_basket")
            result = basket_result(list(self.samples[uid]), basket, b.hull)
            result.update(arm=b.side, preloaded=b.preloaded)
            ok = (
                result["inside"]
                and result["settled"]
                and result["on_basket_floor"]
                and self.free_ticks[uid] >= SETTLING_FRAMES
                and self.scene.colors[b.side] == b.color
            )
            if b.preloaded:
                result["max_displacement_m"] = self.drift[uid]
                ok &= self.drift[uid] <= 0.003
            else:
                gap = self.rim_gap[uid]
                carry = self.inbound[uid]
                result.update(
                    carried=carry.valid,
                    held_above_rim_frames=carry.high_ticks,
                    lifted_m=carry.lift_m,
                    table_clearance_min_m=self.lowest[uid],
                    rim_crossing_clearance_m=None if np.isinf(gap) else float(gap),
                )
                ok &= carry.valid and self.lowest[uid] >= -0.003 and 0.006 <= gap < np.inf
                if b.cross:
                    result.update(
                        source_arm=b.source,
                        table_handover=uid in self.staged,
                        first_lift_m=self.outbound[uid].lift_m,
                    )
                    ok &= uid in self.staged
            result["valid"] = bool(ok)
            checks[uid] = result
        # Each required pair needs independent evidence, not just a long first lift.
        pairs = self.paired
        required = min(
            sum(b.side == side and not b.cross for b in self.scene.loose) for side in SIDES
        )
        synced = (
            not self.require_sync
            or not required
            or (required == 1 and bool(pairs))
            or (required == 2 and any(set(p).isdisjoint(q) for p in pairs for q in pairs))
        )
        report = {
            **self.scene.description(),
            "task": self.scene.task,
            "success": bool(
                returned["reached"] and synced and all(c["valid"] for c in checks.values())
            ),
            "return_to_start": returned,
            "simultaneous_clear_frames": self.simultaneous,
            "synchronized": synced,
            "placements": checks,
        }
        if self.outbound:
            report["table_handover"] = self.staged == self.outbound.keys()
        return report

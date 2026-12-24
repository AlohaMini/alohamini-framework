"""Scripted color sorting and table handovers share one scene and evaluator."""

from ..manipulation import Manipulation
from .layout import SIDES, SortOptions, make_scene
from .motion import transfer
from .score import SETTLING_FRAMES, SortScore

__all__ = ["SETTLING_FRAMES", "SortOptions", "SortScore", "make_scene", "rollout"]


def _next(remaining):
    direct = {}
    for b in remaining:
        if not b.cross:
            direct.setdefault(b.source, b)
    if direct:
        return direct
    return {remaining[0].source: remaining[0]}


def rollout(world, scene, *, capture=None, viewer=False):
    score = SortScore(world, scene)

    def observe():
        score.contacts.update(world)
        score.observe()

    motion = Manipulation(world, capture=capture, viewer=viewer, after_step=observe)
    motion.hold(0.55)
    phases = {"sort": motion.frames}
    moves = []
    remaining = list(scene.loose)
    active = set()
    while remaining:
        group = _next(remaining)
        crossing = next(iter(group.values())).cross
        moves.append(dict(start=motion.frames, arms={s: b.uid for s, b in group.items()}))
        goals = {s: scene.handover if crossing else b.drop_xy for s, b in group.items()}
        retire = tuple(s for s in SIDES if s in active and s not in group)
        if crossing:
            source, block = next(iter(group.items()))
            # In a swap each arm makes two transfers with different objects.
            prefix = f"{block.uid}_" if len(score.outbound) > 1 else ""
            phases[f"{prefix}{source}_transfer"] = motion.frames
        if not transfer(motion, group, goals, retire=retire, to_table=crossing):
            break
        active = set(group)
        if crossing:
            # Centre access is exclusive. Require both the handoff and the
            # departing arm's measured return before the receiver enters.
            parked = motion.return_to_start(sides=(source,))
            if not parked["reached"] or block.uid not in score.staged:
                break
            active = {block.side}
            phases[f"{prefix}{block.side}_transfer"] = motion.frames
            moves.append(dict(start=motion.frames, arms={block.side: block.uid}, from_table=True))
            if not transfer(motion, {block.side: block}, {block.side: block.drop_xy}):
                break
        if any(not score.inbound[b.uid].valid for b in group.values()):
            break
        for b in group.values():
            remaining.remove(b)

    phases["return_to_start"] = motion.frames
    returned = motion.return_to_start()
    motion.hold(0.65)
    return {
        **score.report(returned),
        "frames": motion.frames,
        "phase_frames": phases,
        "moves": moves,
    }

"""Fast-RUA dual-arm RPCs backed by the platform motion tools."""

import math
from functools import partial

import numpy as np
from rua_harness.geometry import angle_between, homogeneous, wrap_deg
from rua_harness.motion import driver
from rua_harness.motion.pose import rotation_of
from rua_harness.robot import proxy
from rua_harness.robot.results import ArmStatus, Grip, Homing, Move, Status, TaskInfo, Waited

from alohamini.agents import cells
from alohamini.agents.types import tcp_rotation
from alohamini.simulation.frames import vector

# Platform (forward, left, up) -> Fast-RUA (right, forward, up).
WORLD_FROM_PLATFORM = np.array(
    [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float
)
_WORLD = WORLD_FROM_PLATFORM[:3, :3]
# Both tools point along +X. The AlohaMini wrist camera is on the TCP's -Z side.
_TCP_FROM_HAND = np.diag([1.0, -1.0, -1.0])


def _xyz(point):
    return tuple(round(float(x), 4) for x in point)


def _caught(before, after, goal):
    return (
        before.get("holding") is True
        and goal is not None
        and goal > 0.05
        and after["opening"] < goal - driver.RELEASE_SHORT
        and before.get("width_m") is not None
        and after.get("width_m") is not None
        and after["width_m"] < before["width_m"] + driver.FREE_GAP_M
    )


class Motion:
    """Translate the official gripper frame at the boundary of a robot session."""

    def __init__(self, tools):
        self.tools = tools
        self._offset = getattr(tools.backend, "grasp_offset", None)
        if getattr(tools.backend, "control_point", None) == "tcp":
            self._offset = None
        self.point = "grasp point" if self._offset else "TCP"
        self._asked = {}
        self._resting = {}
        raw = tools.state()
        self._start = {
            arm: self._pose(arm, raw[arm])
            for arm in ("left", "right")
            if raw.get(arm, {}).get("xyz") is not None and raw[arm].get("rotation") is not None
        }

    def dispatch(self, name, args, kwargs):
        handlers = {
            "goto": self._goto,
            "gripper": self._gripper,
            "home": self._home,
            "wait": self._wait,
            "state": self.state,
            "task": self.task,
        }
        if name not in handlers:
            raise proxy.RobotError(f"Unknown motion tool {name!r}")
        try:
            return handlers[name](*args, **kwargs)
        except driver.MotionError as exc:
            raise proxy.RobotError(str(exc)) from exc

    def tcp_to_grasp(self, arm, opening):
        """Report the calibrated offset in the same local axes as rotation_of()."""
        if self._offset is None:
            return np.zeros(3)
        return _TCP_FROM_HAND.T @ self._offset(arm, opening)

    def _pose(self, arm, reading):
        rotation = np.asarray(reading["rotation"], dtype=float)
        point = np.asarray(reading["xyz"], dtype=float)
        if self._offset:
            point = point + rotation @ self._offset(arm, reading["opening"])
        return homogeneous(_WORLD @ rotation @ _TCP_FROM_HAND, _WORLD @ point)

    def _hand(self, arm):
        return self._pose(arm, self.tools.state()[arm])

    def hands(self):
        return {arm: partial(self._hand, arm) for arm in self._start}

    def _check(self, arm):
        driver.check_arm(arm)
        if arm not in self._start:
            raise proxy.NotExecuted(f"{arm} requires calibrated TCP feedback")

    def task(self):
        raw = self.tools.state()
        return TaskInfo(
            instruction=self.tools.instruction,
            step=raw.get("step"),
            step_limit=raw.get("step_limit"),
            start={
                arm: (_xyz(pose[:3, 3]), driver.display_angles(pose[:3, :3]))
                for arm, pose in self._start.items()
            },
            task_name=getattr(self.tools.backend, "task", None),
            point=self.point,
        )

    def state(self):
        raw = self.tools.state()
        arms = {}
        for arm, start in self._start.items():
            reading = raw[arm]
            pose = self._pose(arm, reading)
            goal = reading.get("goal")
            arms[arm] = ArmStatus(
                arm=arm,
                at=_xyz(pose[:3, 3]),
                angles=driver.display_angles(pose[:3, :3]),
                gripper=round(float(reading["opening"]), 3),
                goal=float(reading["opening"] if goal is None else goal),
                holding=reading.get("holding"),
                joints=tuple(round(float(v), 4) for v in reading["joints"]),
                home_dist_m=float(np.linalg.norm(pose[:3, 3] - start[:3, 3])),
                home_turn_deg=math.degrees(angle_between(pose[:3, :3], start[:3, :3])),
                point=self.point,
            )
        return Status(step=raw.get("step"), step_limit=raw.get("step_limit"), arms=arms)

    def _goto(
        self,
        arm,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path="auto",
        dry_run=False,
        contact=False,
        gentle=False,
    ):
        self._check(arm)
        before = self.tools.state()[arm]
        start = self._pose(arm, before)
        goal = start[:3, 3] if xyz is None else vector(xyz, 3, "xyz")
        if by is not None:
            goal = goal + vector(by, 3, "by")
        previous = self._asked.get(arm, driver.display_angles(start[:3, :3]))
        want = tuple(
            old if value is None else float(value)
            for value, old in zip((pitch, yaw, roll), previous, strict=True)
        )
        rotation = rotation_of(*want)
        opening = None if grip is None else driver.parse_opening(grip)
        offset = np.zeros(3)
        if self._offset:
            offset = self._offset(arm, before["opening"] if opening is None else opening)
        tip = _WORLD.T @ goal - (_WORLD.T @ rotation @ _TCP_FROM_HAND) @ offset
        options = dict(
            pitch=want[0],
            yaw=wrap_deg(want[1] - 90),
            roll=wrap_deg(want[2] + 180),
            path=path,
            grip=opening,
            gentle=gentle,
            contact=contact,
        )
        if self._offset:
            options["_pivot_offset"] = offset
        interrupted = ""
        try:
            result = self.tools.goto(arm, tip, dry_run=dry_run, **options)
        except cells.NotExecuted:
            # Ask for the structured refusal. Do not show native frame coordinates to the cell.
            result = self.tools.goto(arm, tip, dry_run=True, **options)
            result["reached"] = False
        except (cells.Blocked, cells.Dropped) as exc:
            interrupted = "Blocked" if isinstance(exc, cells.Blocked) else "Dropped"
            result = self.tools.state()[arm]

        move = Move(
            arm=arm,
            reached=bool(result.get("reached")),
            moved=False,
            target=_xyz(goal),
            target_angles=want,
            at=_xyz(start[:3, 3]),
            angles=driver.display_angles(start[:3, :3]),
            steps=result.get("steps") or 0,
            path=result.get("path", path),
            dry_run=dry_run,
        )
        if dry_run or result.get("executed") is False:
            if "reason" in result:
                # Move.target already contains the requested point in the model frame.
                move.notes.append(result["reason"].partition(" at TCP [")[0])
            if alt := result.get("reachable_alternative"):
                r = tcp_rotation(alt["pitch"], alt["yaw"], alt["roll"])
                at = _WORLD @ (np.asarray(alt["xyz"]) + r @ offset)
                p, y, t = alt["pitch"], wrap_deg(alt["yaw"] + 90), wrap_deg(alt["roll"] - 180)
                move.alternatives.append(f"{_xyz(at)} pitch {p:g} yaw {y:g} roll {t:g}")
            if not dry_run:
                raise proxy.NotExecuted(str(move))
            return move

        self._asked[arm] = want
        self._resting.pop(arm, None)
        actual = self._pose(arm, result)
        move.moved = True
        move.at = _xyz(actual[:3, 3])
        move.angles = driver.display_angles(actual[:3, :3])
        delta = goal - actual[:3, 3]
        error = float(np.linalg.norm(delta))
        move.err_mm = move.lag_mm = 1000 * error
        move.err_deg = math.degrees(angle_between(actual[:3, :3], rotation))
        move.reached = error <= driver.REACH_M and move.err_deg <= driver.REACH_DEG
        move.blocked = error > driver.BLOCK_LAG_M or interrupted == "Blocked"
        move.dropped = result.get("dropped", False) or interrupted == "Dropped"
        if not contact:
            if move.dropped:
                move.halt = "Dropped"
                raise proxy.Dropped(f"{move}\nthe rest of the cell was skipped so you can look")
            if interrupted or error > driver.RAISE_LAG_M or _caught(before, result, opening):
                move.halt = "Blocked"
                raise proxy.Blocked(
                    f"{move}\nthe move ran; the rest of the cell was skipped so you can look"
                )
            if (
                error > driver.OPEN_RAISE_LAG_M
                and goal[2] < start[2, 3]
                and driver.held_way(delta, goal - start[:3, 3]) == "up"
                and before.get("holding") is False
                and result["opening"] >= 0.9
            ):
                self._resting[arm] = round(move.lag_mm)
                move.notes.append("the open fingertips rest on something")
        return move

    def _gripper(self, arm, opening):
        self._check(arm)
        goal = driver.parse_opening(opening)
        before = self.tools.state()[arm]
        rest = self._resting.pop(arm, None) if goal <= 0.05 else None
        result = before if rest else self.tools.gripper(arm, goal)
        width = result.get("width_m")
        grip = Grip(
            arm=arm,
            opening=round(float(result["opening"]), 3),
            holding=result.get("holding"),
            goal=goal,
            width_m=float(width) if width is not None else math.nan,
            steps=result.get("steps") or 0,
            refused=rest is not None,
        )
        if width is None:
            grip.notes.append("finger gap is not calibrated")
        if rest:
            grip.notes.append(
                f"not closed: the last move ended {rest} mm short with the open fingertips "
                "resting on something; to close here anyway, close again"
            )
        if rest or _caught(before, result, goal):
            grip.halt = "Blocked"
            raise proxy.Blocked(f"{grip}\nthe rest of the cell was skipped so you can look")
        return grip

    def _home(self, arm="both"):
        sides = ("left", "right") if arm in ("both", "all", None) else (arm,)
        for side in sides:
            self._check(side)
        before = self.state()
        result = self.tools.home("both" if len(sides) == 2 else arm)
        status = self.state()
        for side in sides:
            self._asked.pop(side, None)
            self._resting.pop(side, None)
        return Homing(
            arms={
                side: (1000 * status[side].home_dist_m, status[side].home_turn_deg)
                for side in sides
            },
            steps=result.get("steps") or 0,
            dropped=any(
                before[side].holding is True and status[side].holding is False for side in sides
            ),
        )

    def _wait(self, n):
        backend = self.tools.backend
        fps = getattr(backend, "control_fps", None) or backend.action_contract()["control_fps"]
        self.tools.wait(n)
        return Waited(steps=n, step_s=1 / fps)

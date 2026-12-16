"""Select a bundled Fast-RUA program or generate a layout-specific demonstration."""

from pathlib import Path

from alohamini.agents.structured import target

from . import tangram
from .agent import _CLOSED, _OPEN, _pose
from .manipulation import Manipulation
from .runtime import open_world
from .scene import make_scene

_PROGRAMS = {"reach": "reach.py", "push": "push.py", "color-sort": "color_sort.py"}


class DemonstrationFailed(RuntimeError):
    """No successful teacher trajectory for this layout."""


class _Teacher(Manipulation):
    """Run the same quantized TCP and jaw commands the public tools will receive."""

    def __init__(self, world):
        super().__init__(world)
        self.turns = []
        self.last_action = 0

    def _wait_until_now(self):
        # The interactive backend already performs the initial settling ticks.
        if self.turns and self.frames > self.last_action:
            self.turns[-1].append(f"robot.wait({self.frames - self.last_action})")
        self.last_action = self.frames

    def pick_place(self, *args, **kwargs):
        self._wait_until_now()
        self.turns.append([])
        return super().pick_place(*args, **kwargs)

    def _move(self, side, tip, rotation, seconds):
        self._wait_until_now()
        pose = target(tip, rotation)
        pose["xyz"] = [round(value, 6) for value in pose["xyz"]]
        for name in ("roll", "pitch", "yaw"):
            angle = round(pose[name], 4)
            pose[name] = int(angle) if angle.is_integer() else angle
        self.move_arms({side: _pose(**pose)}, seconds)
        fields = ", ".join(f"{key}={value!r}" for key, value in pose.items())
        self.turns[-1].append(f"robot.move_arms({{{side!r}: dict({fields})}}, {seconds})")
        self.last_action = self.frames

    def _gripper(self, side, angle, seconds):
        self._wait_until_now()
        opening = round((angle - _CLOSED) / (_OPEN - _CLOSED), 6)
        self.set_grippers({side: _CLOSED + opening * (_OPEN - _CLOSED)}, seconds)
        self.turns[-1].append(f"robot.set_grippers({{{side!r}: {opening}}}, {seconds})")
        self.last_action = self.frames

    def return_to_start(self, sides=("left", "right")):
        self._wait_until_now()
        arm = "both" if len(sides) == 2 else sides[0]
        self.turns.append([f"robot.home({arm!r})"])
        result = super().return_to_start(sides)
        self.last_action = self.frames
        return result


def demonstration(task: str, seed: int, asset_dir: Path | None = None) -> Path | list[str]:
    """Return a bundled program path or tangram cells to replay on a fresh scene."""
    if task in _PROGRAMS:
        return Path(__file__).with_name("assets") / "experts" / _PROGRAMS[task]
    if task != "tangram":
        choices = ", ".join((*_PROGRAMS, "tangram"))
        raise ValueError(f"No demonstration for {task!r}. Choose from {choices}.")
    scene = make_scene(task, seed, 0, asset_dir)
    with open_world(scene) as world:
        teacher = _Teacher(world)
        try:
            report = tangram._assemble(world, scene, teacher)
        except ValueError as exc:
            raise DemonstrationFailed(f"Teacher could not execute seed {seed}: {exc}") from exc
        if not report["success"]:
            raise DemonstrationFailed(f"Teacher failed the task check for seed {seed}")
        teacher._wait_until_now()
        # The kernel echoes the last expression. Session feedback already includes state.
        return ["\n".join([*turn[:-1], f"_ = {turn[-1]}"]) for turn in teacher.turns]

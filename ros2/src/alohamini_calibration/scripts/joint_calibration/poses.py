"""Relative samples around an operator-selected reference. Never absolute targets."""

from dataclasses import dataclass

import numpy as np

from .solver import ARM


@dataclass(frozen=True)
class Pose:
    label: str
    delta_deg: tuple
    validation: bool = False

    def target(self, anchor):
        return np.array([anchor[n] for n in ARM]) + np.radians(self.delta_deg)


def schedule():
    # Complementary signs distinguish joint biases from a fixed mount offset.
    for i, name in enumerate(ARM):
        for angle in (-7, -14, 7, 14):
            delta = [0] * len(ARM)
            delta[i] = angle
            yield Pose(f"{name.removeprefix('right_')} {angle:+d} deg", tuple(delta))
    for axis in range(6):
        for sign in (1, -1):
            pattern = np.roll([9, -6, 8, 4, -11, 7], axis) * sign
            yield Pose("Combined", tuple(pattern.tolist()))
    # Held-out combinations, deliberately different from the fitting patterns.
    for axis in range(6):
        for sign in (1, -1):
            pattern = np.roll([6, 8, -9, 12, -5, -8], axis) * sign
            yield Pose("Check", tuple(pattern.tolist()), validation=True)

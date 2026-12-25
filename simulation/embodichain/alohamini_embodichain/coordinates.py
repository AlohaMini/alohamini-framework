"""Map a fixed-base simulation to the robot's reference-calibrated Host fields."""

from dataclasses import asdict

import numpy as np

from alohamini.calibration.encoder import EncoderCalibration
from alohamini.calibration.reference import side_calibration
from alohamini.datasets.record import state_names
from alohamini.model.joint_spec import ModelJointSpecification

_BASE = ("x.vel", "y.vel", "theta.vel")
_HEIGHT = "lift_axis.height_mm"


def _command(units, tick):
    # The Host truncates to an integer. A boundary represented in float32 can
    # round downward, in which case store the centre of that same tick's bin.
    value = np.float32(units.from_tick(tick))
    if units.to_tick(float(value)) != tick:
        value = np.float32((units.from_tick(tick) + units.from_tick(tick + 1)) / 2)
    if units.to_tick(float(value)) != tick:
        raise ValueError("Host command does not round-trip through float32")
    return value


class HostCoordinates:
    """Use model-defined reference encoders, independent of device homing offsets."""

    def __init__(self, model, joints, height_m=None):
        spec = ModelJointSpecification.from_model(model)
        if set(joints) != spec.joints.keys():
            raise ValueError("Expected the model's complete named joint vector")
        names = state_names(model)
        self.feature = dict(dtype="float32", shape=[len(names)], names=names)
        self.fixed = dict.fromkeys(_BASE, 0.0)
        self.lift = tuple(joints).index("vertical_move")
        lift_row = spec.joints["vertical_move"]
        self.lift_limits = (float(lift_row.lower), float(lift_row.upper))
        self.height_m = height_m
        if height_m is not None:
            if not self.lift_limits[0] <= height_m <= self.lift_limits[1]:
                raise ValueError("Lift target outside model travel")
            self.fixed[_HEIGHT] = height_m * 1000
        codes, references = {}, {}
        for side in ("left", "right"):
            motors = [
                m for m in spec.model.actuators if m.bus == side and m.name.startswith("arm_")
            ]
            # Only the reference ticks and ranges enter normalized units. The
            # physical encoder's unknown Home reading cancels after calibration.
            arm, ticks, _ = side_calibration(
                spec, side, motors, {m.name: 2047 for m in motors}, leader=False
            )
            codes.update(arm)
            references.update(ticks)

        self.arms = []
        profiles = {}
        for i, name in enumerate(joints):
            if name == "vertical_move":
                continue
            row = spec.joints[name]
            motor = row.host_field.removesuffix(".pos")
            normalization = "range_0_100" if motor.endswith("_gripper") else "range_m100_100"
            units = codes[motor].position_units(normalization)
            encoder = EncoderCalibration(
                spec.descriptor["ticks_per_revolution"],
                references[motor],
                row.reference,
                row.direction,
                position_min_rad=row.lower,
                position_max_rad=row.upper,
            )
            self.arms.append((i, row, encoder, units))
            profiles[row.host_field] = dict(
                joint=name,
                encoder=asdict(encoder),
                units=asdict(units),
                command_limits_rad=row.command_limits,
            )
        if set(names) != profiles.keys() | self.fixed.keys() | {_HEIGHT}:
            raise ValueError("Host and simulation fields differ")
        self.description = dict(
            arm_signature=spec.arm_signature,
            arms=profiles,
            fixed_targets=self.fixed,
            base_velocity_units=["m/s", "m/s", "deg/s"],
            lift_unit="mm",
            lift_limits_mm=[v * 1000 for v in self.lift_limits],
            drive_target="reference_encoder_ticks",
        )

    def velocity_limits(self, limits, fps):
        """A control interval can traverse only a whole number of encoder ticks."""
        speed = np.array(limits, dtype=float, copy=True)
        for i, _, encoder, _ in self.arms:
            step = fps * encoder.joint_period_rad / encoder.ticks_per_revolution
            speed[i] = np.floor(speed[i] / step) * step
        return speed

    def _ticks(self, target):
        if not np.isfinite(target).all():
            raise ValueError("Nonfinite joint vector")
        if self.height_m is not None:
            if target[self.lift] != np.float32(self.height_m):
                raise ValueError("Fixed lift target changed during the episode")
        else:
            lo, hi = self.lift_limits
            if not np.float32(lo) <= target[self.lift] <= np.float32(hi):
                raise ValueError(f"Lift target outside [{lo}, {hi}] m")
        for i, row, encoder, units in self.arms:
            goal = float(target[i])
            lo, hi = row.command_limits
            if not float(np.float32(lo)) <= goal <= float(np.float32(hi)):
                raise ValueError(f"{row.name} command outside [{lo}, {hi}] rad")
            tick = encoder.position_to_tick(goal)
            # At a limit the nearest tick may lie outside the allowed arc.
            decoded = encoder.position_from_tick(tick)
            if not lo <= decoded <= hi:
                tick += encoder.direction if decoded < lo else -encoder.direction
            if not units.range_min <= tick <= units.range_max:
                raise ValueError(f"{row.name} command exceeds reference encoder range")
            yield i, row, encoder, units, tick

    def drive_target(self, target):
        """Apply the Host resolution before simulating contacts and recording the frame."""
        positions = np.array(target, dtype=np.float32, copy=True)
        for i, _, encoder, _, tick in self._ticks(target):
            positions[i] = encoder.position_from_tick(tick)
        return positions

    def frame(self, state, target):
        if not np.isfinite(state).all():
            raise ValueError("Nonfinite joint vector")
        action = {**self.fixed, _HEIGHT: float(target[self.lift]) * 1000}
        feedback = {**self.fixed, _HEIGHT: float(state[self.lift]) * 1000}
        for i, row, encoder, units, tick in self._ticks(target):
            action[row.host_field] = _command(units, tick)
            feedback[row.host_field] = units.from_tick(encoder.position_to_tick(float(state[i])))
        names = self.feature["names"]
        return {
            "observation.state": np.array([feedback[k] for k in names], dtype=np.float32),
            "action": np.array([action[k] for k in names], dtype=np.float32),
            "simulation.qpos": state,
            "simulation.target": target,
        }

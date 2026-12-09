"""Replay timestamped real joint targets in simulation and compare physical feedback."""

import csv
from dataclasses import dataclass

import numpy as np

from alohamini.calibration.joint_space import StandardJointSpace

from .runtime import MODEL, PHYSICS_HZ, open_world


@dataclass
class Trace:
    names: tuple
    time: np.ndarray
    target: np.ndarray
    measured: np.ndarray


def read_trace(path, phase):
    space = StandardJointSpace.from_model(MODEL)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        if not {"phase", "elapsed_s", "frame_fault"} <= fields:
            raise ValueError("Trace needs phase, elapsed_s and frame_fault")
        names = tuple(
            n
            for n, j in space.joints.items()
            if j.unit == "rad" and f"{n}.target_rad" in fields and f"{n}.actual_rad" in fields
        )
        pairs = {n + suffix for n in names for suffix in (".target_rad", ".actual_rad")}
        recorded = {k for k in fields if k.endswith((".target_rad", ".actual_rad"))}
        if not names or pairs != recorded:
            raise ValueError("Expected matched, named URDF target_rad/actual_rad columns")
        rows = []
        ended = False
        for row in reader:
            if row["phase"] != phase:
                if rows:
                    ended = True
                continue
            if ended:
                raise ValueError(f"Phase {phase!r} appears in multiple intervals")
            if int(row["frame_fault"]) != 0:
                raise ValueError(f"Faulted feedback in phase {phase!r}")
            rows.append(
                [float(row["elapsed_s"])]
                + [float(row[n + ".target_rad"]) for n in names]
                + [float(row[n + ".actual_rad"]) for n in names]
            )
    if len(rows) < 2:
        raise ValueError(f"Phase {phase!r} needs at least two readings")
    data = np.asarray(rows)
    t = data[:, 0] - data[0, 0]
    if not np.isfinite(data).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected finite readings with strictly increasing timestamps")
    target, measured = np.hsplit(data[:, 1:], 2)
    for col, name in enumerate(names):
        lo, hi = space.joints[name].position_limits
        if not (
            lo <= measured[0, col] <= hi
            and (target[:, col] >= lo).all()
            and (target[:, col] <= hi).all()
        ):
            raise ValueError(f"{name} initial position or target exceeds the model limits")
    return Trace(names, t, target, measured)


def compare_trace(path, phase):
    trace = read_trace(path, phase)
    initial = dict(zip(trace.names, trace.measured[0], strict=True))
    with open_world(initial=initial) as world:
        descriptor = world.space.descriptor
        indices = [world.names.index(n) for n in trace.names]
        target = world.joints()
        steps = int(np.ceil(trace.time[-1] * PHYSICS_HZ))
        ticks = np.arange(steps + 1) / PHYSICS_HZ
        # At each physics tick only the latest command already observed is available.
        last = np.searchsorted(trace.time, ticks[:-1], side="right") - 1
        positions = [target[indices].copy()]
        for row in last:
            target[indices] = trace.target[row]
            world.command(target)
            world.sim.update(step=1, render_final_step=False)
            positions.append(world.joints()[indices])
    simulation = np.column_stack([np.interp(trace.time, ticks, v) for v in np.asarray(positions).T])
    errors = np.rad2deg(simulation - trace.measured)
    return dict(
        model=MODEL,
        asset_revision=descriptor["asset_revision"],
        model_sha256=descriptor["model_sha256"],
        scene="fixed_base_robot_only",
        drives="AlohaMiniCfg",
        phase=phase,
        samples=len(trace.time),
        duration_s=float(trace.time[-1]),
        physics_hz=PHYSICS_HZ,
        time_basis="elapsed_s",
        command_hold="previous_sample",
        max_sample_interval_s=float(np.diff(trace.time).max()),
        joints={
            n: dict(
                rmse_deg=float(np.sqrt(np.mean(col**2))),
                max_abs_deg=float(np.max(np.abs(col))),
                measured_travel_deg=float(np.rad2deg(np.ptp(measured))),
            )
            for n, col, measured in zip(trace.names, errors.T, trace.measured.T, strict=True)
        },
    )

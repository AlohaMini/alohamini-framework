"""Neso dual-arm scene-frame tools over a chat-completions gateway."""

import numpy as np

from alohamini.agents.structured import (
    ARMS,
    GRIP,
    XYZ,
    StructuredAgent,
    euler,
    fields,
    grip,
    move,
    target,
    tool,
)
from alohamini.simulation.frames import rotation_rpy


def _motion(relative):
    delta = "_delta" if relative else ""
    return fields(
        {
            f"{arm}_eef_{field}{delta}{suffix}": XYZ
            for arm in ARMS
            for field, suffix in (("position", ""), ("rotation", "_deg"))
        },
        minimum=1,
    )


def _state(robot):
    result = {}
    for arm in ARMS:
        pose = robot[arm]
        result[f"{arm}_eef_position"] = pose["xyz"]
        result[f"{arm}_eef_rotation_deg"] = (
            euler(pose["rotation"]) if pose["rotation"] is not None else None
        )
        result[f"{arm}_gripper"] = pose["opening"]
    for key in ("lift_m", "lift_limits_m", "base_vel"):
        if key in robot:
            result[key] = robot[key]
    return result


class Neso(StructuredAgent):
    instructions = (
        "Use fixed-axis XYZ Euler angles in degrees. Omitted components keep their "
        "measured values. A relative rotation multiplies the measured rotation from the left."
    )
    definitions = (
        tool("get_environment_info", "Read the robot and scene frame."),
        tool("init", "Read the initial environment and observation. The scene is already open."),
        tool("get_observation", "Read the current poses, grippers and pictures."),
        tool("move_to", "Move to an absolute TCP pose.", _motion(False)),
        tool("move_by", "Move relative to the measured entry pose.", _motion(True)),
        tool(
            "set_gripper",
            "Set named grippers.",
            fields({f"{arm}_gripper": GRIP for arm in ARMS}, minimum=1),
        ),
    )

    def execute(self, name, args, tools):
        info = {
            "arms": list(ARMS),
            "frame": "scene",
            "description": tools.backend.describe(),
            "cameras": list(tools.views),
        }
        if name == "get_environment_info":
            return info
        if name in ("move_to", "move_by"):
            relative = name == "move_by"
            suffix = "_delta" if relative else ""
            poses = {}
            state = tools.backend.state()
            for arm in ARMS:
                key = f"{arm}_eef_position{suffix}"
                angle = f"{arm}_eef_rotation{suffix}_deg"
                if key not in args and angle not in args:
                    continue
                xyz, rotation = state[arm]["xyz"], state[arm]["rotation"]
                if xyz is None or rotation is None:
                    raise ValueError("Calibrated TCP required")
                if key in args:
                    xyz = np.add(xyz, args[key]) if relative else args[key]
                if angle in args:
                    matrix = rotation_rpy(np.deg2rad(args[angle]))
                    rotation = matrix @ rotation if relative else matrix
                poses[arm] = target(xyz, rotation)
            move(tools, poses)
        elif name == "set_gripper":
            grip(tools, {key.removesuffix("_gripper"): value for key, value in args.items()})
        elif name not in ("init", "get_observation"):
            raise ValueError("Unknown Neso action")
        else:
            tools.refresh()
        observation = {"state": _state(tools.dispatch("state", [], {}))}
        if name == "init":
            return {"environment_info": info, "observation": observation}
        if name == "get_observation":
            return observation
        return {"task_success": tools.backend.verdict()["success"], "observation": observation}

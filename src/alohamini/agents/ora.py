"""ORA direct tools. Targets refer to the AlohaMini URDF TCP."""

import numpy as np

from alohamini.agents.structured import (
    ARMS,
    GRIP,
    XYZ,
    StructuredAgent,
    fields,
    grip,
    move,
    target,
    tool,
)
from alohamini.kinematics.arm import quaternion_to_matrix
from alohamini.simulation.frames import rotation_axis


def _targets(schema):
    return fields({"targets": fields({arm: schema for arm in ARMS}, minimum=1)}, ["targets"])


_POSE = fields(
    {
        "position_mode": {"enum": ["hold_current", "absolute", "delta"]},
        "position_m": XYZ,
        "translation_m": XYZ,
        "position_frame": {"enum": ["world", "end_effector"]},
        "orientation_mode": {"enum": ["hold_current", "absolute_quaternion", "axis_angle_delta"]},
        "orientation_xyzw": dict(XYZ, minItems=4, maxItems=4),
        "rotation_axis": {"enum": ["x", "y", "z"]},
        "rotation_angle_deg": {"type": "number"},
        "orientation_frame": {"enum": ["world", "end_effector"]},
    },
    ["position_mode", "orientation_mode"],
)


def _pose(pose, command):
    xyz, rotation = pose["xyz"], pose["rotation"]
    if xyz is None or rotation is None:
        raise ValueError("Calibrated TCP required")
    position = command.get("position_mode", "absolute")
    orientation = command.get("orientation_mode", "hold_current")
    keys = {
        "absolute": {"position_m"},
        "hold_current": set(),
        "delta": {"translation_m", "position_frame"},
    }[position]
    keys.update(
        {
            "absolute_quaternion": {"orientation_xyzw"},
            "hold_current": set(),
            "axis_angle_delta": {"rotation_axis", "rotation_angle_deg", "orientation_frame"},
        }[orientation]
    )
    if set(command) - {"position_mode", "orientation_mode"} != keys:
        raise ValueError("Provide only the fields required for the selected pose modes")
    if position == "absolute":
        xyz = command["position_m"]
    elif position == "delta":
        offset = command["translation_m"]
        if command["position_frame"] == "end_effector":
            offset = np.dot(rotation, offset)
        xyz = np.add(xyz, offset)
    if orientation == "absolute_quaternion":
        rotation = quaternion_to_matrix(command["orientation_xyzw"])
    elif orientation == "axis_angle_delta":
        axis = np.eye(3)["xyz".index(command["rotation_axis"])]
        delta = rotation_axis(axis, np.deg2rad(command["rotation_angle_deg"]))
        rotation = delta @ rotation if command["orientation_frame"] == "world" else rotation @ delta
    return target(xyz, rotation)


class Ora(StructuredAgent):
    instructions = (
        "Use move_to for translation. For move_pose use position_m for absolute, "
        "translation_m and position_frame for delta. Use xyzw quaternions or axis "
        "and angle in degrees with orientation_frame."
    )
    definitions = (
        tool(
            "observe",
            "Read selected current cameras.",
            fields(
                {
                    "views": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "uniqueItems": True,
                    }
                }
            ),
        ),
        tool(
            "move_to",
            "Translate while holding measured orientation.",
            _targets(fields({"position_m": XYZ}, ["position_m"])),
        ),
        tool("move_pose", "Set absolute or relative TCP poses.", _targets(_POSE)),
        tool("set_gripper", "Open or close named grippers.", _targets(GRIP)),
        tool(
            "return_home",
            "Return named arms to the episode's initial pose.",
            fields(
                {
                    "arms": {
                        "type": "array",
                        "items": {"enum": list(ARMS)},
                        "minItems": 1,
                        "maxItems": 2,
                        "uniqueItems": True,
                    }
                },
                ["arms"],
            ),
        ),
        tool(
            "wait_ticks",
            "Wait the indicated control ticks.",
            fields({"ticks": {"type": "integer", "minimum": 1, "maximum": 20}}, ["ticks"]),
        ),
        tool(
            "finish_episode",
            "End this attempt.",
            fields(
                {
                    "outcome": {"enum": ["success", "give_up", "abort"]},
                    "reason": {"type": "string"},
                },
                ["outcome", "reason"],
            ),
        ),
    )

    def execute(self, name, args, tools):
        if name == "observe":
            return tools.dispatch("look", [args.get("views", "all")], {})
        if name == "wait_ticks":
            return tools.dispatch("wait", [args["ticks"]], {})
        if name == "return_home":
            return tools.dispatch(
                "home", ["both" if len(args["arms"]) == 2 else args["arms"][0]], {}
            )
        if name == "set_gripper":
            return grip(tools, args["targets"])
        if name not in ("move_to", "move_pose"):
            raise ValueError("Unknown ORA action")
        state = tools.backend.state()
        return move(tools, {arm: _pose(state[arm], item) for arm, item in args["targets"].items()})

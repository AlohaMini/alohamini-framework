"""Gateway agents whose actions are data, with no Python execution."""

import json
import math

import numpy as np

from alohamini.agents.gateway import GatewayAgent
from alohamini.agents.runtime import Decision

ARMS = ("left", "right")
XYZ = {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}
GRIP = {"enum": ["open", "close"]}


def fields(properties=None, required=(), *, minimum=0):
    return dict(
        type="object",
        properties=properties or {},
        required=list(required),
        additionalProperties=False,
        minProperties=minimum,
    )


def tool(name, description, parameters=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters or fields(),
        },
    }


def euler(rotation):
    """Inverse of Rz(yaw) Ry(pitch) Rx(roll). Fix roll at zero at gimbal lock."""
    if rotation is None:
        raise ValueError("Calibrated TCP orientation required")
    r = np.asarray(rotation, float)
    horizontal = math.hypot(r[0, 0], r[1, 0])
    pitch = math.atan2(-r[2, 0], horizontal)
    if horizontal < 1e-7:
        roll, yaw = 0.0, math.atan2(-r[0, 1], r[1, 1])
    else:
        roll, yaw = math.atan2(r[2, 1], r[2, 2]), math.atan2(r[1, 0], r[0, 0])
    return np.rad2deg([roll, pitch, yaw]).tolist()


def target(xyz, rotation):
    roll, pitch, yaw = euler(rotation)
    return {"xyz": np.asarray(xyz).tolist(), "roll": roll, "pitch": pitch, "yaw": yaw - 90}


def move(tools, poses):
    if len(poses) == 1:
        arm, pose = next(iter(poses.items()))
        return tools.dispatch("goto", [arm], pose)
    return tools.dispatch("move_arms", [poses], {})


def grip(tools, targets):
    if len(targets) == 1:
        arm, value = next(iter(targets.items()))
        return tools.dispatch("gripper", [arm, value], {})
    return tools.dispatch("set_grippers", [{k: int(v == "open") for k, v in targets.items()}], {})


class StructuredAgent(GatewayAgent):
    def prompt(self, tools):
        self.tools = list(self.definitions)
        if "estimate_3d" in tools.handlers:
            self.tools.append(
                tool(
                    "estimate_3d",
                    "Approximate 3D from monocular RGB. Supply a pixel xy or an object target. "
                    "Scale can be inaccurate.",
                    fields(
                        {
                            "cam": {"enum": list(tools.views)},
                            "xy": dict(XYZ, minItems=2, maxItems=2),
                            "target": {"type": "string"},
                        },
                        ["cam"],
                        minimum=2,
                    ),
                )
            )
        if tools.skills:
            self.tools.append(
                tool(
                    "run_policy",
                    tools.skills.describe(),
                    fields({"name": {"enum": list(tools.skills.entries)}}, ["name"]),
                )
            )
        mode = (
            "Simultaneous commands supported."
            if "move_arms" in tools.handlers
            else "Use one arm per call."
        )
        return (
            f"{tools.backend.describe()}\n{mode} Cameras: {', '.join(tools.views)}. "
            "Use one tool call per turn. Images follow each tool response. "
            "Positions are URDF TCP coordinates in metres in the shared scene frame. "
            "rotation is the measured TCP-to-scene rotation matrix. "
            "Opening runs from 0 closed to 1 open. " + self.instructions
        )

    def decide(self, session):
        text, name, args = self.ask(session)
        if name is None:
            return Decision(text=text, finish=True, status="answer")
        schema = next(
            (t["function"]["parameters"] for t in self.tools if t["function"]["name"] == name), None
        )
        if schema is None:
            raise ValueError(f"Unknown agent action {name}")
        from jsonschema import Draft7Validator

        error = next(Draft7Validator(schema).iter_errors(args), None)
        if error:
            raise ValueError(f"{name}: {error.message}")
        function = {"name": name, "arguments": json.dumps(args, allow_nan=False)}
        if name == "finish_episode":
            return Decision(
                text=args["reason"], finish=True, status=args["outcome"], function=function
            )
        return Decision(text=text, function=function)

    def invoke(self, function, tools):
        args = json.loads(function["arguments"])
        if function["name"] in ("run_policy", "estimate_3d"):
            return tools.dispatch(function["name"], [], args)
        return self.execute(function["name"], args, tools)

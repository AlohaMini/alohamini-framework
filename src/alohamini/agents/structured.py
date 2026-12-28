"""Gateway agents whose actions are data, with no Python execution."""

import json

import numpy as np

from alohamini.agents.gateway import GatewayAgent
from alohamini.agents.host_prompt import HOST_READ_ONLY_NOTE, HOST_SAFETY_RULES
from alohamini.agents.runtime import Decision
from alohamini.agents.types import euler as euler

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
        if "set_lift" in tools.handlers:
            self.tools.append(
                tool(
                    "set_lift",
                    "Move the vertical lift column to absolute height_m (metres).",
                    fields(
                        {
                            "height_m": {"type": "number"},
                            "seconds": {"type": "number", "exclusiveMinimum": 0},
                            "dry_run": {"type": "boolean"},
                        },
                        ["height_m"],
                    ),
                )
            )
        if "move_base" in tools.handlers:
            base_params = fields(
                {
                    "vx": {"type": "number"},
                    "vy": {"type": "number"},
                    "vtheta_deg": {"type": "number"},
                    "duration_s": {"type": "number", "exclusiveMinimum": 0},
                    "dry_run": {"type": "boolean"},
                },
                minimum=1,
            )
            base_params["anyOf"] = [
                {"required": ["vx"]},
                {"required": ["vy"]},
                {"required": ["vtheta_deg"]},
            ]
            self.tools.append(
                tool(
                    "move_base",
                    "Drive the omnidirectional mobile base at body-frame (vx, vy, vtheta_deg) "
                    "for duration_s then stop cleanly.",
                    base_params,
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
        is_read_only = hasattr(tools.backend, "_motion") and not tools.backend._motion
        whole_body = [name for name in ("set_lift", "move_base") if name in tools.handlers]
        if whole_body and is_read_only:
            whole_body_note = (
                f" Whole-body dry-run checks available: {', '.join(whole_body)}"
                " (dry_run=true only)."
            )
        elif whole_body:
            whole_body_note = f" Whole-body tools available: {', '.join(whole_body)}."
        else:
            whole_body_note = ""
        if hasattr(tools.backend, "_motion"):
            host_rules = (
                f"\n{HOST_SAFETY_RULES}" if tools.backend._motion else f"\n{HOST_READ_ONLY_NOTE}"
            )
        else:
            host_rules = ""
        return (
            f"{tools.backend.describe()}{host_rules}\n{mode}{whole_body_note} "
            f"Cameras: {', '.join(tools.views)}. "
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
        if function["name"] == "set_lift":
            kw = {k: args[k] for k in ("seconds", "dry_run") if k in args}
            return tools.dispatch("set_lift", [args["height_m"]], kw)
        if function["name"] == "move_base":
            kw = {k: args[k] for k in ("duration_s", "dry_run") if k in args}
            return tools.dispatch(
                "move_base",
                [args.get("vx", 0.0), args.get("vy", 0.0), args.get("vtheta_deg", 0.0)],
                kw,
            )
        return self.execute(function["name"], args, tools)

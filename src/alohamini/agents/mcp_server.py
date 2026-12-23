"""Stdio MCP server exposing single-step AlohaMini tools over one persistent session.

Uses JSON-RPC 2.0 over newline-delimited stdio with zero extra dependencies so
external multimodal/coding agents (Skydive, Claude, Codex, etc.) can inspect
cameras and issue whole-body actions step by step without reconnecting Host.
"""

from __future__ import annotations

import base64
import io
import json
import sys
from typing import Any

from PIL import Image

from alohamini.agents.cells import NotExecuted, NotFound, RobotError
from alohamini.agents.host_prompt import build_host_control_prompt

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")


def _jpeg_base64(rgb, *, quality: int = 85) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _json_text(payload: Any) -> dict[str, Any]:
    return {"type": "text", "text": json.dumps(payload, ensure_ascii=False, allow_nan=False)}


class AlohaMiniMcpServer:
    """Stateful single-step MCP tool dispatcher bound to one RobotTools session."""

    def __init__(self, tools, *, backend_name: str, allow_motion: bool):
        self.tools = tools
        self.backend_name = backend_name
        self.allow_motion = bool(allow_motion) if backend_name == "host" else True

    def _action_contract(self) -> dict[str, Any] | None:
        return (
            self.tools.backend.action_contract()
            if hasattr(self.tools.backend, "action_contract")
            else None
        )

    def _frame(self) -> str:
        contract = self._action_contract()
        return (contract or {}).get("frame") or (
            "base_link" if self.backend_name == "host" else "world"
        )

    def _instructions(self) -> str:
        return build_host_control_prompt(
            self.tools,
            backend_name=self.backend_name,
            allow_motion=self.allow_motion,
            tool_names=[item["name"] for item in self.tool_definitions()],
        )

    def tool_definitions(self) -> list[dict[str, Any]]:
        handlers = self.tools.handlers
        frame = self._frame()
        arm_pose_schema = {
            "type": "object",
            "properties": {
                "xyz": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": (
                        f"Absolute target [x, y, z] in metres "
                        f"({frame}: +X forward, +Y left, +Z up)."
                    ),
                },
                "pitch": {
                    "type": "number",
                    "description": "TCP pitch in degrees (90 = straight down).",
                },
                "yaw": {"type": "number", "description": "TCP yaw in degrees."},
                "roll": {"type": "number", "description": "TCP roll in degrees."},
            },
            "required": ["xyz"],
            "additionalProperties": False,
        }
        defs: list[dict[str, Any]] = [
            {
                "name": "get_robot_info",
                "description": (
                    f"Read backend description, {frame} frame, cameras, "
                    "motion mode and available skills."
                ),
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "get_state",
                "description": (
                    "Read live arm TCP poses, joint angles, gripper openings, "
                    "lift height and base velocity."
                ),
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "look",
                "description": (
                    "Capture fresh RGB image(s) from one or all cameras "
                    "and return them as inline JPEG images."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "cams": {
                            "description": "Camera name ('head'), list of names, or 'all'.",
                            "default": "all",
                        },
                        "grid": {"type": "boolean", "default": False},
                        "tile": {"type": "boolean", "default": False},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "move_arm",
                "description": (
                    "Move one arm ('left' or 'right') to absolute xyz or by "
                    f"relative offset [dx, dy, dz] in {frame} metres."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "arm": {"type": "string", "enum": ["left", "right"]},
                        "xyz": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                        },
                        "by": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                            "description": "Relative offset [dx, dy, dz] in metres.",
                        },
                        "pitch": {"type": "number"},
                        "yaw": {"type": "number"},
                        "roll": {"type": "number"},
                        "dry_run": {"type": "boolean", "default": False},
                    },
                    "required": ["arm"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "set_gripper",
                "description": (
                    "Open or close left and/or right gripper "
                    "('open', 'close', or 0.0 closed .. 1.0 open)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "left": {"description": "'open', 'close', or float in [0, 1]."},
                        "right": {"description": "'open', 'close', or float in [0, 1]."},
                        "seconds": {"type": "number"},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "home",
                "description": (
                    "Return selected arm(s) to the session's starting posture "
                    "while preserving gripper openings."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "arm": {
                            "type": "string",
                            "enum": ["left", "right", "both"],
                            "default": "both",
                        }
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "wait",
                "description": "Hold still for n control ticks (1 tick = 1/30 s, 1..200).",
                "inputSchema": {
                    "type": "object",
                    "properties": {"ticks": {"type": "integer", "minimum": 1, "maximum": 200}},
                    "required": ["ticks"],
                    "additionalProperties": False,
                },
            },
        ]
        if "move_arms" in handlers:
            defs.append(
                {
                    "name": "move_arms",
                    "description": (
                        "Move left and/or right arms simultaneously to target TCP poses "
                        f"in {frame}."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "left": arm_pose_schema,
                            "right": arm_pose_schema,
                            "seconds": {"type": "number"},
                            "dry_run": {"type": "boolean", "default": False},
                        },
                        "additionalProperties": False,
                    },
                }
            )
        if "set_lift" in handlers:
            defs.append(
                {
                    "name": "set_lift",
                    "description": "Move the lift column to absolute height_m (metres).",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "height_m": {"type": "number"},
                            "seconds": {"type": "number"},
                            "dry_run": {"type": "boolean", "default": False},
                        },
                        "required": ["height_m"],
                        "additionalProperties": False,
                    },
                }
            )
        if "move_base" in handlers:
            defs.append(
                {
                    "name": "move_base",
                    "description": (
                        "Drive the omnidirectional base at (vx, vy, vtheta_deg) "
                        "for duration_s then stop cleanly."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "vx": {"type": "number", "default": 0.0, "description": "Forward m/s."},
                            "vy": {"type": "number", "default": 0.0, "description": "Left m/s."},
                            "vtheta_deg": {
                                "type": "number",
                                "default": 0.0,
                                "description": "Counterclockwise deg/s.",
                            },
                            "duration_s": {"type": "number", "default": 0.5},
                            "dry_run": {"type": "boolean", "default": False},
                        },
                        "additionalProperties": False,
                    },
                }
            )
        if "run_policy" in handlers and self.tools.skills is not None:
            defs.append(
                {
                    "name": "run_policy",
                    "description": self.tools.skills.describe(),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "enum": list(self.tools.skills.entries),
                            }
                        },
                        "required": ["name"],
                        "additionalProperties": False,
                    },
                }
            )
        if "find" in handlers:
            defs.append(
                {
                    "name": "find",
                    "description": (
                        "Segment an object in a camera image by text/point/box "
                        "(SAM3 or colour fallback)."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "cam": {"type": "string", "default": "head"},
                            "text": {"type": "string"},
                        },
                        "additionalProperties": False,
                    },
                }
            )
        if "to_world" in handlers:
            defs.append(
                {
                    "name": "to_world",
                    "description": (
                        f"Project a calibrated camera pixel [u, v] to {frame} 3D "
                        "using depth, plane z, or stereo pair."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "cam": {"type": "string", "default": "head"},
                            "xy": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 2,
                                "maxItems": 2,
                            },
                            "z": {"type": "number"},
                        },
                        "required": ["xy"],
                        "additionalProperties": False,
                    },
                }
            )
        return defs

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = arguments or {}
        if not isinstance(args, dict):
            return {
                "content": [_json_text({"error": "Tool arguments must be an object"})],
                "isError": True,
            }
        try:
            if name == "get_robot_info":
                if not self.tools.views:
                    self.tools.refresh()
                contract = self._action_contract()
                info = {
                    "backend": self.backend_name,
                    "allow_motion": self.allow_motion,
                    "frame": self._frame(),
                    "axes": "+X forward, +Y left, +Z up",
                    "cameras": list(self.tools.views),
                    "description": self.tools.describe(),
                    "action_contract": contract,
                    "skills": list(self.tools.skills.entries) if self.tools.skills else [],
                }
                return {"content": [_json_text(info)]}

            if name == "get_state":
                return {"content": [_json_text(self.tools.dispatch("state", [], {}))]}

            if name == "look":
                self.tools.pictures.clear()
                names = self.tools.dispatch(
                    "look",
                    [args.get("cams", "all")],
                    {"grid": bool(args.get("grid", False)), "tile": bool(args.get("tile", False))},
                )
                content: list[dict[str, Any]] = [_json_text({"cameras": names})]
                for cam_name, rgb, _ in self.tools.pictures:
                    content.append({"type": "text", "text": f"Camera view: {cam_name}"})
                    content.append(
                        {"type": "image", "data": _jpeg_base64(rgb), "mimeType": "image/jpeg"}
                    )
                self.tools.pictures.clear()
                return {"content": content}

            if name == "move_arm":
                arm = args.get("arm")
                keys = ("by", "pitch", "yaw", "roll", "dry_run")
                kwargs = {k: args[k] for k in keys if k in args}
                result = self.tools.dispatch("goto", [arm, args.get("xyz")], kwargs)
                return {"content": [_json_text(result)]}

            if name == "move_arms":
                poses = {k: args[k] for k in ("left", "right") if k in args}
                kwargs = {k: args[k] for k in ("seconds", "dry_run") if k in args}
                result = self.tools.dispatch("move_arms", [poses], kwargs)
                return {"content": [_json_text(result)]}

            if name == "set_gripper":
                openings = {k: args[k] for k in ("left", "right") if k in args}
                if not openings:
                    raise ValueError("Provide left, right or both gripper targets")
                if len(openings) == 1 and "seconds" not in args:
                    arm, val = next(iter(openings.items()))
                    result = self.tools.dispatch("gripper", [arm, val], {})
                else:
                    kwargs = {"seconds": args["seconds"]} if "seconds" in args else {}
                    result = self.tools.dispatch("set_grippers", [openings], kwargs)
                return {"content": [_json_text(result)]}

            if name == "set_lift":
                kwargs = {k: args[k] for k in ("seconds", "dry_run") if k in args}
                result = self.tools.dispatch("set_lift", [args.get("height_m")], kwargs)
                return {"content": [_json_text(result)]}

            if name == "move_base":
                result = self.tools.dispatch(
                    "move_base",
                    [args.get("vx", 0.0), args.get("vy", 0.0), args.get("vtheta_deg", 0.0)],
                    {
                        "duration_s": args.get("duration_s", 0.5),
                        "dry_run": bool(args.get("dry_run", False)),
                    },
                )
                return {"content": [_json_text(result)]}

            if name == "home":
                result = self.tools.dispatch("home", [args.get("arm", "both")], {})
                return {"content": [_json_text(result)]}

            if name == "wait":
                result = self.tools.dispatch("wait", [args.get("ticks")], {})
                return {"content": [_json_text(result)]}

            if name == "run_policy":
                result = self.tools.dispatch("run_policy", [args.get("name")], {})
                return {"content": [_json_text(result)]}

            if name == "find":
                kwargs = {"text": args["text"]} if "text" in args else {}
                result = self.tools.dispatch("find", [args.get("cam", "head")], kwargs)
                return {"content": [_json_text(result)]}

            if name == "to_world":
                kwargs = {"z": args["z"]} if "z" in args else {}
                cam, xy = args.get("cam", "head"), args.get("xy")
                result = self.tools.dispatch("to_world", [cam, xy], kwargs)
                return {"content": [_json_text(result)]}

            raise ValueError(f"Unknown MCP tool {name!r}")
        except (
            ValueError,
            TypeError,
            PermissionError,
            NotExecuted,
            NotFound,
            RobotError,
            RuntimeError,
            TimeoutError,
        ) as exc:
            return {
                "content": [_json_text({"error": str(exc), "error_type": type(exc).__name__})],
                "isError": True,
            }

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": message.get("id") if isinstance(message, dict) else None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"},
            }
        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}
        if req_id is None:
            # JSON-RPC notification (e.g. notifications/initialized) produces no reply.
            return None
        try:
            if method == "initialize":
                requested = params.get("protocolVersion")
                version = (
                    requested
                    if requested in SUPPORTED_PROTOCOL_VERSIONS
                    else SUPPORTED_PROTOCOL_VERSIONS[0]
                )
                result = {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}, "prompts": {}},
                    "serverInfo": {"name": "alohamini-agent", "version": "1.0.0"},
                    "instructions": self._instructions(),
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.tool_definitions()}
            elif method == "tools/call":
                result = self.call_tool(params.get("name", ""), params.get("arguments"))
            elif method == "prompts/list":
                result = {
                    "prompts": [
                        {
                            "name": "alohamini_control_guide",
                            "description": (
                                "Concise whole-body control guide for external "
                                "multimodal/coding agents on AlohaMini."
                            ),
                        }
                    ]
                }
            elif method == "prompts/get":
                if params.get("name") != "alohamini_control_guide":
                    raise KeyError(f"Unknown prompt {params.get('name')!r}")
                result = {
                    "description": "AlohaMini whole-body MCP control guide",
                    "messages": [
                        {
                            "role": "user",
                            "content": {"type": "text", "text": self._instructions()},
                        }
                    ],
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
            }


def serve_stdio(server: AlohaMiniMcpServer, *, stdin=None, stdout=None) -> int:
    """Serve newline-delimited JSON-RPC 2.0 MCP messages on stdio."""
    reader = sys.stdin if stdin is None else stdin
    writer = sys.stdout if stdout is None else stdout
    for line in reader:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            reply = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
        else:
            reply = server.handle(message)
        if reply is not None:
            writer.write(json.dumps(reply, ensure_ascii=False, allow_nan=False) + "\n")
            writer.flush()
    return 0

"""Resolve one Host navigation deployment for all navigation processes."""

import json
from pathlib import Path

from alohamini.model import get_robot_model
from alohamini.model.cameras import CAMERA_NAMES
from alohamini.model.joint_spec import ModelJointSpecification

MODELS = ("alohamini2", "alohamini2pro", "alohamini2edu")
DEFAULT_CAMERAS = {"waypoint": "forward", "obstacle_grid": ["forward", "chest"]}


def add_camera_arguments(parser):
    parser.add_argument(
        "--waypoint-camera", choices=CAMERA_NAMES, help="Camera for waypoint prediction"
    )
    parser.add_argument(
        "--obstacle-cameras", nargs="+", choices=CAMERA_NAMES, help="Cameras for the obstacle grid"
    )


def selected_cameras(args):
    roles = {}
    if args.waypoint_camera is not None:
        roles["waypoint"] = args.waypoint_camera
    if args.obstacle_cameras is not None:
        roles["obstacle_grid"] = args.obstacle_cameras
    return roles


def camera_roles(value):
    if not isinstance(value, dict) or set(value) - DEFAULT_CAMERAS.keys():
        raise ValueError("cameras accepts waypoint and obstacle_grid")
    waypoint = value.get("waypoint", DEFAULT_CAMERAS["waypoint"])
    grid = value.get("obstacle_grid", DEFAULT_CAMERAS["obstacle_grid"])
    if waypoint not in CAMERA_NAMES or not isinstance(grid, list) or not grid:
        raise ValueError("Expected a registered waypoint camera and a nonempty obstacle_grid list")
    if any(c not in CAMERA_NAMES for c in grid) or len(set(grid)) != len(grid):
        raise ValueError("obstacle_grid requires distinct registered camera names")
    return {"waypoint": waypoint, "obstacle_grid": list(grid)}


def required_cameras(roles):
    return tuple(dict.fromkeys([roles["waypoint"], *roles["obstacle_grid"]]))


def read_document(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yml", ".yaml"}:
        import yaml

        document = yaml.safe_load(text)
    else:
        document = json.loads(text)
    if not isinstance(document, dict):
        raise ValueError(f"Expected a navigation configuration mapping in {path}")
    return document


def baseline(model, follow):
    if model not in MODELS:
        raise ValueError(f"No VLN chassis profile for {model!r}")
    name = "rgb-follow" if follow else "rgb-navigation"
    config = read_document(
        get_robot_model("alohamini2pro").asset_path(f"config/navigation/{name}.json")
    )
    geometry = ModelJointSpecification.from_model(model).geometry_model
    if geometry.model_id != "alohamini2pro":
        chassis = read_document(geometry.asset_path("config/navigation/rgb-chassis.json"))
        config["footprint_m"] = chassis["footprint_m"]
        config["provenance"].update(chassis["provenance"])
        caps = chassis.get("limit_caps", {})
        for key, cap in caps.items():
            config["limits"][key] = min(config["limits"][key], cap)
    config["actuation_profile"] = f"{model}-{name}-v1"
    config["robot_model"] = model
    return config


def resolve(path, model, follow, *, cameras=None):
    from .state import validate_config

    cfg = baseline(model, follow)
    if path:
        supplied = read_document(path)
        if supplied.keys() <= {"cameras", "robot_model"}:
            cfg.update(supplied)
        elif {"control", "planner", "limits", "footprint_m", "ros_clock"} <= supplied.keys():
            cfg = supplied
        else:
            raise ValueError("Expected a cameras override or a complete navigation profile")
    if cfg.setdefault("robot_model", model) != model:
        raise ValueError("Navigation config does not match Host robot_model")
    profile = cfg.get("actuation_profile")
    if profile is not None and profile != f"{model}-rgb-{'follow' if follow else 'navigation'}-v1":
        raise ValueError("Actuation profile does not match Host robot_model or navigation mode")
    if cameras:
        base_roles = cfg.get("cameras", {})
        if not isinstance(base_roles, dict) or not isinstance(cameras, dict):
            raise ValueError("Expected a mapping of navigation camera roles")
        cfg["cameras"] = {**base_roles, **cameras}
    cfg = validate_config(cfg)
    if cfg["control"]["continuous_follow"] != follow:
        raise ValueError("Navigation profile does not match the requested mode")
    return cfg


def check_host(snapshot, config):
    if snapshot.robot_model != config["robot_model"]:
        raise ValueError("Host robot_model changed")
    available = snapshot.payload["_robot_metadata"].get("cameras")
    if not isinstance(available, (tuple, list)):
        raise ValueError("Host did not advertise its cameras")
    missing = set(required_cameras(config["cameras"])).difference(available)
    if missing:
        raise ValueError("Host missing navigation cameras: " + ", ".join(sorted(missing)))


def from_host(host, path, follow, *, client_factory, cameras=None):
    with client_factory(host, request_window=1) as client:
        snapshot = client.read(include_images=False)
    config = resolve(path, snapshot.robot_model, follow, cameras=cameras)
    check_host(snapshot, config)
    return config


if __name__ == "__main__":
    import os
    import sys

    from alohamini.client import HostClient
    from alohamini.datasets.experience.storage import atomic_json

    host, path, follow, output = sys.argv[1:]
    cfg = from_host(
        host,
        path or None,
        follow == "true",
        client_factory=HostClient,
        cameras=json.loads(os.environ.get("ALOHAMINI_VLN_CAMERA_ROLES", "{}")),
    )
    atomic_json(Path(output), cfg)
    print(cfg["robot_model"], ",".join(required_cameras(cfg["cameras"])))

"""Record the VLN sensors, controller and command stream with the platform recorder."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

from alohamini.navigation.configuration import required_cameras
from alohamini.navigation.state import load_config
from alohamini_navigation.recording import record

if __name__ == "__main__":
    output = Path(sys.argv[1])
    cfg = load_config(os.environ["ALOHAMINI_VLN_CONFIG"])
    cameras = required_cameras(cfg["cameras"])
    controller = "/alohamini_local_controller/"
    required = [
        "/alohamini/base_velocity",
        "/joint_states",
        controller + "decision",
        controller + "local_grid",
        *(f"/alohamini/cameras/{name}/image_raw/compressed" for name in cameras),
    ]
    topics = [
        *required,
        "/diagnostics",
        "/cmd_vel",
        *(
            controller + name
            for name in (
                "reference",
                "capture_pose",
                "arrival",
                "estop",
                "stop",
                "target_cell_witnesses",
            )
        ),
    ]
    args = SimpleNamespace(
        name=output.parent.name,
        robot_model=cfg.get("robot_model", "alohamini2pro"),
        runtime_mode="hardware",
        cameras=cameras,
        dataset=None,
        episode_index=None,
        duration=None,
        require_topics=required,
    )
    record(args, directory=output, topics=topics)

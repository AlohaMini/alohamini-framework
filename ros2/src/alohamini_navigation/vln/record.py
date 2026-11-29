"""Record the VLN sensors, controller and command stream with the platform recorder."""

import sys
from pathlib import Path
from types import SimpleNamespace

from alohamini_navigation.recording import record

if __name__ == "__main__":
    output = Path(sys.argv[1])
    cameras = ("forward", "chest")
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
        robot_model="alohamini2pro",
        runtime_mode="hardware",
        cameras=cameras,
        dataset=None,
        episode_index=None,
        duration=None,
        require_topics=required,
    )
    record(args, directory=output, topics=topics)

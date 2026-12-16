"""Serve depth for the configured VLN cameras using their rectified intrinsics."""

import argparse
from pathlib import Path

from alohamini.paths import WorkspacePaths
from alohamini.perception.cli import add_depth_options
from alohamini.perception.depth_service import serve

from .rgb_navigation import Rectifier
from .state import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_depth_options(parser, port=18642)
    parser.add_argument(
        "--calibration", type=Path, default=WorkspacePaths().calibration / "cameras"
    )
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    model = cfg.get("robot_model", "alohamini2pro")
    focals = {
        cam: Rectifier(args.calibration, cam, model).K[0, 0]
        for cam in cfg["cameras"]["obstacle_grid"]
    }
    serve(args, focals=focals)


if __name__ == "__main__":
    main()

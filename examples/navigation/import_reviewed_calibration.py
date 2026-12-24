"""Import a reviewed floor-pair archive using its deployment-specific review manifest."""

import argparse
from pathlib import Path

from alohamini.calibration.camera_extrinsics import install_reviewed_floor_pair as install
from alohamini.paths import WorkspacePaths

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--root", type=Path, default=WorkspacePaths().calibration / "cameras")
    p.add_argument(
        "--review", type=Path, required=True, help="Deployment review JSON for this archive"
    )
    a = p.parse_args()
    print(*install(a.archive, a.root, a.review), sep="\n")

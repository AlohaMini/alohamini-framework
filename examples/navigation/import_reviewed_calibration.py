"""Import a reviewed floor-pair archive using its deployment-specific review manifest."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import yaml

from alohamini.paths import WorkspacePaths


def install(archive, root, review_path):
    review = json.loads(review_path.read_text(encoding="utf-8"))
    status, digest = review["status"], review["archive_sha256"]
    if not isinstance(status, str) or not status.startswith("accepted_"):
        raise ValueError("an accepted deployment review is required")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError("review archive digest mismatch")
    documents = {}
    with zipfile.ZipFile(archive) as z:
        for cam in ("forward", "chest"):
            raw = yaml.safe_load(z.read(f"intrinsic_review/historical_candidates/{cam}.yaml"))
            rect = json.loads(z.read(f"floor_pair/review_config/{cam}.json"))
            ext = yaml.safe_load(z.read(f"floor_pair/{cam}-ground-candidate.yaml"))
            raw.update(status=status, image_geometry="raw", review_sha256=digest)
            rectified = deepcopy(raw)
            matrix = rect["K_new"]
            rectified.update(image_geometry="rectified", rectification=rect)
            rectified["camera_matrix"]["data"] = sum(matrix, [])
            rectified["distortion_coefficients"]["data"] = [0.0] * 5
            rectified["projection_matrix"]["data"] = sum((row + [0.0] for row in matrix), [])
            ext.update(
                status=status, review_sha256=digest, deployment_scope=review["deployment_scope"]
            )
            documents[f"intrinsics/{cam}.yaml"] = raw
            documents[f"intrinsics/{cam}_rectified.yaml"] = rectified
            documents[f"extrinsics/{cam}.yaml"] = ext
    files = {root / k: yaml.safe_dump(v, sort_keys=False).encode() for k, v in documents.items()}
    for f, data in files.items():
        if f.exists() and f.read_bytes() != data:
            raise FileExistsError(f"existing different calibration: {f}")
    for f, data in files.items():
        if f.exists():
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=f.parent, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(f)
    return list(files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--root", type=Path, default=WorkspacePaths().calibration / "cameras")
    p.add_argument(
        "--review", type=Path, required=True, help="Deployment review JSON for this archive"
    )
    a = p.parse_args()
    print(*install(a.archive, a.root, a.review), sep="\n")

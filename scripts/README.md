# Maintenance Scripts

Repository maintenance, asset-build, dataset-migration, and release utilities.
Run commands from the repository root with the `alohamini` environment active unless noted otherwise.

| Script | Purpose | Usage / Notes |
| --- | --- | --- |
| `build_gripper_collisions.py` | Rebuild shared gripper convex collision assets (`config/gripper_collision.json` and `meshes/collision/structural/*.obj`) from `config/gripper_reference.json` and `meshes/collision/reference/*.npz`. | Requires MuJoCo geometry dependencies and SAPIEN. Pass `--output DIR` to stage a copy or `--in-place` to update `models/alohamini2pro`. |
| `build_structural_primitives.py` | Rebuild shoulder-base (`left_Base`, `right_Base`) and lift T-carriage (`vertical_link`) exterior collision primitives (`config/structural_collision.json`) from visual meshes. | Requires MuJoCo geometry dependencies, SciPy, and SAPIEN. Pass `--output DIR` or `--in-place`. |
| `check_joint_spec.py` | Validate `ModelJointSpecification` against URDF joint limits, `joint_limits.yaml`, `encoder_conventions.yaml`, `StandardJointSpace`, and optionally compiled MuJoCo limits. | `python scripts/check_joint_spec.py [--robot-model alohamini2pro] [--mujoco] [--output REPORT.json]` |
| `sync_edu_model.py` | Synchronize `models/alohamini2edu` mechanics, meshes, kinematics, and provenance from `models/alohamini2pro` while retaining EDU sensor, camera, and navigation configuration. | `python scripts/sync_edu_model.py` (see `models/alohamini2edu/README.md`). |
| `migrate_dataset_v3.py` | Migrate legacy AlohaMini episode datasets to LeRobot v3 by reusing verified MP4 previews without re-encoding. | `python scripts/migrate_dataset_v3.py SOURCE --output TARGET` (tested by `tests/datasets/test_dataset_migration.py`). |
| `standardize_legacy_dataset.py` | Copy a LeRobot v3 dataset into explicitly declared model coordinates using a JSON conversion plan (hard-links videos, rewrites numeric files). | Tested by `tests/datasets/test_legacy_standardization.py`. |
| `build_pi_release.py` | Export a standalone Raspberry Pi Host checkout using only tracked control and deployment files. | `python scripts/build_pi_release.py OUT_DIR` (used by `.github/workflows/pi-release.yml` and tested by `tests/platform/test_pi_release.py`). |
| `publish_pi_release.sh` | Verify that `build_pi_release.py` matches the CI-tested tree and push the resulting commit to `origin/pi-release`. | `bash scripts/publish_pi_release.sh TESTED_TREE` (used by `.github/workflows/pi-release.yml`). |

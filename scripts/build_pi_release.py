"""Export a standalone Host checkout using only tracked source and deployment files."""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import shutil
import subprocess
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "deploy/pi-release"
HOST_TOOLS = {
    "__main__.py", "environment.py", "filesystem.py", "host_cli.py",
    "apps/__init__.py", "apps/network.py", "kinematics/arm.py",
}
FILES = {
    "LICENSE", "NOTICE", ".python-version", "setup.py",
    "examples/debug/motors.py", "examples/debug/test_cv.py",
    "env/explicit-linux-aarch64.txt", "env/hardware.lock",
    "env/host-linux-64.lock", "env/host-linux-aarch64.lock",
    "env/runtime-linux-64.lock", "env/runtime-linux-aarch64.lock",
    "env/verify_host.py", "env/manage.py",
}


def build(target: Path):
    target.mkdir(parents=True, exist_ok=False)
    package = Path("src/alohamini")
    identity = runpy.run_path(str(ROOT / package / "software_version.py"))
    tracked = set(subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=ROOT, text=True
    ).split("\0"))
    selected = FILES | {str(package / name) for name in identity["_CONTROL_FILES"] | HOST_TOOLS}
    for name in tracked:
        path = Path(name)
        if name.startswith("models/") and path.suffix.lower() in {
            ".urdf", ".srdf", ".json", ".yaml", ".npz"
        }:
            selected.add(name)
        if name.startswith("deploy/udev/") or name == "models/__init__.py":
            selected.add(name)
        if path.is_relative_to(package) and path.suffix == ".py":
            if path.relative_to(package).parts[0] in identity["_CONTROL_DIRS"]:
                selected.add(name)
    if missing := selected - tracked:
        raise ValueError(f"Missing release inputs: {sorted(missing)}")

    def copy(source, destination):
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Expected a regular file: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    for name in sorted(selected):
        copy(ROOT / name, target / name)
    for source, destination in [
        ("README.md", "README.md"), ("install.sh", "install.sh"),
        ("cli.py", "src/alohamini/cli.py"), ("dependencies.py", "env/dependencies.py"),
    ]:
        copy(TEMPLATES / source, target / destination)
    # Choose the CLI surface before argument validation, without inspecting a checkout.
    (target / package / "_distribution.py").write_text("HOST_ONLY = True\n")
    (target / "install.sh").chmod(0o755)
    (target / ".gitignore").write_text("__pycache__/\n*.egg-info/\n.pytest_cache/\nbuild/\nlogs/\n")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    python = tomllib.loads((ROOT / "env/dependencies.toml").read_text())["python"]
    (target / "env/dependencies.toml").write_text(f'python = "{python}"\n')
    (target / "pyproject.toml").write_text(f'''[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "{project["name"]}"
version = "{project["version"]}"
description = "AlohaMini Raspberry Pi Host"
readme = "README.md"
license-files = ["LICENSE", "NOTICE"]
requires-python = ">={python}"
dependencies = []

[project.optional-dependencies]
host = {json.dumps(project["optional-dependencies"]["host"])}

[project.scripts]
alohamini = "alohamini.cli:main"
''')
    inputs = ["pyproject.toml", "env/dependencies.toml"] + sorted(
        name for name in selected if name.endswith((".lock", ".txt"))
    )
    hashes = {name: hashlib.sha256((target / name).read_bytes()).hexdigest() for name in inputs}
    (target / "env/host-release.json").write_text(json.dumps(hashes, indent=2) + "\n")
    digest = identity["_source_sha256"]
    control = digest(ROOT / package, control=True)
    if not control or digest(target / package, control=True) != control:
        raise ValueError("Release control sources differ from the development package")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New output directory")
    build(parser.parse_args().directory)

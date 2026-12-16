"""Exercise wheel entry points and ROS share resources from a clean working directory."""

import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

import pytest


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Linux ROS launcher"
)
def test_installed_navigation_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[2]
    prefix = tmp_path / "env"
    wheels = tmp_path / "wheels"
    workspace = tmp_path / "workspace"
    cwd = tmp_path / "operator"
    cwd.mkdir()
    venv.EnvBuilder().create(prefix)
    binary = prefix / "bin"
    env = dict(
        os.environ,
        ALOHAMINI_WORKSPACE=str(workspace),
        AMENT_PREFIX_PATH=str(prefix),
        PATH=str(binary) + os.pathsep + os.environ["PATH"],
        PYTHONNOUSERSITE="1",
    )
    env.pop("PYTHONPATH", None)

    def run(*cmd):
        return subprocess.run(
            cmd, cwd=cwd, env=env, check=True, capture_output=True, text=True
        ).stdout

    # Build clean copies so a stale setuptools build directory cannot supply missing resources.
    source = tmp_path / "build-source"
    source.mkdir()
    for name in ("src", "models", "ros2/src/alohamini_navigation"):
        shutil.copytree(
            root / name,
            source / name,
            ignore=shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__"),
        )
    for name in ("pyproject.toml", "setup.py", "README.md", "MANIFEST.in", "LICENSE", "NOTICE"):
        shutil.copyfile(root / name, source / name)
    run(
        sys.executable,
        "-m",
        "pip",
        "wheel",
        "--no-index",
        "--no-deps",
        "--no-build-isolation",
        "-w",
        str(wheels),
        str(source),
        str(source / "ros2/src/alohamini_navigation"),
    )
    run(
        sys.executable,
        "-m",
        "pip",
        "--python",
        str(binary / "python"),
        "install",
        "--no-deps",
        "--no-index",
        *map(str, wheels.glob("*.whl")),
    )
    shutil.rmtree(source)
    cli = binary / "alohamini"
    assert "perception" in run(cli, "--help")
    assert "metric3d" in run(cli, "perception", "depth", "--help")
    missing = subprocess.run(
        [cli, "perception", "depth"], cwd=cwd, env=env, capture_output=True, text=True
    )
    assert missing.returncode == 1 and ".[depth]" in missing.stderr
    assert "Traceback" not in missing.stderr
    assert json.loads(run(cli, "navigate", "status")) == {"state": "idle"}
    assert not workspace.exists()
    run(
        binary / "python",
        "-c",
        "from alohamini.model import get_robot_model; "
        "from alohamini.navigation.state import load_config; "
        "from alohamini.navigation.ros_cli import launcher; from pathlib import Path; import sys; "
        "prefix=Path(sys.prefix); model=get_robot_model('alohamini2pro'); "
        "profiles=[model.asset_path('config/navigation/rgb-'+i+'.json') "
        "for i in ('follow','low-speed','navigation')]; "
        "assert all(p.is_relative_to(prefix) and load_config(p)['actuation_profile'] "
        "for p in profiles); "
        "from alohamini.navigation.configuration import resolve; "
        "assert all(resolve(None,m,False)['robot_model']==m "
        "for m in ('alohamini2','alohamini2edu','alohamini2pro')); "
        "assert model.asset_path('config/navigation/camera-mounts.json').is_relative_to(prefix); "
        "assert launcher()==prefix/'share/alohamini_navigation/vln/launch.sh'",
    )
    # Only the ROS graph commands are mocked; the installed launcher and CLI actually run.
    ros2 = binary / "ros2"
    ros2.write_text('#!/bin/sh\necho "graph: $*"\n')
    ros2.chmod(0o755)
    gpu = binary / "nvidia-smi"
    gpu.write_text("#!/bin/sh\nexit 9\n")
    gpu.chmod(0o755)
    assert "graph: node list" in run(cli, "navigate", "ros", "status")
    assert not workspace.exists()
    assert "graph: node list" in run(cli, "navigate", "--backend", "ros", "status")

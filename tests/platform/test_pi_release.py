"""Exercise the generated Host without relying on the development editable install."""

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from alohamini import environment

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def release(tmp_path):
    build = runpy.run_path(str(ROOT / "scripts/build_pi_release.py"))["build"]
    target = tmp_path / "host"
    build(target)
    return target


def test_standalone_host_layout_and_environment(release, monkeypatch, capsys):
    package = release / "src/alohamini"
    for name in ("policies", "agents", "datasets", "rl", "learning", "monitor"):
        assert not (package / name).exists()
    assert not any(p.suffix.lower() in {".obj", ".stl"} for p in (release / "models").rglob("*"))
    for name in ("motors.py", "test_cv.py"):
        assert (release / "examples/debug" / name).is_file()
    monkeypatch.setattr(environment, "checkout", lambda: release)
    assert environment.inferred_role() == "host"
    with pytest.raises(SystemExit, match="2"):
        environment.main(["check", "--role", "pc"])

    cli = runpy.run_path(str(ROOT / "deploy/pi-release/cli.py"))["main"]
    assert cli(["paths"]) == 0
    assert "calibration" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        cli(["train"])

    # Use a fresh interpreter so no development modules leak through sys.modules.
    result = subprocess.run(
        [sys.executable, "-S", "-m", "alohamini", "--help"], cwd=release,
        env={**os.environ, "PYTHONPATH": str(package.parent)},
        check=True, text=True, capture_output=True,
    )
    assert "host" in result.stdout and "train" not in result.stdout


def test_release_rejects_edited_locks_and_existing_destination(release):
    command = [sys.executable, "env/dependencies.py", "check"]
    subprocess.run(command, check=True, cwd=release)
    (release / "env/hardware.lock").write_text("changed")
    result = subprocess.run(command, cwd=release, text=True, capture_output=True)
    assert result.returncode and "hardware.lock" in result.stderr
    with pytest.raises(FileExistsError):
        runpy.run_path(str(ROOT / "scripts/build_pi_release.py"))["build"](release)

"""Exercise the generated Host without relying on the development editable install."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from alohamini import environment

ROOT = Path(__file__).resolve().parents[2]


def build_release(tmp_path):
    build = runpy.run_path(str(ROOT / "scripts/build_pi_release.py"))["build"]
    target = tmp_path / "host"
    build(target)
    return target


def test_standalone_host_layout_and_environment(tmp_path, monkeypatch, capsys):
    release = build_release(tmp_path)
    package = release / "src/alohamini"
    for name in ("policies", "agents", "datasets", "rl", "learning", "monitor"):
        assert not (package / name).exists()
    assert not any(p.suffix.lower() in {".obj", ".stl"} for p in (release / "models").rglob("*"))
    assert (release / "deploy/udev/70-alohamini-front-cameras.rules").is_file()
    for name in ("motors.py", "test_cv.py"):
        assert (release / "examples/debug" / name).is_file()
    config = runpy.run_path(str(package / "_distribution.py"))
    monkeypatch.setattr(environment, "HOST_ONLY", config["HOST_ONLY"])
    monkeypatch.setattr(environment, "checkout", lambda: pytest.fail("early checkout"))
    cli = runpy.run_path(str(ROOT / "deploy/pi-release/cli.py"))["main"]
    assert environment.inferred_role() == "host"
    with pytest.raises(SystemExit, match="2"):
        cli(["env", "check", "--role", "pc"])

    monkeypatch.setattr(environment, "checkout", lambda: release)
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
    rejected = subprocess.run(
        [sys.executable, "-S", "-m", "alohamini", "env", "check", "--role", "pc"],
        cwd=release, env={**os.environ, "PYTHONPATH": str(package.parent)},
        text=True, capture_output=True,
    )
    assert rejected.returncode == 2 and "invalid choice" in rejected.stderr


def test_release_rejects_edited_locks_and_existing_destination(tmp_path):
    release = build_release(tmp_path)
    command = [sys.executable, "env/dependencies.py", "check"]
    subprocess.run(command, check=True, cwd=release)
    (release / "env/hardware.lock").write_text("changed")
    result = subprocess.run(command, cwd=release, text=True, capture_output=True)
    assert result.returncode and "hardware.lock" in result.stderr
    with pytest.raises(FileExistsError):
        runpy.run_path(str(ROOT / "scripts/build_pi_release.py"))["build"](release)


def test_release_and_pc_report_same_control_identity_from_separate_processes(tmp_path):
    release = build_release(tmp_path)

    def identity(root):
        output = subprocess.check_output(
            [
                sys.executable, "-S", "-c",
                "import json; from alohamini.software_version import software_identity; "
                "print(json.dumps(software_identity()))",
            ],
            cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")}, text=True,
        )
        return json.loads(output)

    pc, host = identity(ROOT), identity(release)
    assert host["control_sha256"] and host["control_sha256"] == pc["control_sha256"]
    assert host["source_sha256"] and pc["source_sha256"]
    assert host["source_sha256"] != pc["source_sha256"]


def test_pi_install_guides_clone_the_published_cnb_branch(tmp_path):
    release = build_release(tmp_path)
    url = "https://cnb.cool/emoera/Alohamini_software"
    workflow = (ROOT / ".github/workflows/pi-release.yml").read_text(encoding="utf-8")
    assert url in workflow
    for guide in (release / "README.md", ROOT / "docs/install.md", ROOT / "docs/zh-CN/install.md"):
        commands = guide.read_text(encoding="utf-8").splitlines()
        clone = next(
            line for line in commands if line.startswith("git clone ") and "pi-release" in line
        )
        assert clone.split()[2:] == [
            "--single-branch", "-b", "pi-release", url, "~/Alohamini_pi_release"
        ]

"""阶段检查只依赖当前功能，平台与安装失败保持明确结果。"""

import json
import os
import shutil
import subprocess
import sys

import pytest

from alohamini import environment
from alohamini import feature_environment as features
from env.dependencies import ROOT, requirements


def test_lightweight_locks_exclude_training_dependencies():
    for name in ("connection", "recording-linux-64", "recording-linux-aarch64", "recording-osx-arm64", "recording-win-64"):
        locked = requirements(ROOT / f"env/{name}.lock")
        assert not {"torch", "torchvision", "transformers", "torchcodec"} & locked.keys()
    assert set(requirements(ROOT / "env/connection.lock")) == {"ifaddr", "pillow", "pyzmq", "zeroconf"}


@pytest.mark.parametrize("feature", ["connection", "calibration"])
def test_missing_dependencies_return_feature_local_details_without_loading_training(
    feature, tmp_path
):
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(tmp_path / "env")], check=True
    )
    python = tmp_path / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    result = subprocess.run(
        [
            str(python),
            "-c",
            "\n".join(
                [
                    "import json,sys",
                    "from alohamini.feature_environment import inspect_feature_environment",
                    f"print(json.dumps(inspect_feature_environment({feature!r})))",
                    "assert 'torch' not in sys.modules and 'transformers' not in sys.modules",
                ]
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    report = json.loads(result.stdout)
    assert report["deployment_supported"] and not report["is_ready"]
    assert report["packages"] and all(row["expected_version"] for row in report["packages"])
    assert not any(row["installed"] for row in report["packages"])


def test_platform_support_is_per_feature(monkeypatch):
    monkeypatch.setattr(features.platform, "system", lambda: "Windows")
    monkeypatch.setattr(features.platform, "machine", lambda: "ARM64")
    assert features.feature_lock(ROOT, "connection").name == "connection.lock"
    assert features.feature_lock(ROOT, "calibration").name == "hardware.lock"
    for feature in ("recording", "training"):
        report = features.inspect_feature_environment(feature)
        assert not report["deployment_supported"] and not report["is_ready"]


def test_recording_readiness_does_not_open_the_optional_keyboard_backend(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(features.platform, "system", lambda: "Linux")
    monkeypatch.setattr(features.platform, "machine", lambda: "aarch64")
    installed, _ = environment.read_lock(features.feature_lock(ROOT, "recording"))
    monkeypatch.setattr(features, "installed_versions", lambda: installed)

    def import_module(name):
        if name == "pynput":
            raise ImportError("当前会话没有 X11")
        return None

    monkeypatch.setattr(features, "importlib", SimpleNamespace(import_module=import_module))
    report = features.inspect_feature_environment("recording")
    assert report["is_ready"]
    assert any(row["name"] == "pynput" and row["installed"] for row in report["packages"])


def test_failed_install_is_not_reported_as_ready(tmp_path):
    subprocess.run([sys.executable, "-m", "venv", str(tmp_path / "env")], check=True)
    python = tmp_path / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    result = subprocess.run(
        [str(python), "-m", "alohamini", "env", "sync", "--feature", "connection"],
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "PIP_NO_INDEX": "1",
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "功能环境安装完成" not in result.stdout


def test_invalid_feature_does_not_start_install():
    result = subprocess.run(
        [sys.executable, "-m", "alohamini", "env", "sync", "--feature", "unknown"],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "invalid choice" in result.stderr


@pytest.mark.parametrize("extra", [[], ["--without-simulation"]])
def test_training_feature_plans_only_the_pc_training_lock(monkeypatch, extra):
    plans = []
    monkeypatch.setattr(environment, "checkout", lambda: ROOT)

    def plan(root, role, *, dry_run, without_simulation):
        assert role == "pc" and dry_run
        files = environment._deployment_files(
            root, root / "env/pc-linux-64.lock", without_simulation=without_simulation
        )
        plans.append([lock.name for lock in files.locks])

    monkeypatch.setattr(features, "sync_environment", plan)
    assert environment.main(["sync", "--role", "pc", "--feature", "training", "--dry-run", *extra]) == 0
    assert plans == [["pc-linux-64.lock"]]


@pytest.mark.parametrize(("operation", "role"), [("sync", "host"), ("check", "ascend")])
def test_feature_refuses_non_pc_role_before_inspection_or_install(operation, role, monkeypatch, capsys):
    monkeypatch.setattr(environment, "checkout", lambda: pytest.fail("unexpected environment access"))
    with pytest.raises(SystemExit) as stopped:
        environment.main([operation, "--role", role, "--feature", "training"])
    assert stopped.value.code == 2
    assert "requires --role pc" in capsys.readouterr().err


def test_failed_lock_resolution_preserves_all_existing_feature_locks(tmp_path, monkeypatch):
    from env import dependencies

    shutil.copy(ROOT / "pyproject.toml", tmp_path)
    shutil.copytree(ROOT / "env", tmp_path / "env", ignore=shutil.ignore_patterns("__pycache__"))
    before = {path: path.read_bytes() for path in (tmp_path / "env").glob("*.lock")}

    def resolve(root, source, output, **options):
        if "recording" in output.name:
            raise RuntimeError("依赖解析失败")
        output.write_text("模拟已解析的连接依赖\n")

    monkeypatch.setattr(dependencies, "compile_lock", resolve)
    with pytest.raises(RuntimeError, match="依赖解析失败"):
        dependencies.refresh_features(tmp_path)
    assert all(path.read_bytes() == content for path, content in before.items())


def test_windows_has_locked_recording_and_training_profiles(monkeypatch):
    monkeypatch.setattr(environment.platform, "system", lambda: "Windows")
    monkeypatch.setattr(environment.platform, "machine", lambda: "AMD64")
    for name in ("recording", "training"):
        locked = requirements(features.feature_lock(ROOT, name))
        assert {"numpy", "pyarrow", "av", "pynput", "pyzmq"} <= locked.keys()
        assert not {"evdev", "torchcodec", "pin"} & locked.keys()
        assert ("torch" in locked) == (name == "training")
    assert "torchcodec" not in environment.command_packages(["train"])


def test_linux_arm64_uses_separate_pc_recording_and_host_locks(monkeypatch):
    monkeypatch.setattr(environment.platform, "system", lambda: "Linux")
    monkeypatch.setattr(environment.platform, "machine", lambda: "aarch64")
    assert environment.lock_path(ROOT, "host").name == "host-linux-aarch64.lock"
    recording = features.feature_lock(ROOT, "recording")
    training = features.feature_lock(ROOT, "training")
    assert recording.name == "recording-linux-aarch64.lock"
    assert training.name == "pc-linux-aarch64.lock"
    assert {"pynput", "evdev", "pyarrow"} <= requirements(recording).keys()
    locked = requirements(training)
    assert not any(name.startswith(("nvidia-", "cuda-")) for name in locked)
    for name in ("torch", "torchvision", "torchcodec"):
        assert str(locked[name][0].specifier).endswith("+cpu")


@pytest.mark.parametrize(("installed", "expected", "matches"), [
    ("2.15.0+cpu", "2.15.0+cpu", True),
    ("2.15.0+cu132", "2.15.0+cpu", False),
    ("2.15.0+cu132", "2.15.0", True),
    ("", "2.15.0", False),
])
def test_version_check_preserves_explicit_build_variants(installed, expected, matches):
    assert environment.version_matches(installed, expected) == matches


def test_multiple_tasks_can_share_environment_but_install_requires_exclusive_access(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    with environment.environment_lock(), environment.environment_lock():
        with pytest.raises(RuntimeError, match="环境正在使用"):
            with environment.environment_lock(exclusive=True):
                pytest.fail("安装期间必须独占环境")
    with environment.environment_lock(exclusive=True):
        pass

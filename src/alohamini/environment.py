"""Inspect the current checkout's environment without importing model libraries."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import platform
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from alohamini.filesystem import lock_file, unlock_file

_WARNED = set()


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def checkout():
    root = Path(__file__).resolve().parents[2]
    return root if (root / "env/dependencies.toml").is_file() else None


@lru_cache(maxsize=1)
def _windows_nvidia_devices():
    """Return driver branch and compute capability before installing PyTorch."""
    smi = shutil.which("nvidia-smi.exe")
    if not smi:
        for variable, subpath in (
            ("SystemRoot", "System32/nvidia-smi.exe"),
            ("ProgramFiles", "NVIDIA Corporation/NVSMI/nvidia-smi.exe"),
        ):
            directory = os.environ.get(variable)
            if directory and (path := Path(directory) / subpath).is_file():
                smi = str(path)
                break
    options = dict(capture_output=True, text=True, errors="replace", timeout=10)
    if smi:
        try:
            query = subprocess.run(
                [smi, "--query-gpu=driver_version,compute_cap", "--format=csv,noheader,nounits"],
                **options,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        else:
            devices = []
            for row in query.stdout.splitlines():
                match = re.fullmatch(r"\s*(\d+)(?:\.\d+)+,\s*(\d+)\.(\d+)\s*", row)
                if match:
                    driver, major, minor = map(int, match.groups())
                    devices.append((driver, (major, minor)))
            if query.returncode == 0 and devices:
                return devices
    # A missing or unusable driver can hide a physical GPU from nvidia-smi.
    pnp_query = (
        "$ErrorActionPreference='Stop'; [bool](Get-CimInstance Win32_PnPEntity "
        "-Filter \"PNPDeviceID LIKE 'PCI%VEN_10DE%'\" | Where-Object { "
        "$_.Present -ne $false -and ($_.PNPClass -eq 'Display' -or "
        "$_.CompatibleID -like 'PCI\\CC_03*') })"
    )
    cpu_hint = "如需仅使用 CPU，请设置 ALOHAMINI_WINDOWS_COMPUTE=cpu。"
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", pnp_query],
            check=True, **options,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"无法检测 Windows 显卡。{cpu_hint}") from error
    if result.stdout.strip().lower() == "false":
        return []
    if result.stdout.strip().lower() == "true":
        raise ValueError(
            f"检测到 NVIDIA 显卡，但 nvidia-smi 无法读取驱动或计算能力。请检查驱动。{cpu_hint}"
        )
    raise ValueError(f"无法识别 Windows 显卡检测结果。{cpu_hint}")


def _windows_pc_lock(root):
    import tomllib

    mode = os.environ.get("ALOHAMINI_WINDOWS_COMPUTE", "auto").strip().lower()
    cpu_lock = root / "env/pc-win-64.lock"
    if mode == "cpu":
        return cpu_lock
    if mode != "auto":
        raise ValueError("ALOHAMINI_WINDOWS_COMPUTE 支持 auto 或 cpu。")
    devices = _windows_nvidia_devices()
    if not devices:
        return cpu_lock
    with (root / "env/dependencies.toml").open("rb") as manifest:
        policy = tomllib.load(manifest)["windows_cuda"]
    driver = policy["min_driver_major"]
    capability = tuple(map(int, policy["min_compute_capability"].split(".")))
    if any(branch >= driver and cc >= capability for branch, cc in devices):
        return root / "env/pc-win-64-cuda.lock"
    detected = ", ".join(f"driver {branch}, SM {cc[0]}.{cc[1]}" for branch, cc in devices)
    raise ValueError(
        f"Windows {policy['backend']} 需要 NVIDIA 驱动 R{driver}+ 和计算能力 "
        f"{policy['min_compute_capability']}+；检测结果：{detected}。"
        "请检查显卡驱动，或设置 ALOHAMINI_WINDOWS_COMPUTE=cpu 以使用 CPU。"
    )


def lock_path(root, role, *, compute=True):
    system, machine = platform.system(), platform.machine()
    arch = {"x86_64": "linux-64", "aarch64": "linux-aarch64"}.get(machine)
    if role == "ascend":
        if system == "Linux" and arch == "linux-aarch64":
            return root / "env/ascend-linux-aarch64.lock"
        raise ValueError(f"No {role} deployment lock for {system}/{machine}")
    if role not in {"pc", "host"}:
        raise ValueError(f"No {role} deployment lock for {system}/{machine}")
    if system == "Windows" and machine.lower() in ("amd64", "x86_64") and role == "pc":
        return _windows_pc_lock(root) if compute else root / "env/pc-win-64.lock"
    if system == "Darwin":
        mac_arch = {"arm64": "osx-arm64", "x86_64": "osx-64"}.get(machine)
        if role == "host":
            raise ValueError("Robot Host runs on Ubuntu; use the alohamini PC environment on macOS")
        if role == "pc" and mac_arch == "osx-64":
            raise ValueError(
                "The current PyTorch deployment requires Apple Silicon and native arm64 Python; "
                "Intel Mac supports serial calibration, not the locked learning environment"
            )
        if mac_arch is not None:
            return root / "env" / f"{role}-{mac_arch}.lock"
    if system != "Linux" or arch is None:
        raise ValueError(f"No {role} deployment lock for {system}/{machine}")
    return root / "env" / f"{role}-{arch}.lock"


def _merge_versions(versions, additions):
    for name, version in additions.items():
        if name in versions and versions[name] != version:
            raise ValueError(f"Conflicting lock entries for {name}")
        versions[name] = version


def read_lock(path, seen=()):
    path = path.resolve()
    if path in seen:
        raise ValueError("Recursive environment lock")
    versions, sources = {}, {str(path): path.read_bytes()}
    for line in sources[str(path)].decode().replace("\\\n", " ").splitlines():
        line = line.strip()
        if line.startswith("-r "):
            child, files = read_lock(path.parent / line[3:].strip(), (*seen, path))
            sources.update(files)
        else:
            match = re.match(r"([\w.-]+)==([^\s;]+)", line)
            child = {canonical(match[1]): match[2]} if match else {}
        _merge_versions(versions, child)
    if not versions:
        raise ValueError(f"Empty dependency lock: {path}")
    return versions, sources


@dataclass
class _Deployment:
    locks: list[Path]
    versions: dict[str, str]
    sources: dict[str, bytes]
    installer: Path | None = None
    missing: list[dict] = field(default_factory=list)
    install_components: Callable[[], None] | None = None


def _deployment_files(root, lock, *, without_simulation=False, names=None):
    versions, sources = read_lock(lock)
    for path in (root / "pyproject.toml", root / "env/dependencies.toml"):
        if path.is_file():
            sources[str(path.resolve())] = path.read_bytes()
    if names is not None:
        versions = {key: versions[key] for key in set(names) & versions.keys()}
    deployment = _Deployment([lock], versions, sources)
    simulation = root / "env/pc-simulation-linux-64.lock"
    if (
        lock.name != "pc-linux-64.lock"
        or without_simulation
        or (names is not None and "alohamini-embodichain" not in names)
        or not simulation.is_file()
    ):
        return deployment

    extra, files = read_lock(simulation)
    _merge_versions(versions, extra)
    sources.update(files)
    deployment.locks.append(simulation)
    adapter = root / "simulation/embodichain"
    installer = adapter / "install.py"
    for path in (installer, adapter / "pyproject.toml"):
        sources[str(path.resolve())] = path.read_bytes()
    sdk = root / "src/alohamini/simulation/embodichain.py"
    if sdk.is_file():
        sources[str(sdk.resolve())] = sdk.read_bytes()
    deployment.installer = installer
    return deployment


def dependency_snapshot(root, lock):
    """Read manifests for pull hooks without executing a potentially modified installer."""
    return _deployment_files(root, lock).sources


def _deployment_plan(root, role, *, without_simulation=False, names=None):
    compute = names is None or not {"torch", "torchvision"}.isdisjoint(names)
    lock = lock_path(root, role, compute=compute)
    deployment = _deployment_files(root, lock, without_simulation=without_simulation, names=names)
    if deployment.installer is None:
        return deployment
    components = runpy.run_path(str(deployment.installer))
    if not all(callable(components.get(key)) for key in ("missing_components", "install")):
        raise ValueError("仿真安装器与当前代码不匹配，请检查 simulation/embodichain/install.py。")
    deployment.missing = components["missing_components"]()
    if deployment.missing:
        deployment.install_components = components["install"]
    return deployment


def installed_distributions():
    result = {}
    for distribution in metadata.distributions():
        if distribution.metadata.get("Name"):
            result.setdefault(canonical(distribution.metadata["Name"]), distribution)
    return result


def installed_versions():
    return {name: distribution.version for name, distribution in installed_distributions().items()}


def version_matches(installed, expected):
    if "+" in expected:
        return installed == expected
    return installed.partition("+")[0] == expected


def _python_version(root, role):
    import tomllib

    config = tomllib.loads((root / "env/dependencies.toml").read_text())
    return config["ascend"]["python"] if role == "ascend" else config["python"]


def inspect_environment(root, role, names=None, *, without_simulation=False):
    deployment = _deployment_plan(root, role, names=names, without_simulation=without_simulation)
    expected = deployment.versions
    installed = installed_versions()
    differences = [
        {"package": name, "installed": installed.get(name), "expected": expected[name]}
        for name in sorted(expected)
        if not version_matches(installed.get(name, ""), expected[name])
    ]
    differences.extend(deployment.missing)
    python_expected = _python_version(root, role)
    python_actual = f"{sys.version_info.major}.{sys.version_info.minor}"
    if python_actual != python_expected:
        differences.insert(
            0, {"package": "python", "installed": python_actual, "expected": python_expected}
        )
    fingerprint = hashlib.sha256()
    for name, data in sorted(deployment.sources.items()):
        fingerprint.update(Path(name).name.encode())
        fingerprint.update(data)
    return {
        "role": role,
        "python": sys.executable,
        "prefix": sys.prefix,
        "lock_sha256": fingerprint.hexdigest(),
        "differences": differences,
        "matched": not differences,
    }


def _record_preview_enabled(argv):
    enabled = False
    for index, arg in enumerate(argv[1:], start=1):
        option, equals, value = arg.partition("=")
        if option in {"--display_data", "--display-data"}:
            if not equals:
                following = argv[index + 1] if index + 1 < len(argv) else "--"
                value = "true" if following.startswith("-") else following
            enabled = value.lower() == "true"
    return enabled


def command_packages(argv):
    """Check only packages used by this entry point; optional policies stay lazy."""
    if not argv or "--help" in argv or "-h" in argv or argv[0] in {"env", "paths", "inspect"}:
        return set()
    command = argv[0]
    if command == "sim" or argv[:2] == ["agent", "run"]:
        if command == "agent" and (
            "--backend=host" in argv
            or any(argv[i : i + 2] == ["--backend", "host"] for i in range(2, len(argv)))
        ):
            return set()
        if os.environ.get("ALOHAMINI_EMBODICHAIN_PYTHON"):
            return set()
        if importlib.util.find_spec("alohamini_embodichain") is None:
            from alohamini.simulation.cli import simulator_python

            if simulator_python().is_file():
                return set()
        return {"alohamini-embodichain", "torch", "numpy", "opencv-python-headless"}
    if argv[:2] in (["train", "sac"], ["evaluate", "sac"]):
        return {"numpy", "torch", "safetensors"}
    if command == "collect":
        if argv[1:2] == ["score"]:
            return command_packages(["dataset", "export"])
        packages = command_packages(["train"]) | {"pyzmq", "opencv-python-headless"}
        if argv[1:2] in (["dagger"], ["rlt"]) or any(
            arg.partition("=")[0] == "--intervention" for arg in argv
        ):
            packages |= {"pyserial", "feetech-servo-sdk"}
        if argv[1:2] == ["dagger"]:
            packages.add("pynput")
        return packages
    if argv[:2] == ["train", "monitor"]:
        return set()
    if argv[:2] == ["dataset", "select"]:
        return command_packages(["evaluate"])
    if command == "host":
        return {"numpy", "opencv-python-headless", "pyzmq", "pyserial", "feetech-servo-sdk"}
    if command == "detect-3d":
        return {"numpy", "opencv-python-headless", "pyzmq", "torch", "torchvision", "pyyaml"}
    if argv[:2] == ["perception", "depth"]:
        return {
            "numpy",
            "opencv-python-headless",
            "torch",
            "torchvision",
            "timm",
            "matplotlib",
            "mmcv",
        }
    if command in {"train", "evaluate"} or argv[:2] == ["inference", "serve"]:
        return {
            "numpy",
            "torch",
            "torchvision",
            "transformers",
            "tokenizers",
            "huggingface-hub",
            "accelerate",
            "safetensors",
            "pyarrow",
        } | ({"torchcodec"} if platform.system() != "Windows" else set())
    if argv[:2] == ["inference", "run"]:
        return {"numpy", "pyzmq", "opencv-python-headless"}
    if command == "dataset":
        if argv[1:2] == ["view"]:
            return {"numpy", "pyarrow", "pillow", "rerun-sdk"}
        if argv[1:2] == ["export"] and platform.system() != "Linux":
            return set()  # Offline exports also run outside the Linux deployment environment.
        packages = {"numpy", "pyarrow", "pandas", "opencv-python-headless", "av"}
        if argv[1:2] == ["analyze"]:
            packages |= {"rerun-sdk", "matplotlib"}
        return packages
    if command in {"record", "replay", "teleoperate"}:
        packages = {"numpy", "pyzmq", "opencv-python-headless", "pynput"}
        if command == "record":
            packages |= {"pyarrow", "av"}
            if _record_preview_enabled(argv):
                packages.add("rerun-sdk")
        elif command == "teleoperate" and "--no_preview" not in argv:
            packages.add("rerun-sdk")
        return packages
    if command in {"find-port", "calibrate"}:
        return {"pyserial", "feetech-servo-sdk"}
    if command == "find-cameras":
        return {"numpy", "opencv-python-headless"}
    return set()


def _host_release():
    root = checkout()
    return root is not None and (root / "env/host-release.json").is_file()


def inferred_role():
    if _host_release() or Path(sys.prefix).name.endswith("_host"):
        return "host"
    if (
        platform.system() == "Linux"
        and platform.machine() == "aarch64"
        and importlib.util.find_spec("torch_npu") is not None
    ):
        return "ascend"
    return "pc"


@contextmanager
def environment_lock(exclusive=False, prefix=None):
    key = hashlib.sha256(os.path.normcase(str(Path(prefix or sys.prefix).resolve())).encode()).hexdigest()
    directory = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    directory = directory / "alohamini" / "environments"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.lock"
    with path.open("a+b") as stream:
        try:
            lock_file(stream, exclusive=exclusive)
        except BlockingIOError as exc:
            raise RuntimeError("环境正在使用或同步；请等待当前任务结束后重试。") from exc
        try:
            yield
        finally:
            unlock_file(stream)


@contextmanager
def runtime_environment(argv):
    root, names = checkout(), command_packages(argv)
    if root is None or not names:
        yield
        return
    if argv[:2] == ["calibrate", "leader"] or (
        platform.system() == "Darwin" and names <= {"pyserial", "feetech-servo-sdk"}
    ):
        # 三端主臂标定共用硬件锁，macOS 的独立串口工具沿用同一检查。
        with environment_lock():
            expected, _ = read_lock(root / "env/hardware.lock")
            installed = installed_versions()
            for name, version in expected.items():
                if installed.get(name) != version:
                    raise ValueError(
                        f"Serial tools require {name}=={version}; "
                        "install dependencies from env/hardware.lock"
                    )
            yield
        return
    role = "host" if argv[0] == "host" else inferred_role()
    if role == "ascend" and "torch" in names:
        names = names | {"torch-npu"}
    # Reading metadata does not import optional frameworks or contact a package index.
    with environment_lock():
        report = inspect_environment(root, role, names)
        warning = (sys.prefix, role, json.dumps(report['differences'], sort_keys=True))
        if report["differences"] and warning not in _WARNED:
            changed = "; ".join(
                f"{r['package']}: {r['installed'] or '未安装'} → {r['expected']}"
                for r in report["differences"]
            )
            print(
                f"alohamini: 环境与当前代码不一致：{changed}\n"
                f"同步命令：alohamini env sync --role {role}",
                file=sys.stderr,
            )
            _WARNED.add(warning)
        yield


def active_python_processes(prefix=None, proc=Path("/proc")):
    """Also detect older entry points and notebooks which do not hold our lock."""
    prefix = Path(prefix or sys.prefix).resolve()
    if platform.system() == "Windows":
        query = (
            "[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
            "ConvertTo-Json -Compress -InputObject @(Get-CimInstance Win32_Process "
            "-Filter \"Name LIKE 'python%.exe'\" | Select-Object ProcessId,ExecutablePath)"
        )
        output = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", query],
            check=True, capture_output=True, encoding="utf-8", timeout=12,
        ).stdout
        return sorted(
            row["ProcessId"] for row in json.loads(output)
            if row["ProcessId"] != os.getpid() and row["ExecutablePath"]
            and Path(row["ExecutablePath"]).is_relative_to(prefix)
        )
    if not proc.is_dir() and platform.system() == "Darwin":
        # /proc is Linux-specific. Ask ps for executable paths on macOS.
        output = subprocess.run(
            ["ps", "-axo", "pid=,comm="], check=True, capture_output=True, text=True
        ).stdout
        result = []
        for line in output.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) != 2 or not parts[0].isdigit() or int(parts[0]) == os.getpid():
                continue
            executable = Path(parts[1])
            if executable.name.startswith("python") and executable.is_relative_to(prefix):
                result.append(int(parts[0]))
        return sorted(result)
    result = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            executable = (entry / "exe").resolve(strict=True)
            invocation = (
                Path(os.fsdecode((entry / "cmdline").read_bytes().split(b"\0", 1)[0]))
                if (entry / "cmdline").exists()
                else executable
            )
            in_prefix = executable.is_relative_to(prefix) or (
                invocation.is_absolute() and invocation.is_relative_to(prefix)
            )
            if in_prefix and executable.name.startswith("python"):
                result.append(int(entry.name))
        except (OSError, RuntimeError):
            continue
    return sorted(result)


def projected_conflicts(plan, *, editables=()):
    from packaging.markers import default_environment
    from packaging.requirements import Requirement

    versions = installed_versions()
    requirements = {name: d.requires or [] for name, d in installed_distributions().items()}
    for item in plan.get("install", []):
        info = item["metadata"]
        name = canonical(info["name"])
        versions[name], requirements[name] = info["version"], info.get("requires_dist", [])
    for project in editables:
        name = canonical(project["name"])
        versions[name], requirements[name] = project["version"], project.get("dependencies", [])
    conflicts = []
    for name, rows in requirements.items():
        for row in rows:
            req = Requirement(row)
            if req.marker and not req.marker.evaluate({**default_environment(), "extra": ""}):
                continue
            installed = versions.get(canonical(req.name))
            if installed is None or not req.specifier.contains(installed, prereleases=True):
                conflicts.append(
                    f"{name} requires {req}; planned {req.name}={installed or 'missing'}"
                )
    return sorted(set(conflicts))


def ensure_snapshot(sources):
    if any(
        not Path(path).is_file() or Path(path).read_bytes() != data
        for path, data in sources.items()
    ):
        raise RuntimeError("同步期间依赖文件发生变化；请按当前代码重新运行同步。")


def sync_environment(root, role, *, dry_run=False, without_simulation=False):
    import tomllib

    prefix = Path(sys.prefix)
    if not (prefix / "conda-meta").is_dir() and sys.prefix == sys.base_prefix:
        raise ValueError("请先激活 Conda 或 venv 环境，不在系统 Python 中同步。")
    python_expected = _python_version(root, role)
    if f"{sys.version_info.major}.{sys.version_info.minor}" != python_expected:
        raise ValueError(f"需要 Python {python_expected}；请按安装文档重新创建环境。")
    from alohamini.paths import WorkspacePaths

    with environment_lock(exclusive=not dry_run):
        active = active_python_processes()
        if active and not dry_run:
            raise RuntimeError(f"当前环境仍有 Python 进程：{active}；请先结束任务/Notebook。")
        subprocess.run([sys.executable, str(root / "env/dependencies.py"), "check"], check=True)
        deployment = _deployment_plan(root, role, without_simulation=without_simulation)
        sources = deployment.sources
        # The hash-locked pip plan does not include the editable projects installed afterwards.
        editables = []
        if deployment.install_components is not None:
            editables = [
                tomllib.loads(data.decode())["project"]
                for name, data in sources.items()
                if Path(name).name == "pyproject.toml"
            ]
        # Detect incompatible packages outside the platform lock before downloading.
        extras = projected_conflicts(
            {
                "install": [
                    {"metadata": {"name": name, "version": version, "requires_dist": []}}
                    for name, version in deployment.versions.items()
                ]
            },
            editables=editables,
        )
        if extras:
            raise ValueError(
                "锁文件之外的包与目标环境冲突；请先处理这些包或使用独立环境：\n" + "\n".join(extras)
            )
        pip = [sys.executable, "-m", "pip"]
        with tempfile.TemporaryDirectory(prefix="alohamini-env-plan-") as temp:
            frozen = Path(temp) / "checkout"
            for name, data in sources.items():
                destination = frozen / Path(name).relative_to(root.resolve())
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
            install = [*pip, "install", "--require-hashes", "--no-build-isolation"]
            for lock in deployment.locks:
                install.extend(["-r", str(frozen / lock.relative_to(root))])
            plan_path = Path(temp) / "plan.json"
            subprocess.run([*install, "--dry-run", "--report", str(plan_path)], check=True)
            plan = json.loads(plan_path.read_text())
            conflicts = projected_conflicts(plan, editables=editables)
            if conflicts:
                raise ValueError(
                    "同步会遇到依赖冲突；请先处理额外安装的包或使用独立环境：\n"
                    + "\n".join(conflicts)
                )
            ensure_snapshot(sources)
            if dry_run:
                print(
                    json.dumps(
                        {
                            "install": [x["metadata"]["name"] for x in plan["install"]]
                            + [x["package"] for x in deployment.missing],
                            "active_processes": active,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            # Keep diagnostics only if installation fails or is interrupted.
            before = subprocess.run(
                [*pip, "freeze", "--all"], check=True, text=True, capture_output=True
            ).stdout
            try:
                subprocess.run(install, check=True)
                ensure_snapshot(sources)
                extra = "pc-windows" if role == "pc" and platform.system() == "Windows" else role
                subprocess.run(
                    [*pip, "install", "--no-deps", "--no-build-isolation", "-e", f"{root}[{extra}]"],
                    check=True,
                )
                if deployment.install_components is not None:
                    ensure_snapshot(sources)
                    deployment.install_components()
                subprocess.run([*pip, "check"], check=True)
                ensure_snapshot(sources)
                report = inspect_environment(root, role, without_simulation=without_simulation)
                if not report["matched"]:
                    raise RuntimeError("安装后的版本仍与锁文件不一致；请运行 alohamini env check。")
                if role == "pc" and platform.system() == "Windows":
                    device = "cuda" if deployment.locks[0].stem.endswith("-cuda") else "cpu"
                    subprocess.run(
                        [sys.executable, str(root / "env/verify_pc.py"), "--device", device],
                        check=True,
                    )
            except (Exception, KeyboardInterrupt) as exc:
                directory = Path(
                    tempfile.mkdtemp(prefix="sync-", dir=_logs_directory(WorkspacePaths()))
                )
                (directory / "before.txt").write_text(before)
                (directory / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
                (directory / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
                print(f"同步未完成；原环境版本和安装计划保存在 {directory}", file=sys.stderr)
                raise
            print(f"环境已同步：{sys.prefix}")


def _logs_directory(paths):
    directory = paths.logs / "environment"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(prog="alohamini env", description="检查和同步当前代码的依赖")
    parser.add_argument("operation", choices=["check", "sync"])
    if _host_release():
        parser.add_argument("--role", choices=["host"], default="host")
        parser.set_defaults(feature=None, without_simulation=False)
    else:
        parser.add_argument("--role", choices=["pc", "host", "ascend"], default=inferred_role())
        from alohamini.feature_environment import FEATURES
        parser.add_argument("--feature", choices=FEATURES, help="仅检查或同步此项 PC 功能的依赖")
        parser.add_argument(
            "--without-simulation", action="store_true", help="仅检查或同步 PC 基础环境，跳过仿真"
        )
    parser.add_argument("--dry-run", action="store_true", help="仅解析同步计划，不安装")
    parser.add_argument("--json", action="store_true", help="输出环境检查 JSON")
    args = parser.parse_args(argv)
    if args.feature and args.role != "pc":
        parser.error(f"--feature {args.feature} requires --role pc (selected {args.role})")
    if args.without_simulation and args.role != "pc":
        parser.error("--without-simulation 仅适用于 --role pc")
    root = checkout()
    if root is None:
        parser.error("需要从源码仓库以 editable 方式安装 AlohaMini。")
    try:
        if args.feature:
            from alohamini.feature_environment import (
                inspect_feature_environment,
                sync_feature_environment,
            )
            if args.operation == "sync":
                sync_feature_environment(root, args.feature, dry_run=args.dry_run)
                return 0
            report = inspect_feature_environment(args.feature)
            print(json.dumps(report, ensure_ascii=False) if args.json else report["status_message"])
            return 0 if report["is_ready"] else 1
        if args.operation == "sync":
            sync_environment(
                root, args.role, dry_run=args.dry_run, without_simulation=args.without_simulation
            )
            return 0
        with environment_lock():
            report = inspect_environment(
                root, args.role, without_simulation=args.without_simulation
            )
            manifests = subprocess.run(
                [sys.executable, str(root / "env/dependencies.py"), "check"],
                capture_output=True,
                text=True,
            )
        if manifests.returncode:
            report["matched"] = False
            report["manifest_error"] = (manifests.stderr or manifests.stdout).strip()
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(f"环境：{sys.prefix}；角色：{args.role}")
            for row in report["differences"]:
                print(f"{row['package']}: {row['installed'] or '未安装'} → {row['expected']}")
            if report.get("manifest_error"):
                print(report["manifest_error"])
            print(
                "依赖与当前代码一致。"
                if report["matched"]
                else f"同步命令：alohamini env sync --role {args.role}"
                + (" --without-simulation" if args.without_simulation else "")
            )
        return 0 if report["matched"] else 1
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"alohamini env: {exc}", file=sys.stderr)
        return 1

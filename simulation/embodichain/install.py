"""Install the pinned AlohaMini physical model and PC-compatible simulation stack."""

import json
import platform
import shutil
import subprocess
import sys
import tarfile
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from alohamini.paths import WorkspacePaths
from alohamini.simulation.assets.provenance import file_sha256
from alohamini.simulation.embodichain import ENGINE_VERSION, REVISION, SDK_VERSION, sdk_path

ARCHIVE_SHA256 = "43bb9d2f9d6dcd295dc8d5a518bc7274f17a09f2bc9ac82e510d1a49932d86a1"
ENGINE = f"dexsim_engine-{ENGINE_VERSION}-cp312-cp312-manylinux_2_31_x86_64.whl"
ENGINE_SHA256 = "f3614df6efd226fc0f2b23ef5a490844f470b3139514b54276fc1be59653fc4b"


def _download(path, url, digest):
    if path.is_file() and file_sha256(path) == digest:
        return path
    with TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        with urlopen(url, timeout=90) as response, tmp.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if file_sha256(tmp) != digest:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        tmp.replace(path)
    return path


def _prepare_source(archive, directory):
    with tarfile.open(archive) as source:
        source.extractall(directory, filter="data")
    root = directory / f"EmbodiChain-{REVISION}"
    (root / "VERSION").write_text(SDK_VERSION + "\n")
    return root


def _sdk_differences(directory):
    packages = {dist.name: dist.version for dist in metadata.distributions(path=[str(directory)])}
    result = []
    for name, module, expected in (
        ("embodichain", "embodichain", SDK_VERSION),
        ("dexsim-engine", "dexsim", ENGINE_VERSION),
    ):
        installed = packages.get(name) if (directory / module / "__init__.py").is_file() else None
        if installed != expected:
            result.append({"package": name, "installed": installed, "expected": expected})
    return result


def missing_components():
    import tomllib

    adapter = Path(__file__).resolve().parent
    project = tomllib.loads((adapter / "pyproject.toml").read_text())["project"]
    name, expected = project["name"], project["version"]
    result = _sdk_differences(sdk_path())
    try:
        distribution = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        installed = None
    else:
        installed = distribution.version
        origin = json.loads(distribution.read_text("direct_url.json") or "{}")
        if installed == expected and (
            not origin.get("dir_info", {}).get("editable") or origin.get("url") != adapter.as_uri()
        ):
            installed = origin.get("url", "non-editable")
    if installed != expected:
        result.append({"package": name, "installed": installed, "expected": expected})
    return result


def _install_sdk(directory):
    cache = WorkspacePaths().root / "cache" / "embodichain"
    cache.mkdir(parents=True, exist_ok=True)
    archive = _download(
        cache / f"{REVISION}.tar.gz",
        f"https://codeload.github.com/annncatto/EmbodiChain/tar.gz/{REVISION}",
        ARCHIVE_SHA256,
    )
    engine = _download(
        cache / ENGINE, f"http://pyp.open3dv.site:2345/packages/{ENGINE}", ENGINE_SHA256
    )
    # Install the vendor files unmodified. The PC locks supply the Python
    # dependencies of the supported tasks, excluding other engines and trainers.
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        staging = Path(temp)
        source = _prepare_source(archive, staging)
        target = staging / "sdk"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
                "--no-index",
                "--target",
                target,
                source,
                engine,
            ],
            check=True,
        )
        if _sdk_differences(target):
            raise RuntimeError("Incomplete EmbodiChain or DexSim SDK")
        previous = staging / "previous"
        if directory.exists():
            directory.rename(previous)
        try:
            target.rename(directory)
        except BaseException:
            if previous.exists():
                previous.rename(directory)
            raise


def install():
    """Called under the environment sync lock after installing the PC requirements."""
    if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "x86_64", (3, 12)):
        raise RuntimeError("EmbodiChain requires Linux x86-64 and Python 3.12.")
    directory = sdk_path()
    if _sdk_differences(directory):
        _install_sdk(directory)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-build-isolation",
            "-e",
            Path(__file__).resolve().parent,
        ],
        check=True,
    )


if __name__ == "__main__":
    from alohamini.environment import main

    raise SystemExit(main(["sync", "--role", "pc"]))

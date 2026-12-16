"""Install the pinned AlohaMini physical model and PC-compatible simulation stack."""

import platform
import shutil
import subprocess
import sys
import tarfile
import venv
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from alohamini.paths import WorkspacePaths
from alohamini.simulation.assets.provenance import file_sha256
from alohamini.simulation.cli import EMBODICHAIN_ENV

REVISION = "32bb13b7426f1599c2e7cbdaf09e3028c77ce4bc"
ARCHIVE_SHA256 = "43bb9d2f9d6dcd295dc8d5a518bc7274f17a09f2bc9ac82e510d1a49932d86a1"
ENGINE = "dexsim_engine-0.7.0rc1-cp312-cp312-manylinux_2_31_x86_64.whl"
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
    # Only the Python 3.12 dependency profile changes. Keep the model and engine intact.
    manifest = root / "pyproject.toml"
    content = manifest.read_text()
    for old, new in (
        ("lerobot[training]==0.6.1", "lerobot[training]==0.7.1"),
        ("torch>=2.11,<2.12", "torch==2.15.0"),
        ("torchvision>=0.26,<0.27", "torchvision==0.29.2"),
        ("torchcodec>=0.11.1,<0.12", "torchcodec==0.17.0"),
    ):
        if content.count(old) != 1:
            raise ValueError(f"Unexpected EmbodiChain dependency declaration for {old}")
        content = content.replace(old, new)
    manifest.write_text(content)
    (root / "VERSION").write_text(f"0.3.3+alohamini.{REVISION[:7]}\n")
    return root


def main():
    if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "x86_64", (3, 12)):
        raise SystemExit("EmbodiChain requires Linux x86-64 and Python 3.12.")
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
    env = EMBODICHAIN_ENV.expanduser()
    if not (env / "pyvenv.cfg").is_file():
        venv.create(env, with_pip=True, symlinks=True)
    python = env / "bin" / "python"
    adapter = Path(__file__).resolve().parent
    with TemporaryDirectory() as staging:
        source = _prepare_source(archive, Path(staging))
        subprocess.run(
            [python, "-m", "pip", "install", "-e", ".[agents]", "-e", adapter, source, engine],
            cwd=adapter.parents[1],
            check=True,
        )
    subprocess.run([python, "-m", "pip", "check"], check=True)
    subprocess.run(
        [python, "-I", "-c", "import torch; print(torch.ones(1, device='cuda'))"], check=True
    )
    print(f"EmbodiChain installed in {env}")


if __name__ == "__main__":
    main()

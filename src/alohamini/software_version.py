"""Cached identity of the Python source actually loaded by this process."""

from __future__ import annotations

import hashlib
import os
import subprocess
from functools import lru_cache
from importlib import metadata
from pathlib import Path

_EXCLUDED = {".git", "__pycache__", "docs", "tests"}


def _package_root() -> Path:
    return Path(__file__).resolve().parent


def _package_version() -> str | None:
    try:
        version = metadata.version("alohamini-platform")
        return version if isinstance(version, str) and version else None
    except (metadata.PackageNotFoundError, OSError, ValueError, UnicodeError):
        return None


# Compare Host dependencies independently of training, policies and PC applications.
_CONTROL_DIRS = {"hardware", "runtime", "model", "calibration"}
_CONTROL_FILES = {
    "__init__.py", "_validation.py", "client.py", "errors.py", "paths.py", "protocol.py",
    "schema.py", "software_version.py",
    "kinematics/__init__.py", "kinematics/base.py",
    "perception/__init__.py", "perception/rgbd.py",
    "simulation/__init__.py", "simulation/actuators.py", "simulation/description.py",
    "simulation/frames.py", "simulation/gravity.py",
}
_CONTROL_ROOTS = _CONTROL_DIRS | {name.split("/")[0] for name in _CONTROL_FILES if "/" in name}


def _source_sha256(root: Path, *, control=False) -> str | None:
    def failed(error):
        raise error

    try:
        files = []
        for directory, children, names in os.walk(root, onerror=failed):
            children[:] = [name for name in children if name not in _EXCLUDED]
            if control and Path(directory) == root:
                children[:] = [name for name in children if name in _CONTROL_ROOTS]
            # Never report a partial digest if a package contains an external
            # directory link that the traversal would otherwise silently skip.
            if any((Path(directory) / name).is_symlink() for name in children):
                return None
            files.extend(Path(directory) / name for name in names if name.endswith(".py"))
        if not files:
            return None
        if control and not all((root / part).is_dir() for part in _CONTROL_DIRS):
            return None
        digest = hashlib.sha256(
            b"alohamini-control-v1\x00" if control else b"alohamini-python-source-v1\x00"
        )
        for path in sorted(files, key=lambda value: value.relative_to(root).as_posix()):
            subpath = path.relative_to(root)
            name = subpath.as_posix()
            if control and name not in _CONTROL_FILES and subpath.parts[0] not in _CONTROL_DIRS:
                continue
            relative = name.encode("utf-8")
            content = path.read_bytes()
            if control:
                content = content.replace(b"\r\n", b"\n")
            for value in (relative, content):
                digest.update(len(value).to_bytes(8, "big"))
                digest.update(value)
        return digest.hexdigest()
    except (OSError, UnicodeError, ValueError):
        return None


def _git_output(root: Path, *arguments: str) -> str:
    # Inherited Git location overrides must not identify another checkout.
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    result = subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=0.5,
        env=environment,
    )
    return result.stdout.strip()


def _git_revision(root: Path) -> str | None:
    try:
        # Let Git resolve its worktree paths, including Windows short names and junctions.
        tracked = _git_output(root, "ls-files", "--error-unmatch", "--", "__init__.py")
        if tracked != "__init__.py":
            return None
        revision = _git_output(root, "rev-parse", "--verify", "HEAD")
        if len(revision) not in (40, 64) or any(c not in "0123456789abcdef" for c in revision):
            return None
        return revision
    except (OSError, subprocess.SubprocessError, UnicodeError, ValueError):
        return None


def software_identity() -> dict:
    """Return a detached copy of this process's startup identity.

    Source identity includes relative Python paths and bytes, independent of
    Git, checkout location and working directory. Unavailable fields are None.
    """
    return _cached_identity().copy()


@lru_cache(maxsize=1)
def _cached_identity() -> dict:
    try:
        root = _package_root()
    except (OSError, RuntimeError):
        root = None
    revision = _git_revision(root) if root is not None else None
    branch = None
    if revision is not None:
        try:
            branch = _git_output(root, "branch", "--show-current") or None
        except (OSError, subprocess.SubprocessError, UnicodeError, ValueError):
            pass
    return {
        "schema_version": 1,
        "package_version": _package_version(),
        "source_sha256": _source_sha256(root) if root is not None else None,
        "control_sha256": _source_sha256(root, control=True) if root is not None else None,
        "git_revision": revision,
        "git_branch": branch,
    }


# Keep the existing cache controls without exposing the cached dictionary.
software_identity.cache_clear = _cached_identity.cache_clear
software_identity.cache_info = _cached_identity.cache_info

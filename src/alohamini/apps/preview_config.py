"""Per-user settings for the local Rerun Viewer."""

import json
import os
import platform
import sys
import tempfile
from pathlib import Path

_DRM_ROOT = Path("/sys/class/drm")


def _vulkan_manifest_dirs() -> list[Path]:
    home = Path.home()
    roots = [
        os.environ.get("XDG_CONFIG_HOME") or str(home / ".config"),
        *(os.environ.get("XDG_CONFIG_DIRS") or "/etc/xdg").split(os.pathsep),
        "/usr/local/etc",
        "/etc",
        os.environ.get("XDG_DATA_HOME") or str(home / ".local/share"),
        *(os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(os.pathsep),
    ]
    return [Path(root) / "vulkan/icd.d" for root in roots if Path(root).is_absolute()]


def _has_intel_render_device() -> bool:
    for vendor in _DRM_ROOT.glob("renderD*/device/vendor"):
        try:
            if vendor.read_text(encoding="ascii").strip() == "0x8086":
                return True
        except OSError:
            continue
    return False


def find_intel_vulkan_driver() -> Path:
    if sys.platform != "linux" or sys.maxsize < 2**32:
        raise ValueError("--intel requires 64-bit Linux")
    if not _has_intel_render_device():
        raise ValueError("No Intel graphics render device found")

    # Select Mesa ANV for the current architecture, excluding HasVK, software
    # drivers and 32-bit compatibility manifests on a 64-bit installation.
    names = (f"intel_icd.{platform.machine()}.json", "intel_icd.json")
    for directory in _vulkan_manifest_dirs():
        for name in names:
            manifest = directory / name
            try:
                content = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            icd = content.get("ICD") if isinstance(content, dict) else None
            if isinstance(icd, dict):
                library = icd.get("library_path")
                if (
                    icd.get("library_arch", "64") == "64"
                    and isinstance(library, str)
                    and Path(library).name == "libvulkan_intel.so"
                ):
                    return manifest
    raise ValueError(
        "Intel Mesa Vulkan driver manifest not found. Use --vulkan-driver-file for a custom path."
    )


def preview_config_path() -> Path:
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return config_home / "alohamini" / "rerun.json"


def _validate_driver(value: str | None, config: Path) -> Path:
    if not isinstance(value, str) or not Path(value).is_absolute() or not Path(value).is_file():
        raise ValueError(f"vulkan_driver_file must be an existing absolute path ({config})")
    return Path(value)


def read_vulkan_driver(config: Path) -> Path | None:
    try:
        settings = json.loads(config.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read Rerun Viewer settings at {config}: {exc}") from exc
    driver = settings.get("vulkan_driver_file") if isinstance(settings, dict) else None
    return _validate_driver(driver, config)


def save_vulkan_driver(config: Path, driver_file: str | Path) -> Path:
    driver = _validate_driver(str(Path(driver_file).expanduser()), config)
    config.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=config.parent, prefix=".rerun-", encoding="utf-8", delete=False
        ) as output:
            temporary = Path(output.name)
            json.dump({"vulkan_driver_file": str(driver)}, output, indent=2)
            output.write("\n")
        temporary.replace(config)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return driver

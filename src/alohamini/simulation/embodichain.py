"""Location of the verified simulator SDK in the active PC environment."""

import sys
from pathlib import Path

REVISION = "32bb13b7426f1599c2e7cbdaf09e3028c77ce4bc"
ENGINE_VERSION = "0.7.0rc1"
SDK_VERSION = f"0.3.3+alohamini.{REVISION[:7]}"


def sdk_path():
    return (
        Path(sys.prefix) / "share" / "alohamini" / f"embodichain-{REVISION[:12]}-{ENGINE_VERSION}"
    )


def activate_sdk():
    """Expose the native SDK only to processes using the simulation adapter."""
    directory = sdk_path()
    if directory.is_dir() and str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

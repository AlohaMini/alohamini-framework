"""Check the released Host environment inputs before inspection or synchronization."""

import hashlib
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    if sys.argv[1:] != ["check"]:
        raise SystemExit("Usage: python env/dependencies.py check")
    root = Path(__file__).resolve().parents[1]
    expected = json.loads((root / "env/host-release.json").read_text())
    for name, digest in expected.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Host release file differs from manifest: {name}")

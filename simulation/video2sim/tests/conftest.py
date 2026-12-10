"""Use the checkout as a fallback for source-only test runs."""

import sys
from importlib.util import find_spec
from pathlib import Path

if find_spec("video2sim") is None:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

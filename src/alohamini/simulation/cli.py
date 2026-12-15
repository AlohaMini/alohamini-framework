"""Launch EmbodiChain tasks with the simulator's Python environment."""

import os
import subprocess
from importlib.util import find_spec
from pathlib import Path


def main(argv: list[str]) -> int:
    configured = os.environ.get("ALOHAMINI_EMBODICHAIN_PYTHON")
    if not configured and find_spec("alohamini_embodichain") is not None:
        from alohamini_embodichain.cli import main as simulate

        return simulate(argv)

    python = Path(configured or "~/.venvs/embodichain/bin/python").expanduser().absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise RuntimeError(
            f"Simulation interpreter unavailable at {python}. "
            "Install the EmbodiChain environment from docs/install.md, section 4, "
            "or set ALOHAMINI_EMBODICHAIN_PYTHON to its Python executable."
        )
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)
    if (python.parent.parent / "pyvenv.cfg").is_file():
        env["VIRTUAL_ENV"] = str(python.parent.parent)
    env["PATH"] = os.pathsep.join([str(python.parent), *os.get_exec_path(env)])
    return subprocess.run(
        [str(python), "-I", "-m", "alohamini_embodichain.cli", *argv], env=env
    ).returncode

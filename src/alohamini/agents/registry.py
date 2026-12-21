"""Structured agents use the common loop. Fast-RUA owns its episode."""

from alohamini.agents import fast_rua
from alohamini.agents.neso import Neso
from alohamini.agents.ora import Ora

AGENTS = {"fast_rua": fast_rua, "ora": Ora, "neso": Neso}

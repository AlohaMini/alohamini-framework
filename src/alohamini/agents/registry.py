"""Agent drivers accept the same observation and produce a single decision."""

from alohamini.agents.fast_rua.adapter import FastRua
from alohamini.agents.neso import Neso
from alohamini.agents.ora import Ora

AGENTS = {"fast_rua": FastRua, "ora": Ora, "neso": Neso}

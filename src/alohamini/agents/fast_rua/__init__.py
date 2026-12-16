"""Fast-RUA code-as-action adapter."""

from pathlib import Path

from alohamini.paths import WorkspacePaths


def add_source_argument(parser):
    """Use the same Fast-RUA checkout for interaction, evaluation and training."""
    parser.add_argument(
        "--source",
        type=Path,
        default=WorkspacePaths().root / "tools" / "Fast-RUA",
        help="Local Fast-RUA checkout (default: %(default)s)",
    )

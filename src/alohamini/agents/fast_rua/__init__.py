"""Fast-RUA code-as-action adapter."""

from pathlib import Path

from alohamini.paths import WorkspacePaths

LOCAL_MODELS = ("4B-SFT", "9B-SFT", "27B-SFT", "27B-RL", "27B-Real")


def local_model_path(value: str) -> Path:
    """Resolve a Fast-RUA preset. Explicit paths such as ./9B stay literal."""
    name = f"{value}-SFT" if value in ("4B", "9B", "27B") else value
    if name in LOCAL_MODELS:
        return WorkspacePaths().pretrained / f"Fast-RUA-{name}"
    return Path(value).expanduser()


def add_source_argument(parser):
    """Use the same Fast-RUA checkout for interaction, evaluation and training."""
    parser.add_argument(
        "--source",
        type=Path,
        default=WorkspacePaths().root / "tools" / "Fast-RUA",
        help="Local Fast-RUA checkout (default: %(default)s)",
    )

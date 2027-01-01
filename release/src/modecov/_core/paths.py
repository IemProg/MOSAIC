"""Filesystem layout (single source of truth)."""
import os
from pathlib import Path


def _default_root() -> str:
    return str(Path(__file__).resolve().parents[2])


def _default_data(root: str) -> str:
    sibling = Path(root).parent / f"{Path(root).name}_data"
    if sibling.is_dir():
        return str(sibling)
    return str(Path(root) / "data_images")


ROOT = os.environ.get("MOSAIC_ROOT") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "protocol")
DATA = os.environ.get("MOSAIC_DATA") or os.path.join(ROOT, "_data")
PROMPTS = os.path.join(ROOT, "data", "prompts")
RESULTS = os.path.join(ROOT, "results")
IMAGES = os.path.join(DATA, "images")
WEIGHTS = os.path.join(DATA, "weights")
EXT = os.path.join(DATA, "ext")


def run_dir(family: str, member: str, bench: str, tag: str = "") -> str:
    """results/<family>/<member>/<bench>[__tag]/ : index + scores jsonl (small files)."""
    b = bench + (f"__{tag}" if tag else "")
    return os.path.join(RESULTS, family, member, b)


def image_dir(family: str, member: str, bench: str, tag: str = "") -> str:
    b = bench + (f"__{tag}" if tag else "")
    return os.path.join(IMAGES, family, member, b)

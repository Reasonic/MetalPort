"""Build the selected dense schedule and control for an independent shape sweep."""

from .build_engine import shared_sources, tiled_sources
from .build_short_q6 import HASHES
from .build_moe import build_variants

MODES = ("control", "densefinal")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return (shared_sources if mode == "control" else tiled_sources)(raw, "q5four")


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

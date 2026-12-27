"""Decode one packed Q5 panel for two disjoint prompt accumulators."""
from . import build_long_gate, build_dense_reuse
from .build_short_q6 import HASHES
from .build_moe import build_variants

MODES = ("control", "proofPanelShare")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_long_gate.patch_sources(raw, "longGateLaunch")
    return src if mode == "control" else build_dense_reuse.schedule(src, "twin")


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

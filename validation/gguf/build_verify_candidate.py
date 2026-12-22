"""Compare the checked recurrent replay path with selective short Q5_K tiling."""

from . import build_replay
from .build_moe import build_variants
from .build_short_blocks import HASHES, tune_rows
from .build_long_blocks import extend_q8

MODES = ("packed", "narrow64", "replay", "replay16", "combined")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    base = "packed" if mode in ("packed", "narrow64") else "replay"
    src = build_replay.patch_sources(raw, base)
    if mode in ("narrow64", "combined"):
        src = extend_q8(src, 64, narrow=True)
    return tune_rows(src, 2, large_q5=True) if mode in ("replay16", "combined") else src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

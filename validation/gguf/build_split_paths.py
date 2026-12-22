"""Isolate expert execution from Q5 layout on the same verifier and trace."""

from .build_block_selected import HASHES, compose
from .build_moe import build_variants

MODES = ("eight", "expert", "dense", "selected")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return compose(
        raw, expert=mode in ("expert", "selected"), dense=mode in ("dense", "selected")
    )


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

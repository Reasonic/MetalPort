"""OPTIONAL, not bit-exact: every accepted optional part together, plus my exact parts on top.

topTile: t_decode_best:expertHalfTile (bestPrompt, INT8 experts, half outputs, matrix-unit checks)
         + the exact folds and fewer waits of t_prompt_more + no dead work in the draft replay (t_prompt_dead).
topBase: the parent alone, a fair control in the same job.
"""
from . import build_t_decode_best as best
from . import build_t_prompt_dead as dead
from . import build_t_prompt_more as more
from .build_moe import build_variants

HASHES = {**best.HASHES, **more.HASHES}
MODES = ("topBase", "topTile", "topTileAudit")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = {**raw, **best.patch_sources({f: raw[f] for f in best.HASHES}, "expertHalfTile")}
    if mode == "topBase":
        return src
    audit = mode.endswith("Audit")
    return dead.apply(more.apply(src, more.PARTS, audit), audit)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

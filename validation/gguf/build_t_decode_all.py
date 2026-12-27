"""Candidates for the two final builds. Everything is patched onto copies, nothing on by default.

Exact output (same token IDs, text and target scores as exactStack):
  allExact: t_prompt_more:moreAll + cheap draft head.
NOT bit-exact:
  allTile: t_expert_best:expertBestHalf + moreAll's folds + matrix-unit checks.
  allHead: allTile + two-step head for draft and check.
Modes ending in Chain add cycle's queued draft steps and need its worker (build_t_cycle_worker.py).
"""
import hashlib
from pathlib import Path

from . import build_t_cycle_chain as chain
from . import build_t_decode_head as head
from . import build_t_decode_tile as tile
from . import build_t_expert_best as expert
from . import build_t_prompt_more as more
from .build_moe import build_variants

# Staging names a build after this file only, so a change below it must change it.
PARENTS_SHA = "cd406aca238a"
USED = ("build_t_cycle_chain.py", "t_cycle_chain.h", "build_t_decode_head.py", "build_t_decode_tile.py", "build_t_expert_best.py", "build_t_expert_half.py",
        "build_t_expert_int8.py", "build_t_prompt_best.py", "build_t_prompt_blocks.py", "build_t_prompt_exact.py", "build_t_prompt_late.py",
        "build_t_prompt_more.py", "build_t_prompt_short.py", "build_t_prompt_stage.py", "build_t_prompt_streams.py")


def digest():
    return hashlib.sha256(b"".join(Path(__file__).with_name(f).read_bytes() for f in USED)).hexdigest()[:12]


if PARENTS_SHA != digest():
    raise ImportError("A parent builder changed: update PARENTS_SHA")

BASES = ("moreExact", "allExact", "allTile", "allHead")
MODES = BASES + tuple(m + "Chain" for m in BASES)
HASHES = {**expert.HASHES, **more.HASHES, **head.HASHES, **chain.HASHES}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    name = mode.removesuffix("Chain")
    if name.endswith("Exact"):
        src = {**raw, **more.patch_sources({f: raw[f] for f in more.HASHES}, "moreAll")}
        if name == "allExact":
            src = head.add(src, target=False, tiles=False)
    else:
        src = {**raw, **expert.patch_sources({f: raw[f] for f in expert.HASHES}, "expertBestHalf")}
        src = tile.add(more.apply(src, more.PARTS, False), "tileAttnWide")
        if name == "allHead":
            src = head.add(src, target=True, tiles=True)
    return chain.apply(src) if mode.endswith("Chain") else src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

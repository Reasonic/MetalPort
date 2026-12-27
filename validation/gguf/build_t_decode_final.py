"""The two final candidates. Everything is patched onto copies, nothing is on by default.

finalExact: exact design. prompt's moreAll + fewQuick. Same token IDs, text and target scores as exactStack.
finalTile: NOT bit-exact. t_decode_all:allTile + fewQuick + expert's kernels for any token count.
finalHead: NOT bit-exact. finalTile + two-step output head. Scores more than 12 below the best stay approximate, so it is for
  greedy picking only: switch it off for grammars, logit bias, penalties or sampling.
Modes ending in Chain add cycle's queued draft steps and need its worker (build_t_cycle_worker.py).
"""
import hashlib
from pathlib import Path

from . import build_t_cycle_chain as chain
from . import build_t_decode_all as everything
from . import build_t_expert_any as counts
from . import build_t_prompt_few as few
from .build_moe import build_variants

# Staging names a build after this file only, so a change below it must change it.
PARENTS_SHA = "4fa678c1229e"
USED = ("build_t_decode_all.py", "build_t_expert_any.py", "build_t_prompt_few.py")


def digest():
    return hashlib.sha256(b"".join(Path(__file__).with_name(f).read_bytes() for f in USED)).hexdigest()[:12]


if PARENTS_SHA != digest():
    raise ImportError("A parent builder changed: update PARENTS_SHA")

FEW = "fewQuick"   # the group prompt froze
BASES = {"finalExact": "moreExact", "finalTile": "allTile", "finalHead": "allHead"}
MODES = tuple(BASES) + tuple(m + "Chain" for m in BASES)
HASHES = {**everything.HASHES, **few.HASHES, **counts.HASHES}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    name = mode.removesuffix("Chain")
    src = few.apply(everything.patch_sources(raw, BASES[name]), few.GROUPS[FEW])
    if name != "finalExact":
        src = counts.apply(src)
    return chain.apply(src) if mode.endswith("Chain") else src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

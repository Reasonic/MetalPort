"""Test builder for a fault in t_cycle_chain.h: the staging ring did not wrap when it was exactly full, and wrote behind its end.

exactFix / tileFix / headFix / fastFix: the frozen finalExactChain, finalTileChain, finalHeadChain and fastTileChain with that one condition repaired.
...Small: a ring of 4 MB instead of 64, so it wraps 16 times as often. ...SmallOld: the same small ring WITHOUT the repair, to show the fault.
All but ...Fix print MPTRACE RING when the ring was exactly full.
Needs the chained worker, unchanged.
"""
from . import build_t_decode_final as final
from . import build_t_profile_final as fast
from .build_moe import build_variants, replace_once
from .build_t_cycle_chain import CONTEXT

PARENTS = {"exact": (final, "finalExactChain"), "tile": (final, "finalTileChain"), "head": (final, "finalHeadChain"), "fast": (fast, "fastTileChain")}
MODES = tuple(p + k for p in PARENTS for k in ("Fix", "FixAudit", "Small", "SmallOld"))
HASHES = {**final.HASHES, **fast.HASHES}


def repair(text):
    text = replace_once(text, "    // Never write over bytes that a queued copy may still read.\n",
                        "    const bool wrap = mp_chain.head + room > MP_CHAIN_STAGE;   // also when the ring is exactly full\n"
                        "    // Never write over bytes that a queued copy may still read.\n")
    return replace_once(text, "    if (skip) mp_chain.head = 0;\n", "    if (wrap) mp_chain.head = 0;\n")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    kind = next(p for p in PARENTS if mode.startswith(p))
    parent, name = PARENTS[kind]
    src = {**raw, **parent.patch_sources({f: raw[f] for f in parent.HASHES}, name)}
    if not mode.endswith("Old"):
        src[CONTEXT] = repair(src[CONTEXT])
    if not mode.endswith("Fix"):
        mark = "    const size_t at = mp_chain.head;\n"
        src[CONTEXT] = replace_once(src[CONTEXT], "    const size_t room = (size + 255) & ~(size_t) 255;\n", "    const size_t room = (size + 255) & ~(size_t) 255;\n    const bool full = mp_chain.head == MP_CHAIN_STAGE;\n")
        src[CONTEXT] = replace_once(src[CONTEXT], mark, mark + '    if (full) fprintf(stderr, "MPTRACE RING full, next bytes at %zu\\n", at);\n')
    if "Small" in mode:
        src[CONTEXT] = replace_once(src[CONTEXT], "#define MP_CHAIN_STAGE (64u << 20)", "#define MP_CHAIN_STAGE (4u << 20)")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

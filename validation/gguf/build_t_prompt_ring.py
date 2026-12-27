"""Test builds for the draft input ring of t_cycle_chain.h, on top of decode's corrected finalExactChain.

mp_chain.since counts the bytes staged since the last wait. Only tokens() and a drain reset it, and tokens() runs only when two or more
drafts are chained. With one draft per cycle the counter grows until a graph no longer fits, and the worker aborts.
ringOpen: decode's build, plus a report of the counter. ringDrain: hold also drains between graphs once half of the ring is used.
"""
import hashlib
from pathlib import Path

from . import build_t_decode_fixed as fixed
from .build_moe import build_variants, replace_once
from .build_t_cycle_chain import CONTEXT

FIXED_SHA = "c3dc783cb57d"
HASHES, MODES = fixed.HASHES, ("ringOpen", "ringDrain")
if hashlib.sha256(Path(fixed.__file__).read_bytes()).hexdigest()[:12] != FIXED_SHA:
    raise ImportError("The corrected freeze changed")
HOLD = "static void mp_chain_hold(bool on) { mp_chain.hold = on && mp_chain.ready; }\n"
COUNT = """static void mp_chain_hold(bool on) {
    static long graphs = 0; static size_t top = 0;
    if (on) {
        if (mp_chain.since > top + (4u << 20)) { top = mp_chain.since; fprintf(stderr, "MPRING hold %ld since %zu\\n", graphs, top); }
        ++graphs;
    }
"""
DRAIN = """    // Without a chain of drafts nothing else resets the count. No copy is pending here, so waiting is safe.
    if (on && mp_chain.ready && !mp_chain.n_copies && mp_chain.since > MP_CHAIN_STAGE/2) { fprintf(stderr, "MPRING drain\\n"); mp_chain_drain(); }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = fixed.patch_sources(raw, "finalExactChain")
    src[CONTEXT] = replace_once(src[CONTEXT], HOLD, COUNT + (DRAIN if mode == "ringDrain" else "") + "    mp_chain.hold = on && mp_chain.ready;\n}\n")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

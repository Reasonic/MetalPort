"""Corrected freeze: the chained builds with two repairs in the 64 MB ring for draft inputs. Kernels and results are unchanged.

1. The ring did not wrap when it was exactly full, and wrote behind the buffer. Long answers could stop the worker.
2. The count of bytes in flight was only reset by a chain of two or more drafts. With one draft per cycle, or none, it grew until the
   worker stopped itself. Now a new group of graphs first waits for the GPU once half of the ring is in use.
finalExactChain: exact design. finalTileChain, finalHeadChain (greedy picking only), fastTileChain, fastHeadChain: NOT bit-exact.
Each is the build of the same name in build_t_decode_final.py or build_t_profile_final.py, and needs the same worker.
"""
import hashlib
from pathlib import Path

from . import build_t_decode_final as final
from . import build_t_profile_final as fast
from .build_moe import build_variants, replace_once
from .build_t_cycle_chain import CONTEXT

# Staging names a build after this file only, so a change below it must change it.
PARENTS_SHA = "9a130e8c9c0c"
USED = ("build_t_decode_final.py", "build_t_profile_final.py", "build_t_profile_direct.py", "build_t_profile_fine8.py",
        "build_t_profile_stream8.py", "build_t_cycle_chain.py", "t_cycle_chain.h")


def digest():
    return hashlib.sha256(b"".join(Path(__file__).with_name(f).read_bytes() for f in USED)).hexdigest()[:12]


if PARENTS_SHA != digest():
    raise ImportError("A parent builder changed: update PARENTS_SHA")

PARENTS = {"finalExactChain": final, "finalTileChain": final, "finalHeadChain": final, "fastTileChain": fast, "fastHeadChain": fast}
MODES = tuple(PARENTS)
HASHES = {**final.HASHES, **fast.HASHES}


def repair(text):
    text = replace_once(text, "    // Never write over bytes that a queued copy may still read.\n",
                        "    const bool wrap = mp_chain.head + room > MP_CHAIN_STAGE;   // also when the ring is exactly full\n"
                        "    // Never write over bytes that a queued copy may still read.\n")
    text = replace_once(text, "    if (skip) mp_chain.head = 0;\n", "    if (wrap) mp_chain.head = 0;\n")
    return replace_once(text, "static void mp_chain_hold(bool on) { mp_chain.hold = on && mp_chain.ready; }\n", """\
static void mp_chain_hold(bool on) {
    // No copy is pending between graphs, so waiting is safe here.
    if (on && mp_chain.ready && !mp_chain.n_copies && mp_chain.since > MP_CHAIN_STAGE/2) mp_chain_drain();
    mp_chain.hold = on && mp_chain.ready;
}
""")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    parent = PARENTS[mode]
    src = {**raw, **parent.patch_sources({f: raw[f] for f in parent.HASHES}, mode)}
    src[CONTEXT] = repair(src[CONTEXT])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

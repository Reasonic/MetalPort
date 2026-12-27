"""Count actual compact expert dispatches. Never use this build for timing."""
from collections import Counter

from . import build_compact_input as candidate
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "auditPrepared")
PREFIX = "MPTRACE PREPARED "
MARKER = "                ctx->count_fusions(pair);"
LOG = r"""
                if (next_down) {
                    std::fprintf(stderr, "MPTRACE PREPARED %d %lld %lld %lld\n",
                        int(prepared), (long long)ne00, (long long)ne20,
                        (long long)op->src[2]->ne[1]);
                }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = candidate.patch_sources(raw, "proofCompactInput")
    if mode == "auditPrepared":
        src[HOST] = replace_once(src[HOST], MARKER, LOG + MARKER)
    return src


def summary(lines):
    counts = {}
    for line in lines:
        if not line.startswith(PREFIX):
            continue
        flag, width, routes, tokens = map(int, line[len(PREFIX):].split())
        shape = width, routes, tokens
        if flag not in (0, 1) or min(shape) <= 0 or max(shape) >= 2**31 or tokens < 256:
            raise ValueError("Unexpected compact dispatch")
        counts.setdefault(shape, Counter())["prepared" if flag else "fallback"] += 1
    if not counts:
        raise ValueError("No compact dispatch observed")
    return [{"shape": list(shape), "prepared": row["prepared"], "fallback": row["fallback"]}
            for shape, row in sorted(counts.items())]


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

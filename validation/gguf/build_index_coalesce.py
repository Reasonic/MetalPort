"""Compact mask rows in coalesced SIMD stripes, with no per-thread arrays."""
from . import build_proof
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES

MODES = ("control", "indexCoalesce")
AUX = "kernels/fa_aux.metal"
ANCHOR = "    // each thread handles a contiguous slice of the mask row"
STRIPES = """    threadgroup int stripe_totals[8];
    if (args.mp_packed && ntg.x == 256 && n > 0 && n <= 65535) {
        const int sid = tiitg/32;
        const int lane = tiitg%32;
        const int stride = ((n+255)/256)*32;
        const int begin = sid*stride;
        const int end = min(n, begin+stride);
        const device ushort * bits = (const device ushort *)pm;
        int own = 0;
        for (int col = begin+lane; col < end; col += 32)
            own += int((bits[col] & 0x7c00u) != 0x7c00u);
        const int subtotal = simd_sum(own);
        if (lane == 0) stripe_totals[sid] = subtotal;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int prefix = 0;
        int total = 0;
        FOR_UNROLL (int i = 0; i < 8; ++i) {
            if (i < sid) prefix += stripe_totals[i];
            total += stripe_totals[i];
        }
        // All lanes execute both collectives even at a partial last stripe.
        const int stop = min(prefix + subtotal, args.n_kv_max);
        for (int b = begin; b < end && prefix < stop; b += 32) {
            const int col = b+lane;
            const uint value = col < end ? uint(bits[col]) : 0x7c00u;
            const int live = int((value & 0x7c00u) != 0x7c00u);
            const int dst = prefix + simd_prefix_exclusive_sum(live);
            if (live && dst < stop) pidx[dst] = as_type<int>(uint(col) | (value << 16));
            prefix += simd_sum(live);
        }
        for (int j = min(total,args.n_kv_max)+tiitg; j < args.n_kv_max_padded; j += 256)
            pidx[j] = -1;
        return;
    }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "indexCoalesce":
        src[AUX] = replace_once(src[AUX], ANCHOR, STRIPES + ANCHOR)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Build the staged b13044 control and the Q8 / sparse locality experiment."""

from . import build_stage_v10 as previous
from .build_moe import build_variants, replace_once
from .build_prefill import HOST, VEC
from .build_prefill_v2 import MATMUL

# A Q8_0 block is 34 bytes. Even a 4-byte aligned base does not imply
# aligned int loads on alternating blocks. Use pairs of ushort loads.
Q8 = """    if (is_same<T1, float>::value && is_same<block_q, block_q8_0>::value &&
            M >= 512 && N >= 256 && K%32 == 0) {
        static_assert(NRA == 64 && NUM_THREADS == 128 && N_MM_NK_TOTAL == 32,
                      "Expected two lanes per Q8 weight row");
        static_assert(alignof(block_q8_0) >= 2, "Expected half-aligned Q8 blocks");
        const int r = min(ra + int(tiitg/2), M - 1);
        const device block_q8_0 * row = (const device block_q8_0 *)(srcA + args.nb01*r + offset0);
        for (int k = 0; k < K; k += 32) {
            const device block_q8_0 * q = row + k/32;
            const device ushort * data = (const device ushort *)q->qs + 8*(tiitg%2);
            SA_4x4 tile;
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                const char4 x = as_type<char4>(ushort2(data[2*j], data[2*j+1]));
                tile[j] = vec<SA, 4>(float4(x)*float(q->d));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            *(threadgroup SA_4x4 *)(sa + 16*tiitg) = tile;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto weights = tensor(sa, dextents<int, 2>(32, NRA));
            auto inputs = tensor(ptrB + k + uint64_t(rb)*strideB,
                dextents<int, 2>(32, N - rb), array<int, 2>({1, strideB}));
            mm.run(inputs, weights, cT);
        }
    } else
"""

# Only change the order of independent grouped queries. Every workgroup
# still reduces the same keys in the same order. iq1 guards the final stripe.
STRIPE = 16


def patch_sources(original, mode):
    if mode not in ("staged", "locality", "diagnostic"):
        raise ValueError(mode)
    result = previous.patch_sources(
        original, "diagnostic" if mode == "diagnostic" else "staged"
    )
    if mode == "staged":
        return result
    marker = "    // Each lane produces 16 adjacent weights."
    result[MATMUL] = replace_once(result[MATMUL], marker, Q8 + marker)
    result[HOST] = replace_once(
        result[HOST],
        "ne02/nqptg*8, (ne01 + 7)/8",
        f"ne02/nqptg*{STRIPE}, (ne01 + {STRIPE - 1})/{STRIPE}",
    )
    result[VEC] = replace_once(result[VEC], "(tgpig[0]/8)*Q", f"(tgpig[0]/{STRIPE})*Q")
    result[VEC] = replace_once(
        result[VEC],
        "tgpig[1]*8 + tgpig[0]%8",
        f"tgpig[1]*{STRIPE} + tgpig[0]%{STRIPE}",
    )
    return result


if __name__ == "__main__":
    build_variants(
        ("staged", "locality", "diagnostic"), previous.previous.HASHES, patch_sources
    )

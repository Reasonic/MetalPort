"""Overlap next-block Q8_0 decode with the current 32-wide tensor product."""
from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "q8Pipeline")
MARK = "    // Each lane produces 16 adjacent weights."
HOST_MARK = "        const size_t smem = paired ? 64*64*sizeof(ggml_fp16_t) : pipeline.smem;"
ALLOC = """        const bool mp_next = props_dev->has_tensor &&
                op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32 &&
                ne00 >= 512 && ne01 >= 128 && ne11 >= 256;
        const size_t smem = paired || (mp_next && pipeline.smem < 8192) ?
                64*64*sizeof(ggml_fp16_t) : pipeline.smem;"""
PIPE = """    if (is_same<T1, float>::value && is_same<block_q, block_q8_0>::value &&
            is_same<SA, half>::value && K >= 512 && K%32 == 0 && M >= 128 && N >= 256) {
        static_assert(NRA == 64 && NUM_THREADS == 128, "Unexpected Q8_0 thread layout");
        const int r = min(ra + int(tiitg/2), M - 1);
        const device block_q * row = (const device block_q *)(srcA + args.nb01*r + offset0);
        SA_4x4 pending;
        dequantize_func(row, tiitg%2, pending);
        for (int k = 0; k < K; k += 32) {
            threadgroup SA * page = sa + (k & 32)*NRA;
            *(threadgroup SA_4x4 *)(page + 16*tiitg) = pending;
            // All reads from the other page in the previous iteration
            // finish before that page can be reused in the next one.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (k+32 < K) dequantize_func(row + k/32 + 1, tiitg%2, pending);
            auto weights = tensor(page, dextents<int, 2>(32, NRA), array<int, 2>({1, 32}));
            auto inputs = tensor(ptrB + k + uint64_t(rb)*strideB,
                dextents<int, 2>(32, N - rb), array<int, 2>({1, strideB}));
            mm.run(inputs, weights, cT);
        }
    }
    else
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "q8Pipeline":
        src[HOST] = replace_once(src[HOST], HOST_MARK, ALLOC)
        src[MATMUL] = replace_once(src[MATMUL], MARK, PIPE+MARK)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

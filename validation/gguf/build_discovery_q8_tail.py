"""Use a bounded Q8_0 final panel instead of decoding replicated weight rows."""

from . import build_long_gate
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "q8TailPanel")

# Execute after the existing batch and tile-order mapping. Only the workgroup
# covering the last 1..16 rows changes. The same 128 threads participate in
# both barriers and MPP calls, including those with no dequantization work.
PANEL = """    if (is_same<block_q, block_q8_0>::value && is_same<T1, float>::value &&
        is_same<SA, half>::value && M >= NRA && M > ra && M-ra <= 16 &&
        N >= 256 && K >= 512 && K % 32 == 0) {
        static_assert(NRA == 64 && NRB == 128 && NUM_THREADS == 128, "Unexpected Q8 panel geometry");
        const int valid = M-ra;
        threadgroup half * panel = (threadgroup half *)shmem;
        auto narrow = tensor(panel, dextents<int, 2>(32, 16), array<int, 2>({1, 32}));
        mpp::tensor_ops::matmul2d<
            mpp::tensor_ops::matmul2d_descriptor(
                NRB, 16, static_cast<int>(dynamic_extent), false, true, true,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
            execution_simdgroups<4>> tail_mm;
        device float * dataB = (device float *)ptrB;
        auto dense = tensor(dataB, dextents<int, 2>(K, N), array<int, 2>({1, strideB}));
        auto tail_sum = tail_mm.get_destination_cooperative_tensor<decltype(dense), decltype(narrow), float>();
        for (int k = 0; k < K; k += 32) {
            half4x4 part = half4x4(0.0h);
            if (int(tiitg/2) < valid) {
                const int r = ra + int(tiitg/2);
                const device block_q8_0 * row = (const device block_q8_0 *)(srcA + args.nb01*r + offset0);
                dequantize_q8_0(row + k/32, short(tiitg%2), part);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tiitg < 32) *(threadgroup half4x4 *)(panel + 16*tiitg) = part;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto inputs = tensor(dataB + k + uint64_t(rb)*strideB,
                dextents<int, 2>(32, N - rb), array<int, 2>({1, strideB}));
            tail_mm.run(inputs, narrow, tail_sum);
        }
        device float * out = (device float *)dst + uint64_t(im)*N*M + uint64_t(rb)*M + ra;
        auto destination = tensor(out, dextents<int, 2>(valid, min(NRB, N-rb)), array<int, 2>({1, M}));
        tail_sum.store(destination);
        return;
    }

"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_long_gate.patch_sources(raw, "longGateLaunch")
    if mode == "control":
        return src
    anchor = "    // Configure matmul operation\n    // note: K is dynamic_extent"
    src[MATMUL] = replace_once(src[MATMUL], anchor, PANEL + anchor)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

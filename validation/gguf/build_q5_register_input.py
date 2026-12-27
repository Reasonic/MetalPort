"""Experimental MPP register input for complete Q5_K tiles on the research worker."""
from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "q5RegisterInput")
MARK = "    // Two adjacent Q5_K groups share their low-bit bytes."
REGISTER = """
    if (is_same<T1, float>::value && is_same<block_q, block_q5_K>::value &&
        K >= 512 && K%256 == 0 && M >= 128 && N >= 256 && ra+NRA <= M && rb+NRB <= N) {
        mpp::tensor_ops::matmul2d<
            mpp::tensor_ops::matmul2d_descriptor(
                NRB, NRA, 64, false, true, true,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
            execution_simdgroups<N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y>> reg_op;
        auto rhs = reg_op.template get_right_input_cooperative_tensor<float, half, float>();
        // This proof specifically requires a non-replicated cooperative operand.
        static_assert(rhs.get_capacity()*NUM_THREADS == NRA*64, "Q5 register panel duplicates or pads weights");
        auto acc = reg_op.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
        for (int k = 0; k < K; k += 64) {
            FOR_UNROLL (ushort slot = 0; slot < rhs.get_capacity(); ++slot) {
                const auto coord = rhs.get_multidimensional_index(slot);
                const int col = int(coord[0]);
                const int out_row = ra + int(coord[1]);
                const device block_q5_K * p = (const device block_q5_K *)(
                        srcA + offset0 + ulong(out_row)*args.nb01) + k/256;
                const int group = (k%256 + col)/32;
                const int j = col%32;
                const uchar2 f = get_scale_min_k4_just2(group & ~1, group & 1, p->scales);
                const uint low = (uint(p->qs[(group/2)*32+j]) >> ((group&1)*4)) & 15u;
                const uint high = (uint(p->qh[j]) >> group) & 1u;
                const float gain = float(p->d)*f.x;
                const float bias = float(p->dmin)*f.y;
                rhs[slot] = half(gain*float(low | (high<<4)) - bias);
            }
            auto in_tile = tensor(ptrB + k + uint64_t(rb)*strideB,
                dextents<int, 2>(64, N-rb), array<int, 2>({1, strideB}));
            reg_op.run(in_tile, rhs, acc);
        }
        auto dest = tensor((device float *)dst + uint64_t(im)*N*M + uint64_t(rb)*M + ra,
                          dextents<int, 2>(NRA, NRB), array<int, 2>({1, M}));
        acc.store(dest);
        return;
    }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "q5RegisterInput":
        src[MATMUL] = replace_once(src[MATMUL], MARK, REGISTER+MARK)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

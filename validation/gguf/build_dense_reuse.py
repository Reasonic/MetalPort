"""Test sharing one unpacked Q5_K tile across independent prompt accumulators."""

from .build_expert_banks import HASHES, patch_sources as banks
from .build_moe import build_variants, replace_once
from .build_dense_pitch import pad
from .build_prefill_v2 import MATMUL

MODES = ("eight", "twin", "fixed64", "stride", "split", "pack", "pack_split")


def dual(s):
    # Keep the same dispatch for all layouts. Only the first half of the
    # full token tiles run when every output tile has a complete partner.
    start = s.index("    // Two adjacent Q5_K groups")
    end = s.index("    else\n    // Each lane", start)
    block = s[start:end]
    body = block[block.index("        static_assert") : block.rindex("    }")]
    body = replace_once(
        body,
        "                mm.run(inputs, weights, cT);",
        """                mm.run(inputs, weights, cT);
                auto next = tensor(ptrB + k + uint64_t(rb+NRB)*strideB,
                    dextents<int, 2>(64, NRB), array<int, 2>({1, strideB}));
                mm.run(next, weights, other);""",
    )
    return (
        s[:start]
        + """
    if (is_same<T1,float>::value && is_same<block_q,block_q5_K>::value &&
        K >= 1024 && M >= 512 && N >= 512 && M%NRA == 0 && N%(2*NRB) == 0) {
        if (rb >= N/2) return;
        rb *= 2;
        auto other = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
"""
        + body
        + """
        device float * ptr = (device float *)dst + (uint64_t)im*N*M + (uint64_t)rb*M + ra;
        auto left = tensor(ptr,dextents<int,2>(NRA,NRB),array<int,2>({1,M}));
        auto right = tensor(ptr+uint64_t(NRB)*M,dextents<int,2>(NRA,NRB),array<int,2>({1,M}));
        cT.store(left);
        other.store(right);
        return;
    }
"""
        + s[start:]
    )


def schedule(src, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "eight":
        return src
    s = src[MATMUL]
    if mode == "twin":
        src[MATMUL] = dual(s)
        return src
    start = s.index("    // Two adjacent Q5_K groups")
    end = s.index("    else\n    // Each lane", start)
    body = s[start:end]
    if mode == "fixed64":
        body = replace_once(
            body,
            "        const int r =",
            """        mpp::tensor_ops::matmul2d<
            mpp::tensor_ops::matmul2d_descriptor(NRB, NRA, 64, false, true, true,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
            execution_simdgroups<N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y>> fixed;
        const int r =""",
        )
        body = replace_once(
            body, "mm.run(inputs, weights, cT);", "fixed.run(inputs, weights, cT);"
        )
    if mode == "stride":
        return pad(src, 80)
    if mode.endswith("split"):
        body = body.replace("tiitg/2", "tiitg%64").replace("tiitg%2", "tiitg/64")
    if mode.startswith("pack"):
        anchor = "                SA_4x4 tiles[2];"
        body = replace_once(
            body,
            anchor,
            """                const uint4 low4 = uint4(*(device const packed_uint4 *)low);
                const uint4 high4 = uint4(*(device const packed_uint4 *)high);
                const uint4 codes0 = (low4 & 0x0f0f0f0fu) | (((high4 >> (2*part64)) & 0x01010101u) << 4);
                const uint4 codes1 = ((low4 >> 4) & 0x0f0f0f0fu) | (((high4 >> (2*part64+1)) & 0x01010101u) << 4);
"""
            + anchor,
        )
        a = body.index("                        const uint lo =")
        b = body.index("                        tiles[part]", a)
        body = (
            body[:a]
            + """                        const float4 codes = float4(as_type<uchar4>(part ? codes1[v] : codes0[v]));
"""
            + body[b:]
        )
    src[MATMUL] = s[:start] + body + s[end:]
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return schedule(banks(raw, "eight"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

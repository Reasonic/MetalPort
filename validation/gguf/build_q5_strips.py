"""Give each SIMD group a disjoint Q5_K prompt strip in the NP2 lab build."""

from . import build_impact
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "np2privateStrip")


def independent_strips(shader):
    # Keep the host grid, batch indexing, paired unpack and original K order.
    # The two lanes assigned to a row stay in the same 32-lane group. The
    # existing 64 x 64 scratch allocation thus splits into four private slabs.
    marker = "    // Two adjacent Q5_K groups"
    start = shader.index(marker)
    begin = shader.index("        const device block_q5_K * row =", start)
    end = shader.index("                auto weights = tensor(", begin)
    loader = shader[begin:end]
    fence = "threadgroup_barrier(mem_flags::mem_threadgroup);"
    if loader.count(fence) != 2 or "(tiitg/2)*64 + offset" not in loader:
        raise ValueError("Unexpected Q5_K paired stage")
    loader = loader.replace(fence, "simdgroup_barrier(mem_flags::mem_threadgroup);")
    branch = """
    if (is_same<T1, float>::value && is_same<block_q, block_q5_K>::value &&
            K >= 1024 && M >= 512 && N >= 512 &&
            K%256 == 0 && M%NRA == 0 && N%NRB == 0) {
        static_assert(NRA == 64 && NUM_THREADS == 128 && N_SIMDWIDTH == 32,
            "Expected four SIMD groups of 16 weight rows");
        constexpr int span = 16;
        const int r = ra + int(tiitg/2);
        const int strip = int(sgitg)*span;
        mpp::tensor_ops::matmul2d<
            mpp::tensor_ops::matmul2d_descriptor(NRB, span, static_cast<int>(dynamic_extent),
                false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
            metal::execution_simdgroup> local_mm;
        auto partial = local_mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
""" + loader + """
                auto w = tensor(sa + strip*64, dextents<int, 2>(64, span));
                auto x = tensor(ptrB + k + ulong(rb)*strideB,
                    dextents<int, 2>(64, NRB), array<int, 2>({1, strideB}));
                local_mm.run(x, w, partial);
            }
        }
        auto out = tensor((device float *)dst + ulong(im)*N*M + ulong(rb)*M + ra + strip,
            dextents<int, 2>(span, NRB), array<int, 2>({1, M}));
        partial.store(out);
        return;
    }

"""
    return replace_once(shader, marker, branch + marker)


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_impact.patch_sources(raw, "control")
    if mode != "control":
        src[MATMUL] = independent_strips(src[MATMUL])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

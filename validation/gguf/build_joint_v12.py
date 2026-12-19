"""Compare the staged Metal backend with wider Q5 tiles and SIMD mask scans."""

from . import build_stage_v10 as staged
from . import build_locality_v11 as locality
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_sparse_v9 import AUX, HASHES

# Paired already checks the tensor pipeline, input types and precision.
# Keep the existing shader for edge tiles and non-tensor devices.
WIDE = """        if (paired && ne00 >= 1024 && ne01 >= 512 && ne11 >= 512 &&
                ne01%128 == 0 && ne11%128 == 0) {
            ggml_metal_encoder_set_threadgroup_memory_size(enc, 128*64*sizeof(ggml_fp16_t), 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, ne01/128, ne11/128, ne12*ne13, 32, 8, 1);
            return 1;
        }
"""


def projection(shader):
    # Reuse the exact 64-weight unpack and scaling code. Two lanes per row
    # still load both packed nibbles and reuse the high bits across K slices.
    marker = "    // Two adjacent Q5_K groups"
    begin = shader.index(
        "        const device block_q5_K * row =", shader.index(marker)
    )
    end = shader.index("                auto weights = tensor(", begin)
    body = shader[begin:end]
    if body.count("threadgroup_barrier(") != 2 or body.count("tiles[1];") != 1:
        raise ValueError("Unexpected paired weight loader")
    tile = (
        """    // Full 128 x 128 tiles. Eight SIMD groups share one input tile.
    if (is_same<T1, float>::value && is_same<block_q, block_q5_K>::value &&
            K >= 1024 && M >= 512 && N >= 512 && M%128 == 0 && N%128 == 0) {
        const int first = tgpig.x*128;
        const int token = tgpig.y*128;
        const int r = first + tiitg/2;
        mpp::tensor_ops::matmul2d<
            mpp::tensor_ops::matmul2d_descriptor(128, 128, static_cast<int>(dynamic_extent),
                false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
            execution_simdgroups<8>> wide;
        auto acc = wide.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
"""
        + body
        + """                auto weights = tensor(sa, dextents<int, 2>(64, 128));
                auto inputs = tensor(ptrB + k + uint64_t(token)*strideB,
                    dextents<int, 2>(64, 128), array<int, 2>({1, strideB}));
                wide.run(inputs, weights, acc);
            }
        }
        auto output = tensor((device float *)dst + uint64_t(im)*N*M + uint64_t(token)*M + first,
            dextents<int, 2>(128, 128), array<int, 2>({1, M}));
        acc.store(output);
        return;
    }

"""
    )
    return replace_once(shader, marker, tile + marker)


def scan(shader):
    # All lanes reach the collective. Count the registers before this lane
    # without changing key order, capacity clipping or the overflow rescan.
    return replace_once(
        shader,
        """    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    const int base = sg_base + (incl - cnt);""",
        "    const int base = sg_base + simd_prefix_exclusive_sum(cnt);",
    )


def patch_sources(raw, mode):
    if mode == "staged":
        return staged.patch_sources(raw, mode)
    if mode not in ("joint", "diagnostic"):
        raise ValueError(mode)
    result = locality.patch_sources(
        raw, "diagnostic" if mode == "diagnostic" else "locality"
    )
    marker = "        const size_t smem = paired ?"
    result[HOST] = replace_once(result[HOST], marker, WIDE + marker)
    result[MATMUL] = projection(result[MATMUL])
    result[AUX] = scan(result[AUX])
    return result


if __name__ == "__main__":
    build_variants(("staged", "joint", "diagnostic"), HASHES, patch_sources)

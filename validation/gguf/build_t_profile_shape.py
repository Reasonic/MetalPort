"""Window attention with other threadgroup sizes, and two builds that only find what limits it.

The kernel runs 8 SIMD groups per threadgroup on tiles of 32 cache rows and waits at six barriers per tile. The size
was never compared. groups2, groups4, groups16: that many SIMD groups, everything else as in t_expert_any:expertAny.
DIAGNOSIS ONLY, WRONG OUTPUT, never for an engine: sameRows reads the same 32 cache rows for every tile (no cost of
memory left), noProducts skips both matrix products of a tile.
"""
from . import build_t_expert_any as any_count
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

GROUPS = {"groups2": 2, "groups4": 4, "groups16": 16}
MODES = (*GROUPS, "sameRows", "noProducts")
HASHES = any_count.HASHES


def apply(src, mode):
    h, m = src[HOST], src[MATMUL]
    if mode in GROUPS:
        n = GROUPS[mode]
        # Leftover windows of 1 to 3 queries have fewer rows than 16 groups and stay at 8.
        m = replace_once(m, "C = MP_WINDOW_C, NSG = MP_WINDOW_S, R = W*G,", f"C = MP_WINDOW_C, NSG = W == 4 ? {n} : MP_WINDOW_S, R = W*G,")
        h = replace_once(h, "auto tail = rest ? get(\"kernel_mp_window_attention_\" + std::to_string(rest)) : main;", "auto tail = rest ? get(\"kernel_mp_window_attention_\" + std::to_string(rest)) : get(\"kernel_mp_window_attention_2\");")
        for old in ("args.queries/window, args.kvheads, 1, 256, 1, 1);", "ggml_metal_pipeline_max_theads_per_threadgroup(main) < 256"):
            h = replace_once(h, old, old.replace("256", str(32*n)))
    elif mode == "sameRows":
        old = "((device const half4 *)(from + ulong(row)*a.row))[i%(D/4)]"
        m = replace_once(m, old, old.replace("ulong(row)", "ulong(i/(D/4))"))
    else:
        m = replace_once(m, "        score.run(tq, tr, dots);\n", "        #pragma clang loop unroll(full)\n        for (ushort i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) dots[i] = rows[i];\n")
        m = replace_once(m, "        blend.run(tp, tr, sum);\n", "        #pragma clang loop unroll(full)\n        for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] += rows[i] + probs[i%(R*C)];\n")
    return {**src, HOST: h, MATMUL: m}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return apply(any_count.patch_sources(raw, "expertAny"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

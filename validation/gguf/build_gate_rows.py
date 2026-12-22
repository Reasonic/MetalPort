"""Keep short projection results private to each SIMD group through SwiGLU."""

from .build_moe import build_variants, replace_once
from .build_short_swiglu import HASHES, build_projection, patch_sources as parallel
from .build_decode_rows import MV
from .build_prefill import HOST

CONFIG = {f"{mode}{n}": (n, 2) for mode in ("serial", "interleave") for n in (2, 4, 8)}
MODES = ("eight", *CONFIG)

END = """
    float hold = 0.0f;
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        const float value = simd_sum(sumf[r]);
        if (tiisg == r) hold = value;
    }
    return hold;
}
"""
DUAL_END = """
    float2 hold = 0.0f;
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        const float g = simd_sum(sumf[r]);
        const float u = simd_sum(sumf[r+NR0]);
        if (tiisg == r) hold = float2(g,u);
    }
    return hold;
}
"""
STORE = """
    const device block_iq4_xs * gptr = (device const block_iq4_xs *)(gate+base);
    const device block_iq4_xs * uptr = (device const block_iq4_xs *)(up+base);
    MP_CALC
    if (lane < rows) output[ulong(dest)*a.ne0+row+lane] = (g/(1.0f + exp(-g)))*u;
}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "eight":
        return parallel(raw, mode)
    src = build_projection(raw, *CONFIG[mode])
    s = src[MV]
    start = s.index("inline void mp_short_product(")
    end = s.index("    FOR_UNROLL (short r = 0; r < NR0;", start)
    func = s[start:end]
    entry = s[s.index("kernel void kernel_mp_short_swiglu(", end) :]
    entry = replace_once(entry, "const uint part = sg/2;", "const uint part = sg;")
    entry = entry[: entry.index("    threadgroup float * result =")]
    if mode.startswith("serial"):
        calc = """const float g = mp_short_product<rows>(a, gptr, y, scratch, lane);
    const float u = mp_short_product<rows>(a, uptr, y, scratch, lane);"""
        func = replace_once(
            func, "inline void mp_short_product", "inline float mp_short_product"
        )
        func = (
            replace_once(func, "threadgroup float * dst, ushort tiisg", "ushort tiisg")
            + END
        )
    else:
        calc = """const float2 products = mp_short_product<rows>(a, gptr, y, scratch, uptr, lane);
    const float g = products.x, u = products.y;"""
        func = replace_once(
            func, "inline void mp_short_product", "inline float2 mp_short_product"
        )
        func = replace_once(
            func,
            "threadgroup float * dst, ushort tiisg",
            "device const block_iq4_xs * up, ushort tiisg",
        )
        func = replace_once(func, "sumf[NR0]", "sumf[2*NR0]")
        func = replace_once(func, "row < NR0;", "row < 2*NR0;")
        func = (
            replace_once(
                func, "x[row*ns01 + ibl]", "(row < NR0 ? x : up)[(row%NR0)*ns01 + ibl]"
            )
            + DUAL_END
        )
    src[MV] = s[:start] + func + entry + STORE.replace("MP_CALC", calc)
    start = src[HOST].index('const char * name = "kernel_mp_short_swiglu";')
    end = src[HOST].index("ctx->count_fusions(fusion);", start)
    code = src[HOST][start:end]
    code = replace_once(code, "ne20*ne21, 32, 4, 1", "ne20*ne21, 32, 2, 1")
    src[HOST] = (
        src[HOST][:start]
        + replace_once(code, "(32+2*tile)*sizeof(float)", "32*sizeof(float)")
        + src[HOST][end:]
    )
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

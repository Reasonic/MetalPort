"""Test a single synchronization across Q8_0 verification columns."""

from .build_decode_rows import DEVICE, MV
from .build_engine import short_q6_sources
from .build_moe import replace_once, build_variants
from .build_short_q6 import HASHES
from .build_verify_routes import MV_PIPELINE

MODES = ("control", "sync", "single", "four", "rows")
LAYOUTS = {"sync": (2, 2), "single": (1, 4), "four": (2, 4), "rows": (4, 2)}


def apply(src, mode):
    if mode == "control":
        return src
    rows, cols = LAYOUTS[mode]
    name = "kernel_mul_mv_q8_0_f32_columns"
    shader = src[MV]
    a = shader.rindex("template<", 0, shader.index("void " + name + "_impl("))
    b = shader.index("\n}", shader.index('[[host_name("' + name + '")]]')) + 2
    clone = shader[a:b].replace(name, name + "_sync")
    clone = replace_once(clone, "<N_R0_Q8_0,", f"<{rows},")
    clone = replace_once(clone, "tgpig.y*2;", f"tgpig.y*{cols};")
    clone = replace_once(clone, "sumf[2][NR0]", f"sumf[{cols}][NR0]")
    a2 = clone.index(
        "    FOR_UNROLL (short c", clone.index("    device float * dst_f32")
    )
    b2 = clone.index("\n}", a2)
    clone = (
        clone[:a2].replace("c < 2;", f"c < {cols};")
        + f"""
    // Each SIMD group publishes one subtotal per output and column.
    // The final SIMD group supplies zero for the unused lanes. This
    // preserves both reductions without a clear or a barrier per column.
    threadgroup float * partial = (threadgroup float *) shmem;
    FOR_UNROLL (short c = 0; c < {cols}; ++c) {{
        FOR_UNROLL (short row = 0; row < NR0; ++row) {{
            const float sum = simd_sum(sumf[c][row]);
            if (tiisg == 0) partial[(c*NR0 + row)*NSG + sgitg] = sum;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {{
        FOR_UNROLL (short c = 0; c < {cols}; ++c) {{
            FOR_UNROLL (short row = 0; row < NR0; ++row) {{
                float x = tiisg < NSG ? partial[(c*NR0 + row)*NSG + tiisg] : 0.f;
                float sum = simd_sum(x);
                if (tiisg == 0) dst_f32[c*args.ne0 + r0 + row] = sum;
            }}
        }}
    }}
"""
        + clone[b2:]
    )
    src[MV] = shader[:b] + "\n" + clone + shader[b:]
    src[DEVICE] = replace_once(
        src[DEVICE],
        MV_PIPELINE,
        f"""
    if (verify_width == ne11 && ne11 % {cols} == 0 &&
        tsrc0 == GGML_TYPE_Q8_0 && nr1 == 2 && nsg == 4 &&
        strcmp(suffix, "_columns") == 0 && ne01 % {rows} == 0 &&
        op->src[1]->nb[0] == sizeof(float) && ggml_is_contiguous(op)) {{
        nr0 = {rows};
        nr1 = {cols};
        smem = nr1*nr0*nsg*sizeof(float);
        suffix = "_columns_sync";
    }}
"""
        + MV_PIPELINE,
    )
    return src


def patch_sources(raw, mode):
    return apply(short_q6_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

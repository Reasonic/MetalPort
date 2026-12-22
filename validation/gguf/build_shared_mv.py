"""Check shared weight reads across direct-math columns against scalar matvec."""

from textwrap import indent
from .build_decode_rows import DEVICE, HASHES, MV
from .build_direct_math import patch_sources as direct
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

MODES = ("scalar", "pair", "quad")
Q8_MODES = ("scalar", "q8pair", "q8quad")


def column_loop(src, start, end, cols):
    """Unroll inside K so identical weight reads across the columns can coalesce."""
    body = src[start:end].replace("sumf[row]", "sumf[c][row]")
    return (
        src[:start]
        + f"        FOR_UNROLL (short c = 0; c < {cols}; ++c) {{\n"
        + indent(body, "    ")
        + "        }\n"
        + src[end:]
    )


def kernel(src, dtype, cols):
    if dtype not in ("q5_K", "q6_K", "q8_0") or cols not in (2, 4):
        raise ValueError("Unsupported projection")
    name = f"kernel_mul_mv_{dtype}_f32"
    anchor = src.index(f'[[host_name("{name}")]]')
    start = src.rindex("template<", 0, src.index("void " + name + "_impl("))
    end = src.index("\n}", anchor) + 2
    code = src[start:end].replace(name, name + "_columns")
    code = replace_once(
        code,
        "const int r1 = tgpig.y;",
        f"""const int r1 = tgpig.y*{cols};
    const uint64_t pitch = args.nb11 / sizeof(float);""",
    )
    code = replace_once(code, "float sumf[", f"float sumf[{cols}][")
    if dtype == "q8_0":
        a = code.index("        for (short i = 0; i < NQ; ++i)")
        b = code.index("        yb +=", a)
        code = column_loop(code, a, b, cols)
        code = replace_once(code, "yl[i] = yb[i];", "yl[i] = yb[i + c*pitch];")
        a = code.index("    helper_mv_reduce_and_write<")
        code = (
            code[:a]
            + f"""    FOR_UNROLL (short c = 0; c < {cols}; ++c) {{
        helper_mv_reduce_and_write<NR0>(dst_f32 + c*args.ne0, sumf[c], r0, args.ne01,
            tiisg, sgitg, shmem + c*32*NR0*sizeof(float));
    }}
"""
            + code[code.index("\n}", a) :]
        )
    else:
        if dtype == "q5_K":
            code = replace_once(
                code, "    device const float * y1 = yy + ix*QK_K + y_offset;", ""
            )
            code = replace_once(code, "        y1 += 4 * QK_K;", "")
            a = code.index("        device const uint8_t * q1")
            code = (
                code[:a]
                + "        device const float * y1 = yy + i*QK_K + y_offset + c*pitch;\n"
                + code[a:]
            )
        else:
            code = replace_once(
                code, "yy + i * QK_K + y_offset;", "yy + i * QK_K + y_offset + c*pitch;"
            )
            a = code.index("        device const uint8_t * q1")
        b = code.index("    }\n\n    device float * dst_f32", a)
        code = column_loop(code, a, b, cols)
        a = code.index("    for (int row = 0; row < nr0 &&")
        b = code.index("\n}", a)
        code = (
            code[:a]
            + f"""    FOR_UNROLL (short c = 0; c < {cols}; ++c) {{
        for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {{
            float total = simd_sum(sumf[c][row]);
            if (tiisg == 0) dst_f32[first_row + row + c*args.ne0] = total;
        }}
    }}"""
            + code[b:]
        )
    return src[:end] + "\n\n" + code + src[end:]


def patch_sources(raw, mode):
    if mode not in MODES + Q8_MODES:
        raise ValueError(mode)
    src = direct(raw, "diagnostic")
    # Tensor probes don't call the context hook. The model probe always resets
    # the mask before prefill so the server's checkpoint tail remains intact.
    src[HOST] = replace_once(
        src[HOST], "static int mp_direct_mask = 0;", "static int mp_direct_mask = 31;"
    )
    if mode == "scalar":
        return src
    cols = {"pair": 2, "quad": 4}[mode.removeprefix("q8")]
    types = ("q8_0",) if mode.startswith("q8") else ("q5_K", "q6_K", "q8_0")
    condition = " || ".join(f"tsrc0 == GGML_TYPE_{dtype.upper()}" for dtype in types)
    for dtype in types:
        src[MV] = kernel(src[MV], dtype, cols)
    anchor = '    snprintf(base, 256, "kernel_mul_mv_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);'
    src[DEVICE] = replace_once(
        src[DEVICE],
        anchor,
        f"""    if (op->op == GGML_OP_MUL_MAT && tsrc1 == GGML_TYPE_F32 &&
        ({condition}) &&
        ne11 >= {cols} && ne11 <= 8 && ne11 % {cols} == 0 && ne12 == 1 && ne13 == 1 &&
        ne01 % (tsrc0 == GGML_TYPE_Q8_0 ? nr0 : nr0*nsg) == 0 &&
        op->src[1]->nb[1] % sizeof(float) == 0) {{
        nr1 = {cols};
        suffix = "_columns";
        if (tsrc0 == GGML_TYPE_Q8_0) smem = {cols}*32*sizeof(float)*nr0;
    }}
"""
        + anchor,
    )
    return src


if __name__ == "__main__":
    build_variants((*MODES, *Q8_MODES[1:]), HASHES, patch_sources)

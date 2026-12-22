"""Test independent vector accumulators and rolled columns for short Q5/Q6 products."""

import re
from .build_decode_rows import DEVICE, HASHES, MV
from .build_shared_mv import kernel, patch_sources as shared
from .build_moe import build_variants, replace_once

MODES = ("q8pair", "v2", "v4", "rolled", "lanes2", "lanes4")


def vector_kernel(shader, dtype, columns):
    name = f"kernel_mul_mv_{dtype}_f32"
    first = shader.index("void " + name + "_impl(")
    start = shader.rindex("template<", 0, first)
    end = shader.index("\n}", shader.index(f'[[host_name("{name}")]]')) + 2
    s = shader[start:end].replace(name, name + "_tokens")
    v = f"float{columns}"
    s = replace_once(
        s,
        "const int r1 = tgpig.y;",
        f"""const int r1 = tgpig.y*{columns};
    const uint64_t pitch = args.nb11 / sizeof(float);""",
    )
    s = re.sub(r"float (sumf|yl|yh)\[", rf"{v} \1[", s)
    s = re.sub(r"sumf\[nr0\]\s*=\s*\{\s*0.f\s*\};", "sumf[nr0] = {};", s)
    s = re.sub(r"float4 (acc1|acc2|sumy|sums) = \{[^}}]+\};", rf"{v} \1[4] = {{}};", s)

    # Keep the dot product and coefficient expressions in the original order.
    def loads(m):
        ptr, offset = m.groups()
        values = ", ".join(f"{ptr}[{offset}+{i}*pitch]" for i in range(columns))
        return f"= {v}({values});"

    s, n = re.subn(r"= (y[12]?)\[([^\]]+)\];", loads, s)
    if n != 4:
        raise ValueError("Expected four input streams")
    i = s.index("    for (int row = 0; row < nr0 &&")
    j = s.index("\n}", i)
    s = (
        s[:i]
        + f"""    for (int row = 0; row < nr0; ++row) {{
        const {v} total = simd_sum(sumf[row]);
        if (tiisg == 0) {{
            FOR_UNROLL (short c = 0; c < {columns}; ++c)
                dst_f32[first_row + row + c*args.ne0] = total[c];
        }}
    }}"""
        + s[j:]
    )
    return shader[:end] + "\n" + s + shader[end:]


def lanes_kernel(shader, dtype, cols):
    # Assign adjacent SIMD groups to the same rows, one token per group.
    name = f"kernel_mul_mv_{dtype}_f32"
    i = shader.index(f'[[host_name("{name}")]]')
    j = shader.index("\n}", i) + 2
    s = (
        shader[i:j]
        .replace(name + '"', name + '_tokens"')
        .replace(name + "(", name + "_tokens(")
    )
    # Preserve the underlying group size and row arithmetic. The columns
    # become the innermost coordinate of the threadgroup index.
    pos = s.index("    " + name + "_impl")
    s = (
        s[:pos]
        + f"""    const uint slot = tgpig.x*FC_mul_mv_nsg + sgitg;
    tgpig.y = tgpig.y*{cols} + slot%{cols};
    tgpig.x = (slot/{cols})/FC_mul_mv_nsg;
    sgitg = (slot/{cols})%FC_mul_mv_nsg;
"""
        + s[pos:]
    )
    return shader[:j] + "\n" + s + shader[j:]


def apply(src, mode, types=("q5_K", "q6_K")):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "q8pair":
        return src
    cols = 2 if mode == "rolled" else int(mode[-1])
    for dtype in types:
        if mode == "rolled":
            shader = kernel(src[MV], dtype, cols)
            name = f"kernel_mul_mv_{dtype}_f32_columns"
            a = shader.index("void " + name + "_impl(")
            b = shader.index("\n}", a)
            body = shader[a:b].replace(
                "FOR_UNROLL (short c",
                "#pragma clang loop unroll(disable)\n        for (short c",
                1,
            )
            src[MV] = shader[:a] + body + shader[b:]
        else:
            impl = lanes_kernel if mode.startswith("lanes") else vector_kernel
            src[MV] = impl(src[MV], dtype, cols)
    anchor = '    snprintf(base, 256, "kernel_mul_mv_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);'
    types_test = " || ".join(f"tsrc0 == GGML_TYPE_{dtype.upper()}" for dtype in types)
    lanes = mode.startswith("lanes")
    src[DEVICE] = replace_once(
        src[DEVICE],
        anchor,
        f"""    if (op->op == GGML_OP_MUL_MAT && tsrc1 == GGML_TYPE_F32 &&
        ({types_test}) && ne11 >= {cols} && ne11 <= 8 && ne11%{cols} == 0 &&
        ne12 == 1 && ne13 == 1 && ne01%(nr0*nsg) == 0 &&
        op->src[1]->nb[1]%sizeof(float) == 0 && ggml_is_contiguous(op)) {{
        nr1 = {cols};
        suffix = "_{"columns" if mode == "rolled" else "tokens"}";
    }}
"""
        + anchor,
    )
    if lanes:
        from .build_prefill import HOST

        anchor = "ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0*nsg - 1)/(nr0*nsg)),"
        src[HOST] = replace_once(
            src[HOST],
            anchor,
            anchor[:-1]
            + f"* (nr1 == {cols} && (op->src[0]->type == GGML_TYPE_Q5_K || op->src[0]->type == GGML_TYPE_Q6_K) ? {cols} : 1),",
        )
    return src


def patch_sources(raw, mode):
    return apply(shared(raw, "q8pair"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

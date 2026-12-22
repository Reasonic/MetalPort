"""Validation-only short expert dispatches and fixed-depth Q5 projections."""

from .build_decode_rows import MV, DEVICE
from .build_verify_selected import HASHES, patch_sources as verified
from .build_moe import build_variants, replace_once

MODES = ("verified", "stripe8", "stripe32", "lanes", "fixed", "unroll")
ID_PIPELINE = '    snprintf(base, 256, "kernel_mul_mv_id_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);'
MV_PIPELINE = ID_PIPELINE.replace("mv_id_", "mv_")


def impl(shader, kind):
    start = shader.index(
        "template<int nr0, typename args_t>\nvoid kernel_mul_mv_"
        + kind
        + "_K_f32_impl("
    )
    return shader[start : shader.index("\n}", start) + 2]


def stripe(src, size):
    s = src[MV]
    start = s.index("template<mul_mv_disp_fn_t disp_fn>\nkernel void kernel_mul_mv_id(")
    kernel = s[start : s.index("\n}", start) + 2].replace(
        "kernel_mul_mv_id(", "kernel_mul_mv_id_stripe("
    )
    anchor = "    const int iid1 = tgpig.z/args.nei0;"
    kernel = replace_once(
        kernel,
        anchor,
        f"""
    constexpr uint stripe = {size};
    const uint groups = args.ne01/(args.nr0*FC_mul_mv_nsg);
    const uint linear = tgpig.z*groups + tgpig.x;
    tgpig.x = (linear/(32*stripe))*stripe + linear%stripe;
    tgpig.z = (linear/stripe)%32;
"""
        + anchor,
    )
    anchor = 'template [[host_name("kernel_mul_mv_id_f32_f32")]]'
    s = replace_once(s, anchor, kernel + "\n\n" + anchor)
    for kind in ("q4_K", "iq4_xs"):
        label = f"kernel_mul_mv_id_{kind}_f32"
        line = next(decl for decl in s.splitlines() if f'host_name("{label}")' in decl)
        clone = line.replace(label, label + "_stripe").replace(
            "kernel_mul_mv_id<", "kernel_mul_mv_id_stripe<"
        )
        s = replace_once(s, line, line + "\n" + clone)
    src[MV] = s
    src[DEVICE] = replace_once(
        src[DEVICE],
        ID_PIPELINE,
        f"""
    if ((tsrc0 == GGML_TYPE_Q4_K || tsrc0 == GGML_TYPE_IQ4_XS) && tsrc1 == GGML_TYPE_F32 &&
        op->src[2]->ne[0] == 8 && op->src[2]->ne[1] == 4 && ne01 % (nr0*nsg*{size}) == 0)
        suffix = "_stripe";
"""
        + ID_PIPELINE,
    )


def lanes(src):
    # At K=512, lanes 16..31 have no blocks. Give them two extra rows,
    # then shuffle their contributions back to the control's lane positions.
    s = src[MV]
    body = impl(s, "q4").replace("q4_K_f32_impl", "q4_K_f32_lanes")
    body = replace_once(body, "ix = tiisg/8;", "ix = (tiisg%16)/8;")
    body = replace_once(
        body, "(r0 * NSG + sgitg) * nr0;", "((r0 * NSG + sgitg)*2 + tiisg/16) * nr0;"
    )
    body = replace_once(
        body, "    const int nb = args.ne00/QK_K;", "    constexpr int nb = 2;"
    )
    body = replace_once(
        body,
        "        float sum_all = simd_sum(sumf[row]);",
        """
        const float peer = simd_shuffle_xor(sumf[row], ushort(16));
        float sum_all = simd_sum(tiisg < 16 ? sumf[row] : 0.f);
        float second = simd_sum(tiisg < 16 ? peer : 0.f);""",
    )
    body = replace_once(
        body,
        "            dst_f32[first_row + row] = sum_all;",
        """            dst_f32[first_row + row] = sum_all;
            dst_f32[first_row + row + nr0] = second;""",
    )
    line = next(
        decl
        for decl in s.splitlines()
        if 'host_name("kernel_mul_mv_id_q4_K_f32")' in decl
    )
    clone = line.replace('_f32")', '_f32_lanes")').replace(
        "q4_K_f32_impl", "q4_K_f32_lanes"
    )
    src[MV] = replace_once(s, line, line + "\n" + body + "\n" + clone)
    src[DEVICE] = replace_once(
        src[DEVICE],
        ID_PIPELINE,
        """
    if (tsrc0 == GGML_TYPE_Q4_K && tsrc1 == GGML_TYPE_F32 && ne00 == 512 &&
        ne01 % (2*nr0*nsg) == 0 && op->src[2]->ne[1] >= 2 && op->src[2]->ne[1] <= 8) {
        nr0 *= 2;
        suffix = "_lanes";
    }
"""
        + ID_PIPELINE,
    )


def fixed(src, unroll):
    s = src[MV]
    name = "kernel_mul_mv_q5_K_f32"
    start = s.index(f'[[host_name("{name}")]]')
    wrap = s[start : s.index("\n}", start) + 2]
    extra = (impl(s, "q5") + "\n" + wrap).replace(name, name + "_fixed")
    extra = replace_once(
        extra, "const int nb = args.ne00/QK_K;", "constexpr int nb = 8;"
    )
    loop = "    for (int i = ix; i < nb; i += 4) {"
    extra = replace_once(
        extra,
        loop,
        (
            "    #pragma clang loop unroll("
            + ("full" if unroll else "disable")
            + ")\n"
            + "    for (int step = 0; step < nb/4; ++step) {\n        const int i = ix + step*4;"
        ),
    )
    src[MV] = replace_once(s, wrap, wrap + "\n" + extra)
    src[DEVICE] = replace_once(
        src[DEVICE],
        MV_PIPELINE,
        """
    if (op->op == GGML_OP_MUL_MAT && tsrc0 == GGML_TYPE_Q5_K && tsrc1 == GGML_TYPE_F32 &&
        ne00 == 2048 && ne01 % (nr0*nsg) == 0 && ne11 >= 2 && ne11 <= 8 && ne12 == 1 && ne13 == 1)
        suffix = "_fixed";
"""
        + MV_PIPELINE,
    )


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = verified(raw, "verified")
    if mode.startswith("stripe"):
        stripe(src, int(mode[6:]))
    if mode == "lanes":
        lanes(src)
    if mode in ("fixed", "unroll"):
        fixed(src, mode == "unroll")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

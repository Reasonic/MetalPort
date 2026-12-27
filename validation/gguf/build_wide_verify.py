"""Keep two- to eight-token verification on the shared four-token paths.

One dispatch covers every scored column. Q6_K runs the existing four-column
arithmetic once per bank of four and repeats the last column in unused lanes.
Q8_0 changes the number of independent scalar columns. Expert routing searches
up to 64 slots instead of 32. Width four keeps its original kernels.
"""

from . import build_replay_fold
from .build_decode_rows import DEVICE, MV
from .build_fusion_v5 import TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES
from .build_verify_routes import MV_PIPELINE

MODES = ("control", "wideVerify", "wideVerifyAudit")
Q8_COLUMNS = (3, 5, 6, 7, 8)

# Inserted last, so it replaces any partial choice made by earlier selectors.
SELECT = """
    if (verify_width == ne11 && ne11 >= 2 && ne11 <= 8 && ne11 != 4 &&
        op->op == GGML_OP_MUL_MAT && op->type == GGML_TYPE_F32 && tsrc1 == GGML_TYPE_F32 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
        op->src[1]->nb[0] == sizeof(float) && op->src[1]->nb[1] % sizeof(float) == 0) {
        if (tsrc0 == GGML_TYPE_Q5_K && ne00 >= 1024 && ne01 >= 8192 && ne01 % 8 == 0) {
            nr0 = 4;
            nsg = 2;
            nr1 = 1;
            suffix = "_team";
        }
        if (tsrc0 == GGML_TYPE_Q6_K && ne00 % 256 == 0 && ne01 >= 256 && ne01 % 4 == 0) {
            const bool two = ne11 > 4;
            nr0 = 2;
            nsg = 2;
            nr1 = two ? 8 : 4;
            suffix = ne00 == 256 && ne01 <= 1048576 ?
                (two ? "_tokens_halves_wide2" : "_tokens_halves_wide1") :
                (two ? "_tokens_wide2" : "_tokens_wide1");
        }
        if (tsrc0 == GGML_TYPE_Q8_0 && ne11 != 2 && ne01 % 2 == 0) {
            static const char * const names[] = {
                "_columns_wide3", "", "_columns_wide5", "_columns_wide6", "_columns_wide7", "_columns_wide8"};
            nr0 = 2;
            nsg = 4;
            nr1 = ne11;
            smem = nr1*nr0*nsg*sizeof(float);
            suffix = names[ne11-3];
        }
    }
"""

ARGS = """
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
"""
IDS = """        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
"""

# Only integers and slot numbers. Lanes 0..31 inspect slots 0..31 and 32..63.
ROUTE = """
// Slots holding one expert, split over two words.
inline uint2 mp_wide_match(device const char * ids, ulong stride, uint slots, int expert, ushort lane) {
    const uint a = lane, b = a + 32u;
    const bool x = a < slots && ((device const int *)(ids+(a/8u)*stride))[a%8u] == expert;
    const bool y = b < slots && ((device const int *)(ids+(b/8u)*stride))[b%8u] == expert;
    return uint2(simd_sum(x ? 1u << a : 0u), simd_sum(y ? 1u << a : 0u));
}

// Pair equal experts in slot order. Returns the peer and the row half (2 = alone).
inline uint2 mp_wide_peer(uint2 match, uint slot) {
    const bool high = slot >= 32u;
    const uint bit = 1u << (slot & 31u);
    const uint low = bit - 1u, up = ~(bit | low);
    const uint before0 = high ? match.x : match.x & low;
    const uint before1 = high ? match.y & low : 0u;
    const uint after0 = high ? 0u : match.x & up;
    const uint after1 = high ? match.y & up : match.y;
    if ((popcount(before0) + popcount(before1)) & 1u)
        return uint2(before1 ? 63u-clz(before1) : 31u-clz(before0), 1u);
    if (after0 | after1)
        return uint2(after0 ? ctz(after0) : 32u+ctz(after1), 0u);
    return uint2(slot, 2u);
}
"""


def cut(text, start, end, *, include=False):
    a = text.index(start)
    b = text.index(end, a)
    return text[a:b + (len(end) if include else 0)]


def bank_common(body, name):
    body = replace_once(body, name + "_impl(", name + "_wide_impl(")
    body = replace_once(body, "template<int nr0, typename args_t>",
                        "template<int nr0, short BANKS, typename args_t>")
    body = replace_once(body, "tgpig.y*4;", "tgpig.y*4*BANKS;")
    body = replace_once(body, " sumf[nr0] = {};", " sumf[BANKS][nr0] = {};")
    # Both banks visit the same block before the next weight read.
    body = replace_once(body, "    for (int i = ix; i < nb; i += 2) {\n", """    for (int i = ix; i < nb; i += 2) {
        FOR_UNROLL (short bank = 0; bank < BANKS; ++bank) {
        const uint4 at = min(uint4(0, 1, 2, 3) + uint(4*bank), uint4(args.ne11 - 1 - r1));
""")
    body = replace_once(body, "sumf[row] += dh[0]", "sumf[bank][row] += dh[0]")
    body = replace_once(body, """            dh += args.nb01/2;
        }
    }
""", """            dh += args.nb01/2;
        }
        }
    }
""")
    head = "    for (int row = 0; row < nr0; ++row) {\n        const float"
    body = replace_once(body, head, "    FOR_UNROLL (short bank = 0; bank < BANKS; ++bank) {\n" + head)
    split = body.index("    device float * dst_f32")
    tail = body[split:].replace("sumf[row]", "sumf[bank][row]")
    if tail.count("sumf[bank][row]") != body[split:].count("sumf[row]") or "sumf[bank]" not in tail:
        raise ValueError("Unexpected Q6 reduction")
    body = body[:split] + tail
    old = cut(body, "            FOR_UNROLL (short c = 0; c < 4; ++c)\n", "= total[c];", include=True)
    row = "base_row" if "base_row + row + c*args.ne0" in old else "first_row"
    body = replace_once(body, old, f"""            FOR_UNROLL (short c = 0; c < 4; ++c)
                if (r1 + 4*bank + c < args.ne11)
                    dst_f32[{row} + row + (4*bank + c)*args.ne0] = total[c];""")
    if not body.endswith("    }\n}"):
        raise ValueError("Unexpected Q6 tail")
    return body[:-1] + "    }\n}\n"


def q6_kernels(shader):
    out = ""
    name = "kernel_mul_mv_q6_K_f32_tokens"
    for tail in ("", "_halves"):
        label = name + tail
        start = shader.rindex("template<", 0, shader.index("void " + label + "_impl("))
        body = bank_common(shader[start:shader.index("\n}", start) + 2], label)
        if tail:
            body = replace_once(body, "        const device float * pair = y + 2*side*pitch;\n",
                                "        const uint left = at[2*side], right = at[2*side + 1];\n")
            body = replace_once(body, "float2(pair[k], pair[k + pitch])",
                                "float2(y[k + left*pitch], y[k + right*pitch])")
        else:
            for c in range(4):
                if body.count(f"+{c}*pitch]") != 4:
                    raise ValueError("Unexpected Q6 columns")
                body = body.replace(f"+{c}*pitch]", f"+at[{c}]*pitch]")
        out += "\n" + body
        for banks in (1, 2):
            out += f"""
[[host_name("{label}_wide{banks}")]]
kernel void {label}_wide{banks}({ARGS}{IDS}    {label}_wide_impl<2, {banks}, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}}
"""
    return out


def q8_kernels(shader):
    label = "kernel_mul_mv_q8_0_f32_columns_sync"
    start = shader.rindex("template<", 0, shader.index("void " + label + "_impl("))
    body = shader[start:shader.index("\n}", start) + 2]
    body = replace_once(body, label + "_impl(", "kernel_mul_mv_q8_0_f32_columns_wide_impl(")
    body = replace_once(body, "template<short NR0,", "template<short NR0, short COLS,")
    body = replace_once(body, "tgpig.y*4;", "tgpig.y*COLS;")
    body = replace_once(body, "sumf[4][NR0]", "sumf[COLS][NR0]")
    if body.count("c < 4;") != 3:
        raise ValueError("Unexpected Q8 columns")
    out = "\n" + body.replace("c < 4;", "c < COLS;") + "\n"
    for cols in Q8_COLUMNS:
        out += f"""
[[host_name("kernel_mul_mv_q8_0_f32_columns_wide{cols}")]]
kernel void kernel_mul_mv_q8_0_f32_columns_wide{cols}({ARGS}        threadgroup  char * shmem [[threadgroup(0)]],
{IDS}    kernel_mul_mv_q8_0_f32_columns_wide_impl<2, {cols}, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}}
"""
    return out


def expert_kernels(shader):
    glu = cut(shader, "kernel void kernel_mp_joint_glu(", "\n}", include=True)
    glu = replace_once(glu, "kernel_mp_joint_glu(", "kernel_mp_joint_glu_wide(")
    old = cut(glu, "    const int candidate =", "    const int4 route =")
    glu = replace_once(glu, old, """    const uint2 pair = mp_wide_peer(mp_wide_match(ids, a.nbi1, uint(a.nei1)*8u, expert, lane), slot);
""")
    glu = replace_once(glu, "int4(expert, slot, peer, pair ? int(odd) : 2)",
                       "int4(expert, slot, pair.x, pair.y)")

    short = cut(shader, "kernel void kernel_mp_short_swiglu(", "\n}\n", include=True)
    short = replace_once(short, "kernel_mp_short_swiglu(", "kernel_mp_short_swiglu_wide(")
    old = cut(short, "#if 2 == 2\n", "#endif\n", include=True)
    short = replace_once(short, old, """    const uint2 pair = mp_wide_peer(mp_wide_match(ids, a.nbi1, uint(a.nei1)*8u, expert, lane), slot);
    row += (pair.y == 2u ? uint(sg) : pair.y)*rows;
    if (sg) dest = pair.x;
""")
    return ROUTE + "\n" + glu + "\n\n" + short


def patch_table(table):
    table = replace_once(table, "ids->ne[0] == 8 && ids->ne[1] == 4 &&",
                         "ids->ne[0] == 8 && ids->ne[1] >= 2 && ids->ne[1] <= 8 &&")
    table = replace_once(table, "ids->ne[0]!=8 || ids->ne[1]!=4 ||",
                         "ids->ne[0]!=8 || ids->ne[1]<2 || ids->ne[1]>8 ||")
    table = replace_once(table, "if (nodes[0]->src[2]->ne[1]==4)",
                         "if (nodes[0]->src[2]->ne[1]>=2 && nodes[0]->src[2]->ne[1]<=8)")
    # One int4 per routed slot.
    return replace_once(table, "ggml_nbytes(tmp)<512",
                        "ggml_nbytes(tmp)<16*size_t(ggml_nelements(gate->src[2]))")


def patch_host(host):
    host = replace_once(host, "if (ne21 == 4 && ctx->use_fusion()) {",
                        "if (ne21 >= 2 && ne21 <= 8 && ctx->use_fusion()) {")
    host = replace_once(host, 'bind("kernel_mp_joint_glu");',
                        'bind(ne21 == 4 ? "kernel_mp_joint_glu" : "kernel_mp_joint_glu_wide");')
    host = replace_once(host, 'const char * name = "kernel_mp_short_swiglu";',
                        'const char * name = ne21 == 4 ? "kernel_mp_short_swiglu" : "kernel_mp_short_swiglu_wide";')
    for size in ("ne01/4", "down->ne[0]/16"):
        host = replace_once(host, f"dispatch_threadgroups(enc, {size},1,32,32,2,1);",
                            f"dispatch_threadgroups(enc, {size},1,ne20*ne21,32,2,1);")
    return host


def audit(host):
    """One line per dispatch, so logs count both coverage and fallbacks."""
    at = host.index("static int ggml_metal_op_mul_mat_mv(")
    anchor = "    const size_t smem = pipeline.smem;\n"
    i = host.index(anchor, at) + len(anchor)
    host = host[:i] + r"""
    if (ctx->mp_verify_width && ne11 == ctx->mp_verify_width)
        std::fprintf(stderr, "MPTRACE WIDEVERIFY %d dense %s %d %d rows=%d cols=%d groups=%d\n",
                     ne11, ggml_type_name(op->src[0]->type), ne00, ne01, nr0, nr1, nsg);
""" + host[i:]
    anchor = "    if (props_dev->has_simdgroup_mm && ggml_metal_op_mul_mat_use_mma(op)) {"
    host = replace_once(host, anchor, r"""    if (ctx->mp_verify_width && op->src[1]->ne[1] == ctx->mp_verify_width)
        std::fprintf(stderr, "MPTRACE WIDEVERIFY %d other %s %lld %lld\n", ctx->mp_verify_width,
                     ggml_type_name(op->src[0]->type), (long long)op->src[0]->ne[0], (long long)op->src[0]->ne[1]);
""" + anchor)
    for name, anchor in (
        ("joint", "                ctx->count_fusions(fusion);\n                return 4;"),
        ("glu", "                ctx->count_fusions(fusion);\n                return n;"),
        ("single", "        if (ggml_is_quantized(op->src[0]->type)) {\n            GGML_ASSERT(ne00 >= nsg*nr0);"),
    ):
        start = host.index("static int ggml_metal_op_mul_mat_id_impl(")
        i = host.index(anchor, start)
        host = host[:i] + f"""                if (ctx->mp_verify_width && ne21 == ctx->mp_verify_width)
                    std::fprintf(stderr, "MPTRACE WIDEVERIFY %d expert_{name} %s %d %d\\n",
                                 ne21, ggml_type_name(op->src[0]->type), ne00, ne01);
""" + host[i:]
    return host


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_replay_fold.patch_sources(raw, "replayFold")
    if mode == "control":
        return src
    old = src[MV]
    src[MV] = old + q6_kernels(old) + q8_kernels(old) + expert_kernels(old)
    src[DEVICE] = replace_once(src[DEVICE], MV_PIPELINE, SELECT + MV_PIPELINE)
    src[TABLE] = patch_table(src[TABLE])
    src[HOST] = patch_host(src[HOST])
    if mode == "wideVerifyAudit":
        src[HOST] = audit(src[HOST])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Reuse a single expert map across gate, up, SwiGLU and down at prefill."""

from .build_joint_experts import CHECK, register
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "compact", "compact16")


# Keep the existing tensor kernel arithmetic and the final scatter. Compact
# only private activations. The stock down product uses half inputs.
def shaders(s, dtype):
    a = s.index("template <typename Block>\nkernel void kernel_mp_expert_pair(")
    b = s.index("\n}", a) + 2
    gate = (
        s[s.index("kernel void", a) : b]
        .replace("kernel_mp_expert_pair", "kernel_mp_compact_glu")
        .replace("Block", "block_iq4_xs")
    )
    a = gate.index("        const int id = ids[offset + r];")
    gate = (
        gate[:a]
        + """        const int x = (tiitg%8)*4;
        device @T@ * y = (device @T@ *)dst + ulong(offset+r)*args.ne0 + first;
"""
        + gate[gate.index("        const threadgroup float * pair", a) :]
    )
    gate = (
        gate[: gate.index("        if (first+x+4 <= args.ne0)")]
        + """        *(device @T@4 *)(y+x) = @T@4(value);
    }
}
"""
    )
    a = s.index("kernel void kernel_mul_mm_id_tensor(")
    b = s.index("    using S0_4x4", a)
    down = s[a:b].replace("kernel_mul_mm_id_tensor", "kernel_mp_compact_down")
    down += """    using S0 = half;
    using S1 = half;
    using S0_4x4 = half4x4;
    using S1_2x4 = half2x4;
    using T1_2x4 = @T@2x4;
    using block_q = block_q4_K;
"""
    a = s.index("        const device uint * routes =", b)
    down += s[a : s.index("        const device T1 * act", a)]
    down += """        const device @T@ * act[2];
        FOR_UNROLL (int i=0; i<2; ++i) {
            const uint row = offset + min(uint(i*32 + tiitg/4), count-1);
            act[i] = (const device @T@ *)src1 + ulong(row)*args.ne00 + 8*(tiitg%4);
        }
"""
    a = s.index("        threadgroup S0 * weights =", a)
    down += s[a : s.index("            if (is_same<block_q", a)] + "            {\n"
    a = s.index("                static_assert(alignof(block_q4_K)", a)
    down += s[a : s.index("            } else {", a)] + "            }\n"
    a = s.index("            threadgroup_barrier(", a)
    down += s[a : s.index("        return;\n    }", a)] + "}\n"
    return s + "\n" + (gate + down).replace("@T@", dtype)


def apply(src, mode, *, short=False):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return src
    check = replace_once(CHECK, "ids->ne[0]!=8 || ids->ne[1]!=4", "ids->ne[1]<256")
    check = replace_once(
        check, "w->ne[0]!=512 || w->ne[1]%16", "w->ne[0]<512 || w->ne[0]%256"
    )
    check = replace_once(
        check, "uintptr_t(w->data)%4", "uintptr_t(glu->data)%16 || uintptr_t(w->data)%4"
    )
    # The zero dispatch runs alongside mapping, before gate inputs retire.
    check = replace_once(
        check,
        "mp_overlaps(w, glu)",
        """mp_overlaps(down, ids) || mp_overlaps(down, gate->src[1]) ||
         mp_overlaps(down, gate->src[0]) || mp_overlaps(down, nodes[1]->src[0]) ||
         mp_overlaps(w, glu)""",
    )
    if short:
        from .build_joint_experts import apply as short_apply

        short_apply(src, "save", include_pattern=False)
        # Register one pattern for both encoders. Four-token verification
        # uses its own dimensions and layout guards.
        marker = "static bool mp_joint_check("
        verify = CHECK[CHECK.index(marker) :].replace(
            "mp_joint_check", "mp_verify_check"
        )
        check = replace_once(check, marker, verify + "\n" + marker)
        start = check.index(marker)
        condition = "    const auto * gate = nodes[0];"
        check = check[:start] + replace_once(
            check[start:],
            condition,
            """    if (nodes[0]->src[2]->ne[1]==4)
        return mp_verify_check(fusion,nodes,gf,indices,idx,mode);
"""
            + condition,
        )
    register(src, check)
    src[MATMUL] = shaders(src[MATMUL], "half" if mode == "compact16" else "float")
    h = src[HOST]
    marker = "        const ggml_metal_fusion * pair = nullptr;"
    h = replace_once(h, marker, marker + "\n        ggml_tensor * next_down = nullptr;")
    marker = "            if (candidate && ggml_metal_fusion_get_id(candidate) == GGML_METAL_FUSION_MP_EXPERT)"
    h = replace_once(
        h,
        marker,
        """            if (candidate && n==4 && ggml_metal_fusion_get_id(candidate)==GGML_METAL_FUSION_MP_JOINT) {
                const ggml_tensor * nodes[] = {op,ctx->node(idx+1),ctx->node(idx+2),ctx->node(idx+3)};
                const int scratch = mp_plan_buffer(nodes);
                GGML_ASSERT(scratch>=0);
                const size_t desc = ggml_metal_op_mul_mat_id_extra_tpe(op);
                if (desc + ggml_metal_op_mul_mat_id_extra_ids(op) <= ggml_nbytes(nodes[scratch])) {
                    bid_tpe = ggml_metal_get_buffer_id(ctx->node(idx+scratch));
                    bid_ids = bid_tpe;
                    bid_ids.offs += desc;
                    pair = candidate;
                    next_down = ctx->node(idx+3);
                    bid_dst = ggml_metal_get_buffer_id(ctx->node(idx+2));
                }
            }
"""
        + marker,
    )
    a = h.index("        // zero the rows that no expert owns", h.index(marker))
    b = h.index("        // this barrier", a)
    zero = h[a:b].replace(
        "ggml_metal_kargs_mul_mm_id_zero args",
        "const auto * zero = next_down ? next_down : op;\n            ggml_metal_kargs_mul_mm_id_zero args",
    )
    zero = (
        zero.replace("*/ ne0,", "*/ int32_t(zero->ne[0]),")
        .replace("*/ nb1,", "*/ zero->nb[1],")
        .replace("*/ nb2,", "*/ zero->nb[2],")
    )
    zero = replace_once(
        zero,
        "enc, bid_dst,  2",
        "enc, next_down ? ggml_metal_get_buffer_id(next_down) : bid_dst,  2",
    )
    h = h[:a] + zero + h[b:]
    h = replace_once(
        h,
        "                const char * name = op->src[0]->type == GGML_TYPE_IQ4_XS ?",
        """                const char * name = next_down ? "kernel_mp_compact_glu" :
                        op->src[0]->type == GGML_TYPE_IQ4_XS ?""",
    )
    marker = "                ctx->count_fusions(pair);\n                return 3;"
    h = replace_once(
        h,
        marker,
        r"""                ctx->count_fusions(pair);
                if (next_down) {
                    ggml_metal_op_concurrency_reset(ctx);
                    const char * name = "kernel_mp_compact_down";
                    auto p = ggml_metal_library_get_pipeline(lib,name);
                    if (!p.pipeline) p = ggml_metal_library_compile_pipeline(lib,name,name,nullptr);
                    auto * w = next_down->src[0];
                    args.ne00 = w->ne[0];
                    args.nb01 = w->nb[1];
                    args.nb02 = w->nb[2];
                    args.ne0 = next_down->ne[0];
                    args.ne1 = next_down->ne[1];
                    ggml_metal_encoder_set_pipeline(enc,p);
                    ggml_metal_encoder_set_bytes(enc,&args,sizeof(args),0);
                    ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),1);
                    ggml_metal_encoder_set_buffer(enc,bid_dst,2);
                    ggml_metal_encoder_set_buffer(enc,bid_tpe,3);
                    ggml_metal_encoder_set_buffer(enc,bid_ids,4);
                    ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(next_down),5);
                    ggml_metal_encoder_set_threadgroup_memory_size(enc,smem,0);
                    ggml_metal_encoder_dispatch_threadgroups(enc,max_tiles,(args.ne0+63)/64,1,128,1,1);
                    if (std::getenv("MP_TRACE_VERIFY"))
                        std::fprintf(stderr,"MP_COMPACT %d %d %d %d\n",ne00,ne01,ne20,ne21);
                    return 4;
                }
                return 3;""",
    )
    src[HOST] = h
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Keep two private Q8_0 products in MPP through their split SwiGLU consumer."""

from . import build_proof
from .build_fusion_v5 import HEADER, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "q8PromptGlu")

# Unlike the single-output chain matcher, two parallel MMs are independent.
# Require both intermediates to be private and follow the GLU operand order,
# regardless of which branch the graph enumerated first.
CHECK = """
static bool mp_q8_prompt_glu_check(const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph * gf, const int * indices, int idx, ggml_metal_fusion_mode mode) {
    const auto * out = nodes[2];
    const auto * a = out->src[0];
    const auto * b = out->src[1];
    if (!a || !b || a == b || !((a == nodes[0] && b == nodes[1]) ||
                                 (a == nodes[1] && b == nodes[0])) ||
        ggml_get_op_params_i32(out,0) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(out,1) ||
        out->type != GGML_TYPE_F32 || out->view_src || !ggml_is_matrix(out) ||
        !ggml_is_contiguous(out) || out->ne[0] < 128 || out->ne[0]%64 ||
        out->ne[1] < 256 || out->ne[1]%64 || ggml_nelements(out) > INT32_MAX) return false;
    const auto * x = a->src[1];
    if (!x || x != b->src[1] || x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) ||
        !ggml_is_contiguous(x) || x->ne[0]<512 || x->ne[0]%32 ||
        x->ne[1]!=out->ne[1] || ggml_nelements(x)>INT32_MAX) return false;
    for (const auto * mm : {a,b}) {
        const auto * w = mm->src[0];
        if (!w || mm->view_src || mm->type != GGML_TYPE_F32 || mm->src[2] ||
            !ggml_are_same_shape(out,mm) || !ggml_is_contiguous(mm) ||
            w->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(w) || !ggml_is_contiguous(w) ||
            w->ne[0] != x->ne[0] || w->ne[1] != out->ne[0] || ggml_nelements(w)>INT32_MAX ||
            ggml_prec_get_src(mm,1)!=GGML_PREC_UNDEFINED ||
            ggml_get_src_scale(mm,0) || ggml_get_src_scale(mm,1)) return false;
        if (mode == GGML_METAL_FUSION_FULL &&
            (uintptr_t(w->data)%2 || mp_overlaps(w,out))) return false;
    }
    if (mode == GGML_METAL_FUSION_FULL &&
        (uintptr_t(x->data)%16 || uintptr_t(out->data)%16 || mp_overlaps(x,out))) return false;
    const ggml_op ops[] = {GGML_OP_MUL_MAT,GGML_OP_MUL_MAT,GGML_OP_GLU};
    return ggml_can_fuse_subgraph_ext(gf,indices+idx,3,ops,indices+idx+2,1);
}
"""
PATTERN = """
    { GGML_METAL_FUSION_MP_Q8_PROMPT_GLU, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU },
      {}, true, mp_q8_prompt_glu_check },
"""

LAUNCH = r"""
    if (ctx->use_fusion() && op->src[0]->type == GGML_TYPE_Q8_0 &&
        op->ne[1] >= 256 && op->ne[1]%64 == 0 && op->ne[0]%64 == 0 &&
        ggml_metal_device_get_props(ctx->dev)->has_tensor &&
        ggml_metal_device_get_props(ctx->dev)->max_theadgroup_memory_size >= 8192) {
        int n = 1;
        const auto * f = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (f && n == 3 && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_MP_Q8_PROMPT_GLU) {
            const auto * out = ctx->node(idx+2);
            const char * name = "kernel_mp_q8_prompt_glu";
            auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
            if (!p.pipeline) p = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
            if (p.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(p) >= 128) {
                auto enc = ctx->enc;
                int dims[4] = {int(op->src[1]->ne[0]),int(out->ne[0]),int(out->ne[1]),0};
                ggml_metal_encoder_set_pipeline(enc,p);
                ggml_metal_encoder_set_bytes(enc,dims,sizeof(dims),0);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(out->src[0]->src[0]),1);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(out->src[1]->src[0]),2);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op->src[1]),3);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(out),4);
                ggml_metal_encoder_set_threadgroup_memory_size(enc,8192,0);
                ggml_metal_encoder_dispatch_threadgroups(enc,dims[1]/64,dims[2]/64,1,128,1,1);
                ctx->count_fusions(f);
                if (std::getenv("MP_TRACE_VERIFY"))
                    std::fprintf(stderr,"MP_Q8_PROMPT_GLU %d %d %d\n",dims[0],dims[1],dims[2]);
                return 3;
            }
        }
    }
"""

SHADER = """
// Full 64-by-64 tiles only. Two FP32 tensors use the same MPP layout, so the
// gate and up components can be combined without assuming lane coordinates.
kernel void kernel_mp_q8_prompt_glu(
        constant int4 & dims,
        device const block_q8_0 * gate,
        device const block_q8_0 * up,
        device float * x,
        device float * dst,
        threadgroup half * slab [[threadgroup(0)]],
        uint2 tile [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const int kdim = dims.x;
    const uint col = 64*tile.x;
    const uint tok = 64*tile.y;
    const ulong row = ulong(col + tid/2)*(kdim/32);
    auto wg = tensor(slab, dextents<int,2>(32,64));
    auto wu = tensor(slab+2048, dextents<int,2>(32,64));
    auto values = tensor(x, dextents<int,2>(kdim,dims.z), array<int,2>({1,kdim}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(64,64,static_cast<int>(dynamic_extent),false,true,true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto g = mm.get_destination_cooperative_tensor<decltype(values),decltype(wg),float>();
    auto u = mm.get_destination_cooperative_tensor<decltype(values),decltype(wu),float>();
    for (int k = 0; k < kdim; k += 32) {
        half4x4 a,b;
        dequantize_q8_0(gate + row + k/32, short(tid%2), a);
        dequantize_q8_0(up + row + k/32, short(tid%2), b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup half4x4 *)(slab + 16*tid) = a;
        *(threadgroup half4x4 *)(slab + 2048 + 16*tid) = b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto act = tensor(x + ulong(tok)*kdim + k, dextents<int,2>(32,64),
                          array<int,2>({1,kdim}));
        mm.run(act,wg,g);
        mm.run(act,wu,u);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < g.get_capacity(); ++i) {
        const float z = g[i];
        const float v = u[i];
        const float silu = z / (1.0f + exp(-z));
        g[i] = silu*v;
    }
    auto out = tensor(dst + ulong(tok)*dims.y + col, dextents<int,2>(64,64),
                      array<int,2>({1,dims.y}));
    g.store(out);
}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    anchor = "    GGML_METAL_FUSION_NONE = 0,"
    src[HEADER] = replace_once(
        src[HEADER], anchor, anchor + "\n    GGML_METAL_FUSION_MP_Q8_PROMPT_GLU,"
    )
    anchor = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    src[TABLE] = replace_once(src[TABLE], anchor, CHECK + anchor + PATTERN)
    anchor = "int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {\n    ggml_tensor * op = ctx->node(idx);"
    src[HOST] = replace_once(src[HOST], anchor, anchor + LAUNCH)
    anchor = "#endif // GGML_METAL_HAS_TENSOR"
    src[MATMUL] = replace_once(src[MATMUL], anchor, SHADER + anchor)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

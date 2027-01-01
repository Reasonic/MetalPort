"""Cheaper checks of 2 to 4 rows for Qwen4 in fast mode: the gate of the four streams and their sum in one kernel. MP_M2_NO=STREAMGATE turns it off. The engine does so on every chip but an M4 Max and an M5."""
from metalport.gguf.build_moe import replace_once
from .build_prefill import CONTEXT, HOST

MATVEC = "kernels/mul_mv.metal"


def trace(src):
    """MP_CHECK_TRACE=1 prints the times of each command buffer of a graph."""
    s = src[CONTEXT]
    s = replace_once(s, "    if (!mp_chain.trace) return;\n    const double at", "    static int mine = -1;\n    if (mine < 0) mine = getenv(\"MP_CHECK_TRACE\") != NULL;\n    if (!mp_chain.trace && !mine) return;\n    const double at")
    return {**src, CONTEXT: s}


# The gate of the four streams (Q6_K, 256 -> 4 x width), its sigmoid and the mean of the gated streams in one kernel for 2 to 4 rows of text.
# Stock stores the gate (4 x width values a row), waits for it and reads it again. From 5 rows on this kernel saved nothing certain (M4 Max).
GATE_PLAN = """
static const ggml_tensor * mp_check_gate_of(ggml_metal_op_t ctx, const ggml_tensor * mix) {
    if (mix->op != GGML_OP_DSV4_HC_PRE || !mix->src[1] || !mix->src[1]->view_src) return nullptr;
    const auto * mm = mix->src[1]->view_src;
    return mm->op == GGML_OP_MUL_MAT && ctx->mp_has(ctx->mp_late, mm) ? mm : nullptr;
}
static ggml_metal_pipeline_with_params mp_check_gate_pipeline(ggml_metal_op_t ctx, int64_t rows) {
    const std::string name = "kernel_mp_check_gate_" + std::to_string(rows);
    return mp_late_pipeline(ctx, name.c_str());
}
static bool mp_check_gate_plan(ggml_metal_op_t ctx, int idx) {
    static const bool on = [] { const char * no = std::getenv("MP_M2_NO"); return !no || !std::strstr(no, "STREAMGATE"); }();
    const auto * mm = ctx->node(idx);
    if (!on || !ctx->use_fusion() || mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_Q6_K || mm->view_src || !ggml_is_matrix(mm)) return false;
    const auto * w = mm->src[0], * b = mm->src[1];
    const int64_t T = mm->ne[1];
    if (T < 2 || T > 4 || T != ctx->mp_verify_width || w->ne[0] != 256 || !ggml_is_matrix(w) || !ggml_is_contiguous(w) || !w->data || uintptr_t(w->data) % 2 ||
        b->type != GGML_TYPE_F32 || !ggml_is_matrix(b) || b->nb[0] != 4 || b->nb[1] % 16 || !b->data || uintptr_t(b->data) % 16 ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD || !ctx->mp_private(idx, 1)) return false;
    const int last = std::min(ctx->n_nodes(), idx + 64);
    for (int i = idx + 1; i < last; ++i) {
        const auto * mix = ctx->node(i);
        if (mix->op != GGML_OP_DSV4_HC_PRE || !mix->src[1] || mix->src[1]->view_src != mm) continue;
        const auto * gate = mix->src[1], * x = mix->src[0];
        if (!ggml_get_op_params_i32(mix, 1) || gate->op != GGML_OP_RESHAPE || gate->src[0] != mm || gate->view_offs || ctx->mp_view_between(idx, i, mm, GGML_OP_RESHAPE) != gate ||
            !mp_plain(x) || !mp_plain(mix) || !ggml_is_matrix(mix) || mix->ne[0] % 32 || mix->ne[1] != T || mm->ne[0] != 4*mix->ne[0] || x->ne[3] != 1 ||
            x->ne[0] != mix->ne[0] || x->ne[1] != 4 || x->ne[2] != T || !ggml_are_same_shape(x, gate) || ggml_nelements(x) > INT32_MAX ||
            !mp_apart(mix, x) || !mp_apart(mix, b) || !mp_kept(ctx, idx, i, b)) return false;
        auto p = mp_check_gate_pipeline(ctx, T);
        if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 32) return false;
        ctx->mp_late.push_back(mm);
        return true;
    }
    return false;
}
static void mp_check_gate_run(ggml_metal_op_t ctx, const ggml_tensor * mm, const ggml_tensor * mix) {
    mp_late_wait(ctx, {mm, mix});
    const uint32_t dims[2] = {uint32_t(mix->ne[0]), uint32_t(mm->src[1]->nb[1]/4)};
    const float scale = ggml_get_op_params_f32(mix, 0);
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, mp_check_gate_pipeline(ctx, mix->ne[1]));
    ggml_metal_encoder_set_bytes(enc, (void *) dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mm->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mm->src[1]), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mix->src[0]), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mix), 4);
    ggml_metal_encoder_set_bytes(enc, (void *) &scale, sizeof(scale), 5);
    ggml_metal_encoder_dispatch_threadgroups(enc, dims[0], 1, 1, 32, 1, 1);
    mp_late_done(ctx, {mm, mix});
}
"""
GATE_CALL = """    if (!ctx->mp_has(ctx->mp_late, node) && mp_check_gate_plan(ctx, idx)) return 1;
    if (const auto * gate = mp_check_gate_of(ctx, node)) { mp_check_gate_run(ctx, gate, node); return 1; }
"""
GATE_SHADER = """
// A SIMD group has one output, and each lane 8 of its 256 weights.
template<short M> kernel void kernel_mp_check_gate(constant uint2 & dims [[buffer(0)]], device const block_q6_K * w [[buffer(1)]], device const float * y [[buffer(2)]],
        device const float * x [[buffer(3)]], device float * out [[buffer(4)]], constant float & scale [[buffer(5)]],
        uint i [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const short ip = lane/16, l = 2*(lane%16);
    float4 y0[M], y1[M];
    FOR_UNROLL (short m = 0; m < M; ++m) {
        device const float * p = y + m*dims.y + 128*ip + l;
        const float2 a = *(device const packed_float2 *) p, b = *(device const packed_float2 *) (p + 32), c = *(device const packed_float2 *) (p + 64), d = *(device const packed_float2 *) (p + 96);
        y0[m] = float4(a.x, b.x, c.x, d.x); y1[m] = float4(a.y, b.y, c.y, d.y);
    }
    float mixed[M];
    FOR_UNROLL (short m = 0; m < M; ++m) mixed[m] = 0;
    FOR_UNROLL (short h = 0; h < 4; ++h) {
        device const block_q6_K & k = w[h*dims.x + i];
        device const uchar * q1 = k.ql + 64*ip + l, * q2 = q1 + 32, * qh = k.qh + 32*ip + l;
        device const char * s = (device const char *) k.scales + 8*ip + l/16;
        const float4 f = float4(s[0], s[2], s[4], s[6]);
        const float4 w0 = f*float4(int4(q1[0] & 15, q2[0] & 15, q1[0] >> 4, q2[0] >> 4) + int4((qh[0] & 3) << 4, (qh[0] & 12) << 2, qh[0] & 48, (qh[0] & 192) >> 2) - 32);
        const float4 w1 = f*float4(int4(q1[1] & 15, q2[1] & 15, q1[1] >> 4, q2[1] >> 4) + int4((qh[1] & 3) << 4, (qh[1] & 12) << 2, qh[1] & 48, (qh[1] & 192) >> 2) - 32);
        const float d = k.d;
        FOR_UNROLL (short m = 0; m < M; ++m) {
            const float g = 1.0f/(1.0f + exp(-simd_sum(d*(dot(w0, y0[m]) + dot(w1, y1[m])))));
            mixed[m] = fma(x[(4*m + h)*dims.x + i], g, mixed[m]);
        }
    }
    if (lane == 0) FOR_UNROLL (short m = 0; m < M; ++m) out[m*dims.x + i] = scale*mixed[m];
}
typedef decltype(kernel_mp_check_gate<4>) mp_check_gate_t;
""" + "".join(f'template [[host_name("kernel_mp_check_gate_{m}")]] kernel mp_check_gate_t kernel_mp_check_gate<{m}>;\n' for m in (2, 3, 4))


def gate(src):
    s = src[HOST]
    s = replace_once(s, "static bool mp_more_mix_plan(ggml_metal_op_t ctx, int idx) {\n", GATE_PLAN + "static bool mp_more_mix_plan(ggml_metal_op_t ctx, int idx) {\n")
    at = "    if (!ctx->mp_has(ctx->mp_late, node) && (mp_more_mix_plan(ctx, idx)"
    s = replace_once(s, at, GATE_CALL + at)
    return {**src, HOST: s, MATVEC: src[MATVEC] + GATE_SHADER}


def apply(src):
    return gate(trace(src))

"""Qwen4 prompts from 64 tokens: convolution, activation and the norms of query and key in one step. MP_M2_NO=FRONT turns it off.

build_t_prompt_late runs the delta net's convolution over 8192 channels and writes 32 KB a token; two norms read half of it again and write it
anew. Here one SIMD group owns the 128 channels of a head for 8 tokens. It writes heads of query and key only in their normed form and the
others as they are. The arithmetic is the same, 32 bits, in the same order: no difference on random numbers.
Anything unusual in the graph keeps the separate steps: another reader of what is no longer written, or memory that is still in use.
"""
from metalport.gguf.build_moe import replace_once
from .build_prefill import HOST

SHADERS = "kernels/ssm.metal"

MEMBER = "    std::vector<const ggml_tensor *> mp_sparse;"
SKIP = "    if (!ctx->mp_has(ctx->mp_late, node)) mp_late_gate_plan(ctx, idx);\n"
RUN = "static void mp_late_conv_run(ggml_metal_op_t ctx, int idx, const ggml_tensor * cat) {\n"
DECLARE = "static bool mp_front_run(ggml_metal_op_t ctx, int idx, const ggml_tensor * cat);\n"

CODE = """// idx: the convolution's first node. cat: history and input, joined only at both ends.
static bool mp_front_run(ggml_metal_op_t ctx, int idx, const ggml_tensor * cat) {
    static const bool on = [] { const char * no = std::getenv("MP_M2_NO"); return !no || !std::strstr(no, "FRONT"); }();
    const auto * silu = ctx->node(idx + 2), * input = cat->src[1], * filter = ctx->node(idx + 1)->src[1];
    const int64_t C = silu->ne[0], T = silu->ne[1];
    const size_t row = size_t(C)*4;
    if (!on || C % 128 || C > 65536 || !mp_plain(silu) || !mp_plain(filter) || !mp_plain(cat) || !input->data || uintptr_t(input->data) % 16 || input->nb[1] % 16) return false;
    int norm[2] = {-1, -1}, n = 1;
    for (int i = idx + 3; i < std::min(ctx->n_nodes() - 1, idx + 64) && norm[1] < 0; ++i) {
        const auto * m = ctx->node(i);
        if (m->op == GGML_OP_RMS_NORM && m->src[0]->view_src == silu) norm[norm[0] >= 0] = i;
    }
    if (norm[1] < 0) return false;
    const ggml_tensor * out[2] = {ctx->node(norm[0] + 1), ctx->node(norm[1] + 1)};
    int64_t head[2], heads = ctx->node(norm[0])->ne[1];
    for (int j = 0; j < 2; ++j) {
        const auto * x = ctx->node(norm[j])->src[0];
        const auto * f = ctx->can_fuse(norm[j], GGML_METAL_FUSION_FULL, &n);
        if (!f || n != 2 || ggml_metal_fusion_get_id(f) != GGML_METAL_FUSION_NORM_SCALE || out[j]->op != GGML_OP_SCALE || !mp_plain(out[j]) || !ggml_are_same_shape(x, out[j]) || x->ne[0] != 128 ||
            x->ne[1] != heads || x->nb[0] != 4 || x->nb[1] != 512 || x->nb[2] != row || x->ne[2] != T || x->ne[3] != 1 || x->view_offs % 512 || x->view_offs + heads*512 > row) return false;
        head[j] = x->view_offs/512;
        if (ggml_get_op_params_f32(ctx->node(norm[j]), 0) != ggml_get_op_params_f32(ctx->node(norm[0]), 0) || ggml_get_op_params_f32(out[j], 0) != ggml_get_op_params_f32(out[0], 0)) return false;
    }
    if (std::abs(head[0] - head[1]) < heads) return false;
    for (const auto * t : {out[0], out[1]}) for (const auto * s : {silu, input, filter, cat}) if (!mp_apart(t, s)) return false;
    if (!mp_apart(out[0], out[1])) return false;
    // The results are there early: nobody may use their memory before the norms' own places. And nobody else may read the heads that are not written.
    for (int i = idx + 3; i < ctx->n_nodes(); ++i) {
        const auto * m = ctx->node(i);
        if (i == norm[0] || i == norm[1] || ggml_is_empty(m) || m->op == GGML_OP_NONE || m->op == GGML_OP_VIEW || m->op == GGML_OP_RESHAPE || m->op == GGML_OP_PERMUTE || m->op == GGML_OP_TRANSPOSE) continue;
        const bool early = i < norm[1];
        for (const auto * t : {out[0], out[1]}) if (early && m != out[0] && !mp_apart(m, t)) return false;
        for (const auto * s : m->src) if (s) {
            if (early && mp_root(s) != out[0] && s != ctx->node(norm[0]) && (!mp_apart(s, out[0]) || !mp_apart(s, out[1]))) return false;
            if (s == silu) return false;
            if (s->view_src != silu) continue;
            const size_t from = s->view_offs % row;
            if (s->nb[0] != 4 || s->nb[1] != 512 || s->nb[2] % row || from % 512 || from + s->ne[1]*512 > row) return false;
            for (int j = 0; j < 2; ++j) if (int64_t(from/512) < head[j] + heads && head[j] < int64_t(from/512) + s->ne[1]) return false;
        }
    }
    auto p = mp_late_pipeline(ctx, "kernel_mp_front");
    if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 32) return false;
    if (ctx->mem_ranges && (!mp_range_free(ctx->mem_ranges, out[0], true) || !mp_range_free(ctx->mem_ranges, out[1], true))) ggml_metal_op_concurrency_reset(ctx);
    uint32_t dims[8] = {uint32_t(C/4), uint32_t(T), uint32_t(input->nb[1]/16), uint32_t(head[0]), uint32_t(head[1]), uint32_t(heads), 0, 0};
    float form[2] = {ggml_get_op_params_f32(ctx->node(norm[0]), 0), ggml_get_op_params_f32(out[0], 0)};
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, p);
    ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_bytes(enc, form, sizeof(form), 1);
    int k = 2;
    for (const auto * t : {cat, input, filter, silu, out[0], out[1]}) ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(t), k++);
    ggml_metal_encoder_dispatch_threadgroups(enc, C/128, (T + 7)/8, 1, 32, 1, 1);
    if (ctx->mem_ranges) for (const auto * t : {out[0], out[1]}) mp_range_claim(ctx->mem_ranges, t, true);
    ggml_metal_op_concurrency_add(ctx, cat);   // later writers of the projection must wait for this read
    if (std::getenv("MP_TRACE_COPY")) std::fprintf(stderr, "MP_FRONT %d %d\\n", int(T), int(heads));
    for (int i : norm) for (int j : {0, 1}) ctx->mp_front.push_back(ctx->node(i + j));
    return true;
}
"""

SHADER = """
// kernel_mp_late_conv and the norms of query and key. One SIMD group owns the 128 channels of a head for 8 tokens.
kernel void kernel_mp_front(constant uint * dims [[buffer(0)]], constant float * form [[buffer(1)]], device const float4 * history [[buffer(2)]], device const float4 * input [[buffer(3)]],
        device const packed_float4 * filter [[buffer(4)]], device float4 * out [[buffer(5)]], device float4 * q [[buffer(6)]], device float4 * k [[buffer(7)]],
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint width = dims[0], step = dims[2], heads = dims[5], col = group.x*32 + lane, start = group.y*8;
    const bool first = group.x - dims[3] < heads, normed = first || group.x - dims[4] < heads;
    device float4 * to = first ? q + (group.x - dims[3])*32 + lane : k + (group.x - dims[4])*32 + lane;
    float4 f[4];
    FOR_UNROLL (uint c = 0; c < 4; ++c) f[c] = float4(filter[4*col + c]);
    const float4x4 w = transpose(float4x4(f[0], f[1], f[2], f[3]));
    device const float4 * before = start == 0 ? history + col : input + ulong(start - 3)*step + col;
    const ulong apart = start == 0 ? width : step;
    float4 a = before[0], b = before[apart], c = before[2*apart];
    device const float4 * in = input + ulong(start)*step + col;
    FOR_UNROLL (uint i = 0; i < 8; ++i) {
        if (start + i >= dims[1]) return;
        const float4 d = in[ulong(i)*step];
        const float4 v = a*w[0] + b*w[1] + c*w[2] + d*w[3];
        a = b; b = c; c = d;
        const float4 y = v/(1.0f + exp(-v));
        if (normed) {
            const float scale = 1.0f/sqrt(simd_sum(dot(y, y))/128 + form[0]);
            to[ulong(start + i)*heads*32] = (y*scale)*form[1];
        } else out[ulong(start + i)*width + col] = y;
    }
}
"""


def apply(src):
    host = replace_once(src[HOST], MEMBER, "    std::vector<const ggml_tensor *> mp_front;     // norms that mp_front_run has already written\n" + MEMBER)
    host = replace_once(host, RUN, DECLARE + RUN + "    if (mp_front_run(ctx, idx, cat)) return;\n")
    host = replace_once(host, SKIP, "    if (ctx->mp_has(ctx->mp_front, node)) return 1;\n" + SKIP)
    at = "// GET_ROWS of three history rows, CONCAT with the new rows"
    host = replace_once(host, at, CODE + at)
    return {**src, HOST: host, SHADERS: src[SHADERS] + SHADER}

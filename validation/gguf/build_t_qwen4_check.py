"""Cheaper checks of 2 to 4 rows for Qwen4 in fast mode: the gate of the four streams and their sum in one kernel (MP_M2_NO=GATEROWS turns it off), and the matrix before the delta net with rows in pairs (PAIRROWS)."""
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
    static const bool on = [] { const char * no = std::getenv("MP_M2_NO"); return !no || !std::strstr(no, "GATEROWS"); }();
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


# The large Q5_K matrix before the delta net (2048 -> 12288) with 2 to PAIR_ROWS rows of text. Stock's kernel always multiplies 8 rows and fills up the rest.
# Here a SIMD group has 2 rows, and all SIMD groups of a group the same weights. Codes and text are multiplied in FP16, scales and sums are FP32.
PAIR_ROWS, PAIR_OUTPUTS = 2, 2
PAIR_HOST = """
static int mp_check_pair(ggml_metal_op_t ctx, const ggml_tensor * op) {
    static const bool on = [] { const char * no = std::getenv("MP_M2_NO"); return !no || !std::strstr(no, "PAIRROWS"); }();
    const auto * w = op->src[0], * x = op->src[1];
    const int64_t T = op->ne[1];
    if (!on || T < 2 || T > @MOST@ || T != ctx->mp_verify_width || w->type != GGML_TYPE_Q5_K || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(op) || !ggml_is_matrix(w) || !ggml_is_contiguous(w) || !ggml_is_matrix(x) || w->ne[0] != 2048 || w->ne[1] % @OUTPUTS@ || w->ne[1] < 2048 ||
        x->nb[0] != 4 || x->nb[1] % 16 || op->nb[0] != 4 || !w->data || !x->data || uintptr_t(w->data) % 4 || uintptr_t(x->data) % 16 || ggml_nbytes(w)/4 > UINT32_MAX ||
        ggml_get_src_scale(op, 0) || ggml_get_src_scale(op, 1) || ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) return 0;
    auto p = mp_late_pipeline(ctx, "kernel_mp_check_pair");
    const int pairs = (int(T) + 1)/2;
    if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 32*pairs) return 0;
    const uint32_t dims[3] = {uint32_t(x->nb[1]/16), uint32_t(op->nb[1]/4), uint32_t(T)};
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, p);
    ggml_metal_encoder_set_bytes(enc, (void *) dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_dispatch_threadgroups(enc, w->ne[1]/@OUTPUTS@, 1, 1, 32, pairs, 1);
    return 1;
}
""".replace("@MOST@", str(PAIR_ROWS)).replace("@OUTPUTS@", str(PAIR_OUTPUTS))
PAIR_CALL = "    if (const int done = mp_check_pair(ctx, op)) return done;\n"
PAIR_SHADER = """
// Q5_K, 2048 weights an output: 8 blocks of 352/8 = 44 words: d and dmin, 3 words of scales, 8 words with the high bits, 32 words with the low 4 bits.
// A lane has 64 weights with two scales. The loop over them is not unrolled and few values are alive: else the chip moves them out of its registers and is many times slower.
kernel void kernel_mp_check_pair(constant uint3 & dims [[buffer(0)]], device const uint * w [[buffer(1)]], device const float4 * x [[buffer(2)]], device float * out [[buffer(3)]],
        uint g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort pair [[simdgroup_index_in_threadgroup]]) {
    constexpr short R = @OUTPUTS@;
    constexpr float small = 1.0f/16;      // four products with codes up to 31 stay inside FP16 for text values up to 8,400
    const ushort b = lane/4, p = lane%4;
    const uint first = 2*pair, second = min(first + 1, dims.z - 1);
    device const float4 * x0 = x + first*dims.x + lane*16, * x1 = x + second*dims.x + lane*16;
    w += g*R*352 + b*44;
    float4 s[R], all = float4(0.0f);
    FOR_UNROLL (short r = 0; r < R; ++r) s[r] = float4(0.0f);
    for (short i = 0; i < 8; ++i) {
        const half4 l0 = half4(small*x0[i]), l1 = half4(small*x1[i]), h0 = half4(small*x0[8 + i]), h1 = half4(small*x1[8 + i]);
        all += float4(dot(l0, half4(1.0h)), dot(l1, half4(1.0h)), dot(h0, half4(1.0h)), dot(h1, half4(1.0h)));
        FOR_UNROLL (short r = 0; r < R; ++r) {
            const uint q = w[r*352 + 12 + p*8 + i], h = w[r*352 + 4 + i] >> (2*p);
            const half4 lo = half4(as_type<uchar4>((q & 0x0f0f0f0fu) | ((h & 0x01010101u) << 4))), hi = half4(as_type<uchar4>(((q >> 4) & 0x0f0f0f0fu) | ((h & 0x02020202u) << 3)));
            s[r] += float4(dot(lo, l0), dot(lo, l1), dot(hi, h0), dot(hi, h1));
        }
    }
    FOR_UNROLL (short r = 0; r < R; ++r) {
        const uint d = w[r*352], a = w[r*352 + 1], c = w[r*352 + 2], e = w[r*352 + 3];
        const ushort k = 16*(p%2);      // scales of 6 bits: the first four in a, their high bits hold those of the last four. c is the same for the minima.
        const uint sl = p < 2 ? (a >> k) & 63 : ((e >> k) & 15) | (((a >> (k + 6)) & 3) << 4), ml = p < 2 ? (c >> k) & 63 : ((e >> (k + 4)) & 15) | (((c >> (k + 6)) & 3) << 4);
        const uint sh = p < 2 ? (a >> (k + 8)) & 63 : ((e >> (k + 8)) & 15) | (((a >> (k + 14)) & 3) << 4), mh = p < 2 ? (c >> (k + 8)) & 63 : ((e >> (k + 12)) & 15) | (((c >> (k + 14)) & 3) << 4);
        const float scale = as_type<half2>(d)[0]/small, least = as_type<half2>(d)[1]/small;
        const float fl = scale*sl, fh = scale*sh, zl = least*ml, zh = least*mh;
        const float v0 = simd_sum(fl*s[r][0] - zl*all[0] + fh*s[r][2] - zh*all[2]), v1 = simd_sum(fl*s[r][1] - zl*all[1] + fh*s[r][3] - zh*all[3]);
        if (lane == 0) { out[first*dims.y + g*R + r] = v0; if (second > first) out[second*dims.y + g*R + r] = v1; }
    }
}
""".replace("@OUTPUTS@", str(PAIR_OUTPUTS))


def pair(src):
    s = src[HOST]
    at = "static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {\n"
    s = replace_once(s, at, PAIR_HOST + at)
    at = "    constexpr int mp_direct_mask = 31;\n"
    s = replace_once(s, at, PAIR_CALL + at)
    return {**src, HOST: s, MATVEC: src[MATVEC] + PAIR_SHADER}


# The same matrix with up to 8 rows: stock's kernel with the text in FP16 and without reading the next block ahead, which kept twice as many values alive. MP_M2_NO=HALFROWS turns it off.
FEW, DEVICE = "kernels/mul_mv_mma.metal", "ggml-metal-device.cpp"
HALF_HEAD = "template<short NT, short RT>\nkernel void kernel_mul_mv_mma_q5_K_f32("
HALF_FROM = "    snprintf(base, 256, \"kernel_mul_mv_mma_%s_%s_nt%d_rt%d\", ggml_type_name(tsrc0), ggml_type_name(tsrc1), nt, rt);\n"
HALF_HOST = """    static const bool mp_half_rows = [] { const char * no = std::getenv("MP_M2_NO"); return !no || !std::strstr(no, "HALFROWS"); }();
    if (mp_half_rows && tsrc0 == GGML_TYPE_Q5_K && tsrc1 == GGML_TYPE_F32 && rt == 1 && nt == 4) snprintf(base, 256, "kernel_mp_check_half_q5_K");
"""


def half_shader(text):
    at = text.index(HALF_HEAD)
    body = text[at:text.index("template [[host_name(", at)]
    ahead = "        const int ipn = min(ip + NSG, np - 1);\n        load_q5_K_mma_a<NT>(x, ipn, tile.fn, an);\n        load_q5_K_mma_b<RT>(y, ipn, xn);\n"
    first = "    const int ip0 = min((int) sgitg, np - 1);\n    load_q5_K_mma_a<NT>(x, ip0, tile.fn, an);\n    load_q5_K_mma_b<RT>(y, ip0, xn);\n"
    for old, new in (("kernel_mul_mv_mma_q5_K_f32", "kernel_mp_check_half_q5_K"), (ahead, ""), (first, ""), ("simdgroup_float8x8 mb;", "simdgroup_half8x8 mb;"),
                     ("        mul_mv_mma_q5_K_a ac[NT];\n", "        load_q5_K_mma_a<NT>(x, ip, tile.fn, an);\n        load_q5_K_mma_b<RT>(y, ip, xn);\n        mul_mv_mma_q5_K_a ac[NT];\n")):
        body = replace_once(body, old, new)
    return "\n" + body + 'template [[host_name("kernel_mp_check_half_q5_K")]] kernel mul_mv_mma_t kernel_mp_check_half_q5_K<4, 1>;\n'


def half(src):
    return {**src, DEVICE: replace_once(src[DEVICE], HALF_FROM, HALF_FROM + HALF_HOST), FEW: src[FEW] + half_shader(src[FEW])}


def apply(src):
    return half(pair(gate(trace(src))))

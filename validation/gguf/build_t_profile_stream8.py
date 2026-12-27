"""Optional, NOT bit-exact: normalized residual streams are written and read as INT8.

Every stream mix writes a normalized FP32 copy of four residual streams, 134 MB for 4,096 tokens, and reads it twice.
A separate rounding pass costs as much as INT8 products save (docs/INT8_PROMPT.md). Here the residual update, which
holds the values anyway, writes INT8 rows with one scale per stream and token. The residual itself stays FP32.
stream8: the update writes INT8, the Q8_0 projection to 260 outputs multiplies INT8 by INT8 (weights rounded once and
  kept), the Q6_K gate reads the rows as INT8 but keeps its own products in half precision.
stream8Gate: the gate's products are INT8 as well.
It applies only if exactly those two kernels read the copy. All else keeps FP32. Any token count from 1,024.
stream8All / stream8GateAll: the same plus INT8 cache rows in window attention (build_t_profile_kv8).
"""
from . import build_t_expert_any as any_count
from . import build_t_profile_kv8 as kv8
from .build_fusion_v5 import NORM
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_t_prompt_streams import clone

PARTS = {"stream8": (False, False), "stream8Gate": (True, False), "stream8All": (False, True), "stream8GateAll": (True, True)}
MODES = tuple(m + a for m in PARTS for a in ("", "Audit"))
HASHES = any_count.HASHES

MEMBERS = r"""    struct mp_eight { const ggml_tensor * copy; size_t steps; ggml_metal_buffer_id down, gate; size_t down_scales, gate_scales; };
    std::vector<mp_eight> mp_eights;     // stream copies stored as INT8
    const mp_eight * mp_eight_of(const ggml_tensor * t) const {
        if (t && t->view_src) t = t->view_src;
        for (const auto & e : mp_eights) if (e.copy == t) return &e;
        return nullptr;
    }
    // Kernels that read node i, also through reshapes and views. Views too far away count as readers.
    int mp_readers(int i) const {
        int n = 0;
        for (int j = idxs[i]; j < std::min(gf->n_nodes, idxs[i] + 160); ++j) {
            const auto * t = gf->nodes[j];
            if (t == node(i) || t->view_src == node(i)) n += ggml_node_get_use_count(gf, j) - (t != node(i));
        }
        return n;
    }
"""
PLAN = r"""
static bool mp_eight_weights(ggml_metal_op_t ctx, const ggml_tensor * w, const char * store, ggml_metal_buffer_id & copy, size_t & scales) {
    if (w->op != GGML_OP_NONE || w->view_src || !w->buffer || !ggml_is_matrix(w) || !ggml_is_contiguous(w) ||
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    const int dims[4] = {int(w->ne[0]), int(w->ne[1]), 0, 0};
    scales = GGML_PAD(size_t(dims[1]), 64)*dims[0];
    copy = mp_int8_stored((ggml_metal_buffer_t) w->buffer->context, w, mp_late_pipeline(ctx, store), dims, scales);
    return copy.metal != nullptr;
}
// The copy may shrink to INT8 only if its two readers are the kernels below, in the same encoder.
static bool mp_eight_plan(ggml_metal_op_t ctx, int idx) {
    const auto * copy = ctx->node(idx + 2);
    if (copy->view_src || copy->ne[0] % 512 || copy->ne[1] != 4 || copy->ne[2] < 1024 || copy->ne[2] > 65536 || copy->ne[3] != 1 || !ggml_is_contiguous(copy) ||
        !ggml_metal_device_get_props(ctx->dev)->has_tensor || ctx->mp_readers(idx + 2) != 2) return false;
    const auto root = [](const ggml_tensor * t) { return t && t->view_src ? t->view_src : t; };
    const ggml_tensor * down = nullptr, * gate = nullptr;
    for (int j = idx + 3, readers = 0; j < std::min(ctx->n_nodes(), idx + 80) && readers < 2; ++j) {
        const auto * t = ctx->node(j);
        if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (!t->src[s] || root(t->src[s]) != copy) continue;
            ++readers;
            if (t->src[s]->view_offs || !ggml_is_contiguous(t->src[s])) return false;
            if (t->op == GGML_OP_MUL_MAT && s == 1 && t->src[0]->type == GGML_TYPE_Q8_0 && t->src[0]->ne[0] == copy->ne[0]*4 && t->ne[1] == copy->ne[2] &&
                ggml_is_matrix(t) && ggml_is_contiguous(t) && t->type == GGML_TYPE_F32 && ggml_prec_get_src(t, 1) == GGML_PREC_UNDEFINED && !ggml_get_src_scale(t, 0)) down = t;
            else if (t->op == GGML_OP_DSV4_HC_PRE && s == 0 && t->ne[0] == copy->ne[0] && t->ne[1] == copy->ne[2]) {
                int n = 1;
                const auto * fusion = ctx->can_fuse(j - 1, GGML_METAL_FUSION_FULL, &n);
                if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_GATE && ctx->node(j - 1)->op == GGML_OP_MUL_MAT &&
                    ctx->node(j - 1)->src[0]->type == GGML_TYPE_Q6_K && ctx->node(j - 1)->src[0]->ne[0] == 256) gate = ctx->node(j - 1);
            }
        }
    }
    if (!down || !gate) return false;
    for (const char * name : {"kernel_mp_residual_eight", "kernel_mp_residual_open_eight", "kernel_mp_eight_down", "kernel_mp_eight_tail", "kernel_mp_eight_gate", "kernel_mp_int8_store_q8_0", "kernel_mp_int8_store_q6_K"})
        if (!mp_late_pipeline(ctx, name).pipeline) return false;
    if (copy->ne[0]/4 > ggml_metal_pipeline_max_theads_per_threadgroup(mp_late_pipeline(ctx, "kernel_mp_residual_eight")) ||
        copy->ne[0]/4 > ggml_metal_pipeline_max_theads_per_threadgroup(mp_late_pipeline(ctx, "kernel_mp_residual_open_eight")) ||
        ggml_metal_pipeline_max_theads_per_threadgroup(mp_late_pipeline(ctx, "kernel_mp_eight_down")) < 128 ||
        ggml_metal_pipeline_max_theads_per_threadgroup(mp_late_pipeline(ctx, "kernel_mp_eight_gate")) < 128) return false;
    ggml_metal_op::mp_eight e = {copy, GGML_PAD(size_t(ggml_nelements(copy)), 256), {nullptr, 0}, {nullptr, 0}, 0, 0};
    if (!mp_eight_weights(ctx, down->src[0], "kernel_mp_int8_store_q8_0", e.down, e.down_scales)) return false;
    if (@GATE@ && !mp_eight_weights(ctx, gate->src[0], "kernel_mp_int8_store_q6_K", e.gate, e.gate_scales)) return false;
    ctx->mp_eights.push_back(e);
    @TRACE@
    return true;
}
// Q8_0 projection of INT8 streams: one INT32 product per stream, scaled and added in FP32.
static bool mp_eight_down(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const auto * e = ctx->mp_eight_of(op->src[1]);
    if (!e) return false;
    struct { int K, M, N, base; } args = { int(op->src[0]->ne[0]), int(op->ne[0]), int(op->ne[1]), 0 };
    auto enc = ctx->enc;
    const auto x = ggml_metal_get_buffer_id(e->copy);
    auto at = [](ggml_metal_buffer_id b, size_t offset) { b.offs += offset; return b; };
    auto run = [&](const char * name, int base, int tiles, int tokens, int threads) {
        args.base = base;
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, name));
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, e->down, 1);
        ggml_metal_encoder_set_buffer(enc, x, 2);
        ggml_metal_encoder_set_buffer(enc, at(x, e->steps), 3);
        ggml_metal_encoder_set_buffer(enc, at(e->down, e->down_scales), 4);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 5);
        ggml_metal_encoder_dispatch_threadgroups(enc, (args.N + tokens - 1)/tokens, tiles, 1, threads, 1, 1);
    };
    const bool narrow = args.M % 64 && args.M % 64 <= 8;
    run("kernel_mp_eight_down", 0, narrow ? args.M/64 : (args.M + 63)/64, 128, 128);
    if (narrow) run("kernel_mp_eight_tail", args.M/64*64, 1, 32, 32);
    return true;
}
"""
GATE_CALL = r"""            if (const auto * e = ctx->mp_eight_of(mix->src[0])) {
                auto enc = ctx->enc;
                const auto x = ggml_metal_get_buffer_id(e->copy);
                auto at = [](ggml_metal_buffer_id b, size_t offset) { b.offs += offset; return b; };
                int dims[4] = {int(op->src[0]->ne[0]), int(mix->ne[0]), int(mix->ne[1]), 4};
                float scale = ggml_get_op_params_f32(mix, 0);
                // The gate itself is never stored, so its own buffer holds the rounded inputs.
                const size_t inputs = GGML_PAD(size_t(ggml_nelements(op->src[1])), 256);
                const bool whole = e->gate.metal && mp_apart(op, mix) && mp_apart(op, op->src[1]) && mp_apart(op, e->copy) && op->ne[0] >= 256;
                if (whole) {
                    mp_int8_round(ctx, "kernel_mp_int8_inputs", ggml_metal_get_buffer_id(op->src[1]), ggml_metal_get_buffer_id(op), at(ggml_metal_get_buffer_id(op), inputs), dims[0], dims[2]);
                    ggml_metal_op_concurrency_reset(ctx);
                }
                ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, whole ? "kernel_mp_eight_gate8" : "kernel_mp_eight_gate"));
                ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
                ggml_metal_encoder_set_buffer(enc, whole ? e->gate : ggml_metal_get_buffer_id(op->src[0]), 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(whole ? op : op->src[1]), 2);
                ggml_metal_encoder_set_buffer(enc, x, 3);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mix), 4);
                ggml_metal_encoder_set_bytes(enc, &scale, sizeof(scale), 5);
                ggml_metal_encoder_set_buffer(enc, at(x, e->steps), 6);
                if (whole) {
                    ggml_metal_encoder_set_buffer(enc, at(ggml_metal_get_buffer_id(op), inputs), 7);
                    ggml_metal_encoder_set_buffer(enc, at(e->gate, e->gate_scales), 8);
                }
                ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
                ggml_metal_encoder_dispatch_threadgroups(enc, (dims[2]+63)/64, dims[1]/64, 1, 128, 1, 1);
                ctx->count_fusions(fusion);
                return n;
            }
"""
KERNELS = r"""
#ifdef GGML_METAL_HAS_TENSOR
// Streams [token][stream][K/4] in INT8 with one step per stream, weights [output][K] in INT8 with one scale per row.
template<int R, int T, int S>
kernel void kernel_mp_eight_down(constant mp_slim_args & a [[buffer(0)]], device int8_t * w [[buffer(1)]], device int8_t * x [[buffer(2)]],
        device const float * steps [[buffer(3)]], device const float * ws [[buffer(4)]], device float * dst [[buffer(5)]],
        uint2 tg [[threadgroup_position_in_grid]]) {
    const int ra = a.base + tg.y*R, rb = tg.x*T, D = a.K/4;
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    matmul2d<matmul2d_descriptor(T, R, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply), execution_simdgroups<S>> mm;
    float sum[128] = {};
    for (int s = 0; s < 4; ++s) {
        auto weights = tensor(w + ulong(ra)*a.K + s*D, dextents<int, 2>(D, R), array<int, 2>({1, a.K}));
        auto inputs = tensor(x + ulong(rb)*a.K + s*D, dextents<int, 2>(D, a.N - rb), array<int, 2>({1, a.K}));
        auto c = mm.template get_destination_cooperative_tensor<decltype(inputs), decltype(weights), int>();
        mm.run(inputs, weights, c);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < c.get_capacity(); ++i) {
            if (i >= 128 || !c.is_valid_element(i)) continue;
            auto at = c.get_multidimensional_index(i);
            const int m = ra + int(at[0]), n = rb + int(at[1]);
            if (m >= a.M || n >= a.N) continue;
            sum[i] += float(c[i])*steps[n*4 + s];
            if (s == 3) dst[ulong(n)*a.M + m] = sum[i]*ws[m];
        }
    }
}
typedef decltype(kernel_mp_eight_down<64, 128, 4>) mp_eight_down_t;
template [[host_name("kernel_mp_eight_down")]] kernel mp_eight_down_t kernel_mp_eight_down<64, 128, 4>;
template [[host_name("kernel_mp_eight_tail")]] kernel mp_eight_down_t kernel_mp_eight_down<8, 32, 1>;

kernel void kernel_mp_int8_store_q6_K(constant mp_int8_args & a [[buffer(0)]], device const block_q6_K * w [[buffer(1)]],
        device float * scales [[buffer(2)]], device char4 * out [[buffer(3)]],
        uint r [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device const block_q6_K * row = w + ulong(r)*(a.K/256);
    float top = 0;
    for (int i = lane; i < a.K/16; i += 32) {
        float4x4 p;
        dequantize_q6_K(row + i/16, short(i%16), p);
        FOR_UNROLL (short v = 0; v < 4; ++v) { const float4 m = abs(p[v]); top = max(top, max(max(m.x, m.y), max(m.z, m.w))); }
    }
    top = simd_max(top);
    const float scale = top > 0 ? top/127 : 1, inv = 1/scale;
    if (lane == 0) scales[r] = scale;
    out += ulong(r)*(a.K/4);
    for (int i = lane; i < a.K/16; i += 32) {
        float4x4 p;
        dequantize_q6_K(row + i/16, short(i%16), p);
        FOR_UNROLL (short v = 0; v < 4; ++v) out[i*4 + v] = char4(clamp(rint(p[v]*inv), -127.f, 127.f));
    }
}

// kernel_mp_gated_projection with INT8 streams, inputs and weights. Tiles and output order are the same.
kernel void kernel_mp_eight_gate8(constant int4 & dims [[buffer(0)]], device int8_t * weights [[buffer(1)]], device int8_t * tokens [[buffer(2)]],
        device const char4 * hidden [[buffer(3)]], device float4 * dst [[buffer(4)]], constant float & scale [[buffer(5)]],
        device const float * steps [[buffer(6)]], device const float * xs [[buffer(7)]], device const float4 * ws [[buffer(8)]],
        threadgroup int4 * gates [[threadgroup(0)]], uint2 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    constexpr int batch = 64;
    const int kdim = dims.x, width = dims.y, count = dims.z, start = tile.x*batch, column = tile.y*64;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(batch, 64, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto x = tensor(tokens + ulong(start)*kdim, dextents<int, 2>(kdim, count - start), array<int, 2>({1, kdim}));
    float4 mixed[batch/8] = {};
    for (int h = 0; h < dims.w; ++h) {
        auto w = tensor(weights + ulong(h*width + column)*kdim, dextents<int, 2>(kdim, 64), array<int, 2>({1, kdim}));
        auto acc = mm.get_destination_cooperative_tensor<decltype(x), decltype(w), int>();
        mm.run(x, w, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc.store(tensor((threadgroup int *)gates, dextents<int, 2>(64, batch)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 row = ws[(h*width + column)/4 + lane%16];
        FOR_UNROLL (int i = 0; i < batch/8; ++i) {
            const int t = start + i*8 + lane/16;
            if (t < count) {
                const ulong offset = (ulong(t)*dims.w + h)*(width/4) + column/4 + lane%16;
                const float4 prob = 1.0f/(1.0f + exp(-float4(gates[i*128 + lane])*row*xs[t]));
                mixed[i] = fma(float4(hidden[offset])*steps[ulong(t)*dims.w + h], prob, mixed[i]);
            }
        }
    }
    FOR_UNROLL (int i = 0; i < batch/8; ++i) {
        const int t = start + i*8 + lane/16;
        if (t < count) dst[ulong(t)*(width/4) + column/4 + lane%16] = scale*mixed[i];
    }
}
#endif
"""


def eight(source, name, new):
    """The residual update again, writing INT8 rows. The largest value is found together with the RMS sum."""
    return clone(source, name, new, (
        ("device float4 * normalized", "device char4 * normalized"),
        ("        uint row [[threadgroup_position_in_grid]],", "        device float * steps [[buffer(10)]],\n        uint row [[threadgroup_position_in_grid]],"),
        ("    threadgroup float partial[32];\n", "    threadgroup float partial[32], peaks[32];\n    const float4 scaled = value*weight[(row%weight_rows)*width + col], size = abs(scaled);\n"
         "    const float peak = simd_max(max(max(size.x, size.y), max(size.z, size.w)));\n    if (lane == 0) peaks[group] = peak;\n"),
        ("    normalized[pos] = (value*scale)*weight[(row%weight_rows)*width + col];",
         "    const float limit = simd_max(lane < width/32 ? peaks[lane] : 0.0f);\n"
         "    normalized[pos] = limit > 0 ? char4(clamp(rint(scaled*(127/limit)), -127.f, 127.f)) : char4(0);\n"
         "    if (col == 0) steps[row] = limit*scale/127;"),
    ))


def apply(src, gate8, audit=False):
    h, n, m = src[HOST], src[NORM], src[MATMUL]
    anchor = "    std::vector<const ggml_tensor *> mp_late; "
    h = replace_once(h, anchor, MEMBERS + anchor)
    mark = "static int mp_residual_norm(ggml_metal_op_t ctx, int idx, const ggml_metal_fusion * fusion) {"
    h = replace_once(h, mark, "static bool mp_eight_plan(ggml_metal_op_t ctx, int idx);\n" + mark)
    mark = "    ggml_metal_encoder_dispatch_threadgroups(enc, ggml_nrows(update), 1, 1, width, 1, 1);"
    h = replace_once(h, mark, """    if (streams == 4 && mp_eight_plan(ctx, idx)) {
        auto steps = ggml_metal_get_buffer_id(mul);
        steps.offs += ctx->mp_eights.back().steps;
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, open ? "kernel_mp_residual_open_eight" : "kernel_mp_residual_eight"));
        ggml_metal_encoder_set_buffer(enc, steps, 10);
    }
""" + mark)
    mark = "int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {\n    ggml_tensor * op = ctx->node(idx);\n"
    trace = r'std::fprintf(stderr, "MPTRACE EIGHT %d %d\n", int(copy->ne[0]), int(copy->ne[2]));' if audit else ""
    h = replace_once(h, mark, PLAN.replace("@GATE@", "true" if gate8 else "false").replace("@TRACE@", trace) + mark + "    if (mp_eight_down(ctx, op)) return 1;\n")
    mark = '            const char * name = "kernel_mp_gated_projection";'
    h = replace_once(h, mark, GATE_CALL + mark)
    if gate8:
        h = replace_once(h, '"kernel_mp_eight_gate", "kernel_mp_int8_store_q8_0"', '"kernel_mp_eight_gate", "kernel_mp_eight_gate8", "kernel_mp_int8_store_q8_0"')
    n += eight(n, "kernel_mp_residual_norm", "kernel_mp_residual_eight") + eight(n, "kernel_mp_residual_open", "kernel_mp_residual_open_eight")
    gate = clone(m, "kernel_mp_gated_projection", "kernel_mp_eight_gate", (
        ("device const float4 * hidden", "device const char4 * hidden"), ("        constant float & scale,", "        constant float & scale,\n        device const float * steps,"),
        ("fma(hidden[offset],", "fma(float4(hidden[offset])*steps[ulong(t)*dims.w + h],")))
    m += "\n#ifdef GGML_METAL_HAS_TENSOR" + gate + "#endif\n" + KERNELS
    return {**src, HOST: h, NORM: n, MATMUL: m}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = mode.endswith("Audit")
    gate8, cache8 = PARTS[mode.removesuffix("Audit")]
    src = apply(any_count.patch_sources(raw, "expertAny" + ("Audit" if audit else "")), gate8, audit)
    return kv8.apply(src, 4, audit) if cache8 else src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Optional reduced-precision prompt mode: INT8 inputs for the matrix hardware.

NOT exact. Scores and text can differ from the reference, so never compare these
builds with score hashes or mix their timings with the exact results.

Large prompt projections round each token to INT8 with one scale, and round unpacked
weights to INT8 with one scale per row while loading a tile. Products are summed as
INT32. Weight scales come from the block headers. Short batches, verification, attention
and other weight types stay exact.

int8Dense rounds weights every time. int8Stored keeps rounded copies after first use,
about 1.3 GB for Qwen4-35B-A3B, and multiplies them straight from device memory.

Joint experts stay exact: four INT8 layouts were tried on the M5 Max and none beat the
half-precision kernel, because gathering tokens and unpacking weights dominate there.
Inputs much wider than the output stay exact too, since rounding them costs the gain.
"""
from . import build_exact_stack as parent
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_projection_stage import BUFFER
from .build_weight_planes import OBJC

OPS = "ggml-metal-ops.h"
MODES = tuple(m + a for m in ("int8Dense", "int8Stored") for a in ("", "Audit"))
HASHES = {
    **parent.HASHES,
    OPS: "03998d5b179adb1da1b0d9f285da0f82a694d1f61dea4f2a07050b21d2f6cccc",
    OBJC: "c02cf1fa17e8a62c079658840b316ca774e0a9f567ac9ca0320c2ce44aed9087",
    BUFFER: "d49a37498738bafdb580b4b3dad537966973909f762f97b96e02e2dad38d2a2a",
}

SHADER = r"""
// Optional INT8 prompt projections. One scale per token and per weight row.
struct mp_int8_args { int K, M, N, unused; };
constant int MP_INT8_ROWS = 64;
constant int MP_INT8_TOKENS = 128;

static inline float mp_int8_limit(device const block_q5_K * row, int k) {
    // Largest magnitude any code in this group of 32 can represent.
    device const block_q5_K & b = row[k/256];
    const int g = k/32%8;
    const uchar2 f = get_scale_min_k4_just2(g & ~1, g & 1, b.scales);
    const float bias = float(b.dmin)*f.y;
    return max(abs(31*float(b.d)*f.x - bias), abs(bias));
}
static inline float mp_int8_limit(device const block_q8_0 * row, int k) {
    return 127*abs(float(row[k/32].d));
}
static inline void mp_int8_unpack(device const block_q5_K * row, int k, int lane, float inv, thread char4 * out) {
    device const block_q5_K & b = row[k/256];
    const int g = k/32%8;
    const uchar2 f = get_scale_min_k4_just2(g & ~1, g & 1, b.scales);
    const float gain = float(b.d)*f.x*inv, bias = float(b.dmin)*f.y*inv;
    device const uint * low = (device const uint *)(b.qs + 32*(g/2) + 16*lane);
    device const uint * high = (device const uint *)(b.qh + 16*lane);
    FOR_UNROLL (short v = 0; v < 4; ++v) {
        const uint lo = (low[v] >> (4*(g & 1))) & 0x0f0f0f0fu, hi = (high[v] >> g) & 0x01010101u;
        out[v] = char4(clamp(rint(gain*float4(as_type<uchar4>(lo | (hi << 4))) - bias), -127.f, 127.f));
    }
}
static inline void mp_int8_unpack(device const block_q8_0 * row, int k, int lane, float inv, thread char4 * out) {
    device const block_q8_0 & b = row[k/32];
    const float gain = float(b.d)*inv;
    device const packed_char4 * q = (device const packed_char4 *)(b.qs + 16*lane);
    FOR_UNROLL (short v = 0; v < 4; ++v) out[v] = char4(clamp(rint(gain*float4(char4(q[v]))), -127.f, 127.f));
}

template<typename T4>
kernel void kernel_mp_int8_inputs(constant mp_int8_args & a [[buffer(0)]], device const T4 * x [[buffer(1)]],
        device char4 * out [[buffer(2)]], device float * scales [[buffer(3)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int width = a.K/4;
    x += ulong(n)*width;
    out += ulong(n)*width;
    float4 top = 0;
    for (int i = lane; i < width; i += 32) top = max(top, abs(float4(x[i])));
    const float limit = simd_max(max(max(top.x, top.y), max(top.z, top.w)));
    const float scale = limit > 0 ? limit/127 : 1, inv = 1/scale;
    for (int i = lane; i < width; i += 32) out[i] = char4(clamp(rint(float4(x[i])*inv), -127.f, 127.f));
    if (lane == 0) scales[n] = scale;
}

template<typename block_q>
kernel void kernel_mp_int8_weights(constant mp_int8_args & a [[buffer(0)]], device const block_q * w [[buffer(1)]],
        device float * scales [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int block = is_same<block_q, block_q5_K>::value ? 256 : 32;
    device const block_q * row = w + ulong(r)*(a.K/block);
    float top = 0;
    for (int k = 32*lane; k < a.K; k += 32*32) top = max(top, mp_int8_limit(row, k));
    top = simd_max(top);
    if (lane == 0) scales[r] = top > 0 ? top/127 : 1;
}

template<typename block_q>
kernel void kernel_mp_int8_matmul(constant mp_int8_args & a [[buffer(0)]], device const block_q * w [[buffer(1)]],
        device int8_t * x [[buffer(2)]], device const float * xs [[buffer(3)]], device const float * ws [[buffer(4)]],
        device float * dst [[buffer(5)]], threadgroup int8_t * sa [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    constexpr int block = is_same<block_q, block_q5_K>::value ? 256 : 32;
    const int ra = tg.y*MP_INT8_ROWS, rb = tg.x*MP_INT8_TOKENS;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(MP_INT8_TOKENS, MP_INT8_ROWS, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto weights = tensor(sa, dextents<int, 2>(64, MP_INT8_ROWS));
    auto shape = tensor(x, dextents<int, 2>(64, a.N - rb), array<int, 2>({1, a.K}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(weights), int>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0;

    // Inactive lanes repeat the last valid row. Their results are never stored.
    const int r = min(ra + int(t/2), a.M - 1), lane = t%2;
    device const block_q * row = w + ulong(r)*(a.K/block);
    const float inv = 1/ws[r];
    threadgroup char4 * o = (threadgroup char4 *)(sa + (t/2)*64 + 16*lane);
    x += ulong(rb)*a.K;
    for (int k = 0; k < a.K; k += 64) {
        char4 p[4], q[4];
        mp_int8_unpack(row, k, lane, inv, p);
        mp_int8_unpack(row, k + 32, lane, inv, q);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short v = 0; v < 4; ++v) { o[v] = p[v]; o[v + 8] = q[v]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto inputs = tensor(x + k, dextents<int, 2>(64, a.N - rb), array<int, 2>({1, a.K}));
        mm.run(inputs, weights, c);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        auto at = c.get_multidimensional_index(i);
        const int m = ra + int(at[0]), n = rb + int(at[1]);
        if (m < a.M && n < a.N) dst[ulong(n)*a.M + m] = float(c[i])*(ws[m]*xs[n]);
    }
}

// Write rounded rows once, then multiply them directly from device memory.
template<typename block_q>
kernel void kernel_mp_int8_store(constant mp_int8_args & a [[buffer(0)]], device const block_q * w [[buffer(1)]],
        device float * scales [[buffer(2)]], device char4 * out [[buffer(3)]],
        uint r [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int block = is_same<block_q, block_q5_K>::value ? 256 : 32;
    device const block_q * row = w + ulong(r)*(a.K/block);
    float top = 0;
    for (int k = 32*lane; k < a.K; k += 32*32) top = max(top, mp_int8_limit(row, k));
    top = simd_max(top);
    const float scale = top > 0 ? top/127 : 1;
    if (lane == 0) scales[r] = scale;
    out += ulong(r)*(a.K/4);
    for (int k = 16*lane; k < a.K; k += 16*32) {
        char4 p[4];
        mp_int8_unpack(row, k & ~31, k/16%2, 1/scale, p);
        FOR_UNROLL (short v = 0; v < 4; ++v) out[k/4 + v] = p[v];
    }
}
kernel void kernel_mp_int8_ready(constant mp_int8_args & a [[buffer(0)]], device int8_t * w [[buffer(1)]],
        device int8_t * x [[buffer(2)]], device const float * xs [[buffer(3)]], device const float * ws [[buffer(4)]],
        device float * dst [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]]) {
    const int ra = tg.y*MP_INT8_ROWS, rb = tg.x*MP_INT8_TOKENS;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(MP_INT8_TOKENS, MP_INT8_ROWS, static_cast<int>(dynamic_extent),
        false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto weights = tensor(w + ulong(ra)*a.K, dextents<int, 2>(a.K, MP_INT8_ROWS), array<int, 2>({1, a.K}));
    auto inputs = tensor(x + ulong(rb)*a.K, dextents<int, 2>(a.K, a.N - rb), array<int, 2>({1, a.K}));
    auto c = mm.get_destination_cooperative_tensor<decltype(inputs), decltype(weights), int>();
    mm.run(inputs, weights, c);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        auto at = c.get_multidimensional_index(i);
        const int m = ra + int(at[0]), n = rb + int(at[1]);
        if (m < a.M && n < a.N) dst[ulong(n)*a.M + m] = float(c[i])*(ws[m]*xs[n]);
    }
}

typedef decltype(kernel_mp_int8_inputs<float4>) mp_int8_inputs_f32;
template [[host_name("kernel_mp_int8_inputs")]] kernel mp_int8_inputs_f32 kernel_mp_int8_inputs<float4>;
typedef decltype(kernel_mp_int8_weights<block_q5_K>) mp_int8_weights_q5;
typedef decltype(kernel_mp_int8_weights<block_q8_0>) mp_int8_weights_q8;
typedef decltype(kernel_mp_int8_store<block_q5_K>) mp_int8_store_q5;
typedef decltype(kernel_mp_int8_store<block_q8_0>) mp_int8_store_q8;
template [[host_name("kernel_mp_int8_store_q5_K")]] kernel mp_int8_store_q5 kernel_mp_int8_store<block_q5_K>;
template [[host_name("kernel_mp_int8_store_q8_0")]] kernel mp_int8_store_q8 kernel_mp_int8_store<block_q8_0>;
typedef decltype(kernel_mp_int8_matmul<block_q5_K>) mp_int8_matmul_q5;
typedef decltype(kernel_mp_int8_matmul<block_q8_0>) mp_int8_matmul_q8;
template [[host_name("kernel_mp_int8_weights_q5_K")]] kernel mp_int8_weights_q5 kernel_mp_int8_weights<block_q5_K>;
template [[host_name("kernel_mp_int8_weights_q8_0")]] kernel mp_int8_weights_q8 kernel_mp_int8_weights<block_q8_0>;
template [[host_name("kernel_mp_int8_matmul_q5_K")]] kernel mp_int8_matmul_q5 kernel_mp_int8_matmul<block_q5_K>;
template [[host_name("kernel_mp_int8_matmul_q8_0")]] kernel mp_int8_matmul_q8 kernel_mp_int8_matmul<block_q8_0>;
"""

PLAN = r"""
extern "C" ggml_metal_buffer_id mp_int8_stored(ggml_metal_buffer_t, const ggml_tensor *,
        ggml_metal_pipeline_with_params, const int *, size_t);
static ggml_metal_pipeline_with_params mp_int8_pipeline(ggml_metal_op_t ctx, const char * name) {
    auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
    return p.pipeline ? p : ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
}
// Round rows and write their scales. The source and both outputs must not overlap.
static void mp_int8_round(ggml_metal_op_t ctx, const char * name, ggml_metal_buffer_id from,
                          ggml_metal_buffer_id to, ggml_metal_buffer_id scales, int width, int rows) {
    int dims[4] = {width, 0, rows, 0};
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, mp_int8_pipeline(ctx, name));
    ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, from, 1);
    ggml_metal_encoder_set_buffer(enc, to, 2);
    ggml_metal_encoder_set_buffer(enc, scales, 3);
    ggml_metal_encoder_dispatch_threadgroups(enc, rows, 1, 1, 32, 1, 1);
}
// Scratch after the output: rounded inputs, input scales, weight scales.
struct mp_int8_plan { size_t inputs, input_scales, weight_scales, total; };
static bool mp_int8_plan_for(const ggml_tensor * op, mp_int8_plan & plan) {
    const auto * w = op->src[0];
    const auto * x = op->src[1];
    if (op->op != GGML_OP_MUL_MAT || !w || !x || (w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q8_0) ||
        x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_matrix(w) || !ggml_is_matrix(x) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) || op->view_src ||
        ggml_prec_get_src(op, 1) == GGML_PREC_F32 || ggml_get_src_scale(op, 0) || w->ne[0] < 2048 || w->ne[0] > 65536 || w->ne[0] % 256 ||
        w->ne[1] < 1024 || w->ne[1] < w->ne[0]/4 || x->ne[1] < 1024) return false;
    plan.inputs = GGML_PAD(ggml_nbytes(op), 256);
    plan.input_scales = plan.inputs + GGML_PAD(size_t(ggml_nelements(x)), 256);
    plan.weight_scales = plan.input_scales + GGML_PAD(size_t(x->ne[1])*sizeof(float), 256);
    plan.total = plan.weight_scales + size_t(w->ne[1])*sizeof(float);
    return true;
}
size_t ggml_metal_op_mp_int8_extra(const ggml_tensor * op) {
    mp_int8_plan plan;
    return mp_int8_plan_for(op, plan) ? plan.total - ggml_nbytes(op) : 0;
}

static bool mp_int8_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    mp_int8_plan plan;
    if (!props->has_tensor || props->max_theadgroup_memory_size < 4096 || !mp_int8_plan_for(op, plan)) return false;
    const std::string suffix = op->src[0]->type == GGML_TYPE_Q5_K ? "_q5_K" : "_q8_0";
    auto get = [&](const std::string & name) { return mp_int8_pipeline(ctx, name.c_str()); };
    auto inputs = get("kernel_mp_int8_inputs");
    auto scales = get("kernel_mp_int8_weights" + suffix);
    auto matmul = get("kernel_mp_int8_matmul" + suffix);
    if (!inputs.pipeline || !scales.pipeline || !matmul.pipeline ||
        ggml_metal_pipeline_max_theads_per_threadgroup(matmul) < 128) return false;
    const int dims[4] = {int(op->src[0]->ne[0]), int(op->ne[0]), int(op->ne[1]), 0};
    const auto dst = ggml_metal_get_buffer_id(op), w = ggml_metal_get_buffer_id(op->src[0]);
    auto at = [&](size_t offset) { auto b = dst; b.offs += offset; return b; };
    auto enc = ctx->enc;
    const auto * t = op->src[0];
    const size_t rows = GGML_PAD(size_t(dims[1]), 64)*dims[0];
    ggml_metal_buffer_id copy = {nullptr, 0};
    if (@STORED@ && t->op == GGML_OP_NONE && !t->view_src && t->buffer &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        auto ready = get("kernel_mp_int8_ready");
        if (ready.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(ready) >= 128) {
            copy = mp_int8_stored((ggml_metal_buffer_t) t->buffer->context, t, get("kernel_mp_int8_store" + suffix), dims, rows);
            if (copy.metal) matmul = ready;
        }
    }
    mp_int8_round(ctx, "kernel_mp_int8_inputs", ggml_metal_get_buffer_id(op->src[1]), at(plan.inputs),
                  at(plan.input_scales), dims[0], dims[2]);
    if (!copy.metal) {
        ggml_metal_encoder_set_pipeline(enc, scales);
        ggml_metal_encoder_set_bytes(enc, (void *) dims, sizeof(dims), 0);
        ggml_metal_encoder_set_buffer(enc, w, 1);
        ggml_metal_encoder_set_buffer(enc, at(plan.weight_scales), 2);
        ggml_metal_encoder_dispatch_threadgroups(enc, dims[1], 1, 1, 32, 1, 1);
    }
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, matmul);
    ggml_metal_encoder_set_bytes(enc, (void *) dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, copy.metal ? copy : w, 1);
    ggml_metal_encoder_set_buffer(enc, at(plan.inputs), 2);
    ggml_metal_encoder_set_buffer(enc, at(plan.input_scales), 3);
    auto scale = copy.metal ? copy : at(plan.weight_scales);
    if (copy.metal) scale.offs += rows;
    ggml_metal_encoder_set_buffer(enc, scale, 4);
    ggml_metal_encoder_set_buffer(enc, dst, 5);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 4096, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, (dims[2] + 127)/128, (dims[1] + 63)/64, 1, 128, 1, 1);
    @TRACE@
    return true;
}
"""
STORE = r"""
// Rounded copies of read-only weights, owned by the buffer that holds the originals.
struct mp_int8_copy { const void * source; size_t bytes; id<MTLBuffer> data; struct mp_int8_copy * next; };
struct ggml_metal_buffer_id mp_int8_stored(ggml_metal_buffer_t buf, const struct ggml_tensor * t,
        struct ggml_metal_pipeline_with_params pipeline, const int * dims, size_t scales) {
    static NSObject * lock;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ lock = [NSObject new]; });
    const struct ggml_metal_buffer_id miss = {nil, 0};
    @synchronized(lock) {
        for (struct mp_int8_copy * e = buf->mp_int8; e; e = e->next)
            if (e->source == t->data && e->bytes == ggml_nbytes(t)) return (struct ggml_metal_buffer_id){e->data, 0};
        const struct ggml_metal_buffer_id from = ggml_metal_buffer_get_id(buf, t);
        if (!from.metal) return miss;
        id<MTLBuffer> data = [buf->dev->mtl_device newBufferWithLength:scales + dims[1]*sizeof(float) options:MTLResourceStorageModePrivate];
        struct mp_int8_copy * e = data ? calloc(1, sizeof(*e)) : NULL;
        if (!e) { [data release]; return miss; }
        // Finish the copy before any encoder can use it. The shared queue may already hold
        // enqueued buffers that are still being encoded, so waiting on it would deadlock.
        @autoreleasepool {
            id<MTLCommandQueue> queue = [buf->dev->mtl_device newCommandQueue];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline.pipeline->obj];
            [enc setBytes:dims length:4*sizeof(int) atIndex:0];
            [enc setBuffer:from.metal offset:from.offs atIndex:1];
            [enc setBuffer:data offset:scales atIndex:2];
            [enc setBuffer:data offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(dims[1], 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            [queue release];
            if (cb.status != MTLCommandBufferStatusCompleted) { [data release]; free(e); return miss; }
        }
        e->source = t->data;
        e->bytes = ggml_nbytes(t);
        e->data = data;
        e->next = buf->mp_int8;
        buf->mp_int8 = e;
        return (struct ggml_metal_buffer_id){data, 0};
    }
}
"""
TRACE = r"""std::fprintf(stderr, "MPTRACE INT8 %s:%dx%d %d\n", ggml_type_name(op->src[0]->type), dims[0], dims[1], dims[2]);"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = parent.patch_sources(raw, "exactStack")
    src[MATMUL] += "\n#ifdef GGML_METAL_HAS_TENSOR" + SHADER + "#endif\n"
    plan = PLAN.replace("@STORED@", str("Stored" in mode).lower())
    plan = plan.replace("@TRACE@", TRACE if mode.endswith("Audit") else "")
    mark = "int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {"
    host = replace_once(src[HOST], mark, plan + mark)
    mark = "    const int n_fuse = ggml_metal_op_mul_mat_impl(ctx, idx);"
    src[HOST] = replace_once(host, mark, "    if (mp_int8_encode(ctx, op)) return 1;\n" + mark)
    mark = "struct ggml_metal_buffer {"
    obj = replace_once(src[OBJC], mark, "struct mp_int8_copy;\n" + mark + "\n    struct mp_int8_copy * mp_int8;")
    mark = "void ggml_metal_buffer_free(ggml_metal_buffer_t buf) {\n    @autoreleasepool {"
    src[OBJC] = replace_once(obj, mark, STORE + mark + """
        while (buf->mp_int8) {
            struct mp_int8_copy * e = buf->mp_int8;
            buf->mp_int8 = e->next;
            [e->data release];
            free(e);
        }""")
    mark = "size_t ggml_metal_op_mul_mat_id_extra_tpe(const struct ggml_tensor * op);"
    src[OPS] = replace_once(src[OPS], mark, "size_t ggml_metal_op_mp_int8_extra(const struct ggml_tensor * op);\n" + mark)
    mark = "    switch (tensor->op) {\n        case GGML_OP_MUL_MAT_ID:"
    src[BUFFER] = replace_once(src[BUFFER], mark, """    switch (tensor->op) {
        case GGML_OP_MUL_MAT:
            {
                res += ggml_metal_op_mp_int8_extra(tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:""")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

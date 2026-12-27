"""Optional INT8 experts for large prompt batches on the matrix hardware.

NOT exact. Scores and text can differ from the reference, so never compare these builds
with score hashes or mix their timings with exact results.

Gate, up and down products of the joint expert block use INT8 inputs and INT8 weights,
summed as INT32. Each input row and each weight row has one scale. Weights stay in their
file format: a tile is unpacked with one 32-bit integer multiply per two weights, 8 fraction
bits, then rounded and packed with masks. That unpacking gives IQ4_XS columns in the order
0,1,16,17,2,3,18,19..., so the pass that rounds the inputs writes the same order.
Weight row scales are computed on first use and kept, 4 bytes per row, and computed again
after a write to the weight buffer. Batches under 256 tokens, other shapes and devices
without the tensor unit keep the reference kernels.

When only the weighted sum over the experts reads the down product, in the same command
buffer, the product stores half values and the sum reads those. The graph optimizer usually
puts other nodes in between, so the encoder looks ahead and remembers which output is half.

expertHalf builds on exactStack, expertWindowHalf on windowInt8. build_t_expert_int8.py is
the same without half outputs.
"""
from . import build_exact_stack, build_window_attention
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_weight_planes import OBJC

BASES = {"expertHalf": (build_exact_stack, "exactStack"), "expertWindowHalf": (build_window_attention, "windowInt8")}
MODES = tuple(BASES) + tuple(m + "Audit" for m in BASES)
HASHES = {**build_exact_stack.HASHES, **build_window_attention.HASHES}


def wide_table():
    """Both IQ4_XS values of a byte in one word, low column in the low half."""
    values = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
    return ",".join(f"{((values[b >> 4] << 16) + values[b & 15]) & 0xffffffff}u" for b in range(256))


SHADER = r"""
// Optional INT8 experts. One scale per input row and per weight row.
constexpr constant static uint mp_x8_pairs[256] = {@TABLE@};
constexpr constant static char mp_x8_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline int mp_x8_step(device const block_iq4_xs & b, int g) {
    return int(((b.scales_l[g/2] >> (4*(g & 1))) & 15) | (((b.scales_h >> (2*g)) & 3) << 4)) - 32;
}
// Largest weight of each row, divided by 127.
kernel void kernel_mp_x8_scales_iq4(constant int4 & a [[buffer(0)]], device const block_iq4_xs * w [[buffer(1)]],
        device float * out [[buffer(2)]], uint r [[thread_position_in_grid]]) {
    float top = 0;
    for (int n = 0; n < a.x/256; ++n) {
        device const block_iq4_xs & b = w[ulong(r)*(a.x/256) + n];
        for (int g = 0; g < 8; ++g) {
            const float d = float(b.d)*mp_x8_step(b, g);
            for (int j = 0; j < 16; ++j) {
                const uchar q = b.qs[16*g + j];
                top = max(top, max(abs(d*mp_x8_values[q & 15]), abs(d*mp_x8_values[q >> 4])));
            }
        }
    }
    out[r] = top > 0 ? top/127 : 1;
}
kernel void kernel_mp_x8_scales_q4(constant int4 & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]],
        device float * out [[buffer(2)]], uint r [[thread_position_in_grid]]) {
    float top = 0;
    for (int n = 0; n < a.x/256; ++n) {
        device const block_q4_K & b = w[ulong(r)*(a.x/256) + n];
        for (int g = 0; g < 8; ++g) {
            const uchar2 s = get_scale_min_k4_just2(g & ~1, g & 1, b.scales);
            for (int j = 0; j < 32; ++j)
                top = max(top, abs(float(b.d)*s.x*((b.qs[32*(g/2) + j] >> (4*(g & 1))) & 15) - float(b.dmin)*s.y));
        }
    }
    out[r] = top > 0 ? top/127 : 1;
}

// Round each row to INT8. One SIMD group per row. MIXED writes the IQ4_XS byte order.
template<typename T, bool MIXED>
kernel void kernel_mp_x8_round(constant int4 & a [[buffer(0)]], device const T * x [[buffer(1)]],
        device char4 * out [[buffer(2)]], device float * scales [[buffer(3)]],
        uint r [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    x += ulong(r)*(a.x/2);
    out += ulong(r)*(a.x/4);
    auto take = [&](int k) {   // word k of the output row
        const int at = MIXED ? k/8*16 + k%8/4*4 + k%4 : 2*k;
        return float4(float2(x[at]), float2(x[at + (MIXED ? 8 : 1)]));
    };
    float top = 0;
    for (int k = lane; k < a.x/4; k += 32) {
        const float4 v = abs(take(k));
        top = max(top, max(max(v.x, v.y), max(v.z, v.w)));
    }
    top = simd_max(top);
    const float scale = top > 0 ? top/127 : 1, inv = 1/scale;
    if (lane == 0) scales[r] = scale;
    for (int k = lane; k < a.x/4; k += 32) out[k] = char4(rint(take(k)*inv));
}
typedef decltype(kernel_mp_x8_round<float2, true>) mp_x8_round_f32;
typedef decltype(kernel_mp_x8_round<half2, false>) mp_x8_round_f16;
template [[host_name("kernel_mp_x8_inputs")]] kernel mp_x8_round_f32 kernel_mp_x8_round<float2, true>;
template [[host_name("kernel_mp_x8_gated")]] kernel mp_x8_round_f16 kernel_mp_x8_round<half2, false>;

// 32 weights per thread: two half rows of 16. m and z hold 8 fraction bits.
static inline uint mp_x8_pack(uint even, uint odd) { return ((even >> 8) & 0x00ff00ffu) | (odd & 0xff00ff00u); }
static inline uint4 mp_x8_unpack(device const block_iq4_xs & b, int g, int lane, float inv) {
    const uint m = uint(int(rint(256*inv*float(b.d)*mp_x8_step(b, g))));
    device const uint * codes = (device const uint *)(b.qs + 16*g + 8*lane);
    const uchar4 q[2] = {as_type<uchar4>(codes[0]), as_type<uchar4>(codes[1])};
    uint4 out;
    FOR_UNROLL (short j = 0; j < 4; ++j)
        out[j] = mp_x8_pack(mp_x8_pairs[q[j/2][j%2*2]]*m + 0x00800080u, mp_x8_pairs[q[j/2][j%2*2 + 1]]*m + 0x00800080u);
    return out;
}
static inline uint4 mp_x8_unpack(device const block_q4_K & b, int g, int lane, float inv) {
    const uchar2 s = get_scale_min_k4_just2(g & ~1, g & 1, b.scales);
    const uint m = uint(int(rint(256*inv*float(b.d)*s.x)));
    const uint z = uint(0x00800080 - int(rint(256*inv*float(b.dmin)*s.y))*0x00010001);
    const uint4 w = uint4(*(device const packed_uint4 *)(b.qs + 32*(g/2) + 16*lane)) >> (4*(g & 1));
    const uint4 even = (w & 0x000f000fu)*m + z, odd = ((w >> 8) & 0x000f000fu)*m + z;
    return ((even >> 8) & 0x00ff00ffu) | (odd & 0xff00ff00u);
}

// Up to 64 rows of one expert times 128 weight rows: 64 gate and 64 up, or 128 of down.
template<typename block_q, bool PAIR, bool HALF>
kernel void kernel_mp_x8_expert(constant ggml_metal_kargs_mul_mm_id & args [[buffer(0)]],
        device const char * gate [[buffer(1)]], device const char * src1 [[buffer(2)]],
        device const uint * routes [[buffer(3)]], device const int * ids [[buffer(4)]],
        device float * dst [[buffer(5)]], device const char * up [[buffer(6)]],
        device const float * gate_scales [[buffer(7)]], device const float * up_scales [[buffer(8)]],
        device const float * xs [[buffer(9)]], threadgroup char * shmem [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    if (tg.x >= routes[0]) return;
    device const uint * d = routes + 1 + 3*tg.x;
    const uint expert = d[0], offset = d[1], count = d[2];
    constexpr int cols = PAIR ? 64 : 128;
    const int first = tg.y*cols;
    const bool second = PAIR && t >= 64;
    device const float * gs = gate_scales + ulong(expert)*args.ne0 + first, * us = up_scales + ulong(expert)*args.ne0 + first;
    device const block_q * src = (device const block_q *)((second ? up : gate) + expert*args.nb02 + (first + t%cols)*args.nb01);
    const float inv = 1/(second ? us : gs)[t%cols];
    const uint slot = offset + min(uint(t/2), count - 1);
    device const char * act = src1 + ulong(PAIR ? ids[slot]/args.ne20 : int(slot))*args.ne00;

    threadgroup int8_t * weights = (threadgroup int8_t *)shmem, * tokens = weights + 4096;
    threadgroup int * result = (threadgroup int *)shmem;
    using Tile = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>;
    auto w = Tile(weights, dextents<int, 2>(32, 128));
    const auto rows16 = dextents<int, 2>(32, 16);
    auto a0 = Tile(tokens, rows16), a1 = Tile(tokens + 512, rows16), a2 = Tile(tokens + 1024, rows16), a3 = Tile(tokens + 1536, rows16);
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 128, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto s0 = mm.template get_destination_cooperative_tensor<Tile, Tile, int>();
    auto s1 = mm.template get_destination_cooperative_tensor<Tile, Tile, int>();
    auto s2 = mm.template get_destination_cooperative_tensor<Tile, Tile, int>();
    auto s3 = mm.template get_destination_cooperative_tensor<Tile, Tile, int>();
    FOR_UNROLL (ushort i = 0; i < s0.get_capacity(); ++i) { s0[i] = 0; s1[i] = 0; s2[i] = 0; s3[i] = 0; }
    for (int k = 0; k < args.ne00; k += 32) {
        const uint4 lo = mp_x8_unpack(src[k/256], k/32%8, 0, inv), hi = mp_x8_unpack(src[k/256], k/32%8, 1, inv);
        const uint4 x = *(device const packed_uint4 *)(act + k + 16*(t%2));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup uint4 * o = (threadgroup uint4 *)(weights + t*32);
        o[0] = lo; o[1] = hi;
        *(threadgroup uint4 *)(tokens + t*16) = x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(a0, w, s0);
        if (count > 16) mm.run(a1, w, s1);
        if (count > 32) mm.run(a2, w, s2);
        if (count > 48) mm.run(a3, w, s3);
    }
    // Every product is done, so the tiles can hold the results, 32 rows at a time.
    for (uint half_ = 0; half_ < count; half_ += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto low = tensor(result, dextents<int, 2>(128, 16)), high = tensor(result + 2048, dextents<int, 2>(128, 16));
        if (half_ == 0) { s0.store(low); s1.store(high); } else { s2.store(low); s3.store(high); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int x = t%(cols/4)*4;
        for (uint r = t/(cols/4); r < min(count - half_, 32u); r += 512/cols) {
            const uint at = offset + half_ + r;
            const int id = ids[at];
            const float4 g = xs[PAIR ? uint(id/args.ne20) : at]*float4(*(device const packed_float4 *)(gs + x))*float4(*(threadgroup int4 *)(result + r*128 + x));
            if (PAIR) {
                const float4 u = xs[id/args.ne20]*float4(*(device const packed_float4 *)(us + x))*float4(*(threadgroup int4 *)(result + r*128 + 64 + x));
                *(device half4 *)((device half *)dst + ulong(at)*args.ne0 + first + x) = half4((g/(1.0f + exp(-g)))*u);
            } else {
                const ulong pos = (ulong(id/args.ne20)*args.ne1 + id%args.ne20)*args.ne0 + first + x;
                if (HALF) *(device half4 *)((device half *)dst + pos) = half4(clamp(g, -65504.f, 65504.f));
                else *(device packed_float4 *)(dst + pos) = g;
            }
        }
    }
}
typedef decltype(kernel_mp_x8_expert<block_iq4_xs, true, false>) mp_x8_expert_pair;
typedef decltype(kernel_mp_x8_expert<block_q4_K, false, false>) mp_x8_expert_down;
template [[host_name("kernel_mp_x8_pair")]] kernel mp_x8_expert_pair kernel_mp_x8_expert<block_iq4_xs, true, false>;
template [[host_name("kernel_mp_x8_down")]] kernel mp_x8_expert_down kernel_mp_x8_expert<block_q4_K, false, false>;
template [[host_name("kernel_mp_x8_down_half")]] kernel mp_x8_expert_down kernel_mp_x8_expert<block_q4_K, false, true>;

// Weighted sum over the experts of a token, from half values. a = width, tokens, experts.
kernel void kernel_mp_x8_sum(constant int4 & a [[buffer(0)]], device const half4 * x [[buffer(1)]],
        device const float * w [[buffer(2)]], device float4 * out [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
    const int width = a.x/4;
    x += ulong(at.y)*a.z*width + at.x;
    w += at.y*a.z;
    float4 sum = 0;
    for (int e = 0; e < a.z; ++e) sum += float4(x[e*width])*w[e];
    out[ulong(at.y)*width + at.x] = sum;
}
""".replace("@TABLE@", wide_table())

STORE = r"""
// Row scales of read-only weights, owned by the buffer that holds the weights.
struct mp_x8_scales { const void * source; size_t bytes; id<MTLBuffer> data; bool stale; struct mp_x8_scales * next; };
static NSObject * mp_x8_lock(void) {
    static NSObject * lock;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ lock = [NSObject new]; });
    return lock;
}
static void mp_x8_written(ggml_metal_buffer_t buf) {
    @synchronized(mp_x8_lock()) { for (struct mp_x8_scales * e = buf->mp_x8; e; e = e->next) e->stale = true; }
}
struct ggml_metal_buffer_id mp_x8_row_scales(ggml_metal_buffer_t buf, const struct ggml_tensor * t,
        struct ggml_metal_pipeline_with_params pipeline) {
    const struct ggml_metal_buffer_id miss = {nil, 0};
    @synchronized(mp_x8_lock()) {
        struct mp_x8_scales * e = buf->mp_x8;
        while (e && (e->source != t->data || e->bytes != ggml_nbytes(t))) e = e->next;
        if (e && !e->stale) return (struct ggml_metal_buffer_id){e->data, 0};
        const struct ggml_metal_buffer_id from = ggml_metal_buffer_get_id(buf, t);
        const size_t rows = t->ne[1]*t->ne[2];
        if (!from.metal || !pipeline.pipeline) return miss;
        if (!e) {
            id<MTLBuffer> data = [buf->dev->mtl_device newBufferWithLength:rows*sizeof(float) options:MTLResourceStorageModePrivate];
            e = data ? calloc(1, sizeof(*e)) : NULL;
            if (!e) { [data release]; return miss; }
            e->source = t->data;
            e->bytes = ggml_nbytes(t);
            e->data = data;
            e->stale = true;
            e->next = buf->mp_x8;
            buf->mp_x8 = e;
        }
        // Finish before any encoder can use the scales. The shared queue may already hold
        // enqueued buffers that are still being encoded, so waiting on it would deadlock.
        @autoreleasepool {
            const int dims[4] = {(int) t->ne[0], 0, 0, 0};
            id<MTLCommandQueue> queue = [buf->dev->mtl_device newCommandQueue];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline.pipeline->obj];
            [enc setBytes:dims length:sizeof(dims) atIndex:0];
            [enc setBuffer:from.metal offset:from.offs atIndex:1];
            [enc setBuffer:e->data offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            e->stale = cb.status != MTLCommandBufferStatusCompleted;
            [queue release];
        }
        return e->stale ? miss : (struct ggml_metal_buffer_id){e->data, 0};
    }
}
"""

PLAN = r"""
extern "C" ggml_metal_buffer_id mp_x8_row_scales(ggml_metal_buffer_t, const ggml_tensor *, ggml_metal_pipeline_with_params);
static ggml_metal_pipeline_with_params mp_x8_pipeline(ggml_metal_op_t ctx, const char * name) {
    auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
    return p.pipeline ? p : ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
}
// Rounded rows and their scales sit at the end of the GLU result, whose compact half
// output, tile list and routes use the start. They hold the inputs first, then the GLU rows.
struct mp_x8_plan { bool on = false; ggml_metal_buffer_id rows, row_scales, gate, up, down; };
static mp_x8_plan mp_x8_make(ggml_metal_op_t ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const ggml_tensor * glu, const ggml_tensor * down, ggml_metal_buffer_id out) {
    mp_x8_plan plan;
    const auto * x = gate->src[1], * ids = gate->src[2];
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    const size_t slots = ids->ne[0]*ids->ne[1], room = ggml_nbytes(glu)/2;
    const size_t used = ggml_metal_op_mul_mat_id_extra_tpe(gate) + ggml_metal_op_mul_mat_id_extra_ids(gate);
    const size_t tail = GGML_PAD(slots*sizeof(float), 256);
    const size_t most = GGML_PAD(std::max(slots*size_t(glu->ne[0]), size_t(x->ne[0]*x->ne[2])), 256);
    if (!props->has_tensor || props->max_theadgroup_memory_size < 16384 || gate->src[0]->type != GGML_TYPE_IQ4_XS ||
        up->src[0]->type != GGML_TYPE_IQ4_XS || down->src[0]->type != GGML_TYPE_Q4_K || x->type != GGML_TYPE_F32 ||
        x->ne[1] != 1 || !ggml_is_contiguous(x) || gate->src[0]->ne[0] % 256 || glu->ne[0] % 256 || down->ne[0] % 128 ||
        gate->src[0]->ne[0] > 65536 || used > room || most + tail > room - used) return plan;
    for (const char * name : {"kernel_mp_x8_inputs", "kernel_mp_x8_gated", "kernel_mp_x8_pair", "kernel_mp_x8_down"}) {
        const auto p = mp_x8_pipeline(ctx, name);
        if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 128) return plan;
    }
    const ggml_tensor * weights[] = {gate->src[0], up->src[0], down->src[0]};
    ggml_metal_buffer_id * scales[] = {&plan.gate, &plan.up, &plan.down};
    for (int i = 0; i < 3; ++i) {
        const auto * w = weights[i];
        if (w->op != GGML_OP_NONE || w->view_src || !w->buffer || !ggml_is_contiguous(w) ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return plan;
        *scales[i] = mp_x8_row_scales((ggml_metal_buffer_t) w->buffer->context, w,
            mp_x8_pipeline(ctx, i == 2 ? "kernel_mp_x8_scales_q4" : "kernel_mp_x8_scales_iq4"));
        if (!scales[i]->metal) return plan;
    }
    plan.row_scales = out;
    plan.row_scales.offs += 2*room - tail;
    plan.rows = plan.row_scales;
    plan.rows.offs -= most;
    plan.on = true;
    return plan;
}
// Is the only reader of this down product a fused weighted sum in this command buffer?
static bool mp_x8_find_sum(ggml_metal_op_t ctx, int at) {
    const auto * down = ctx->node(at);
    if (!ctx->mp_single_use(at) || !mp_x8_pipeline(ctx, "kernel_mp_x8_sum").pipeline ||
        ggml_metal_pipeline_max_theads_per_threadgroup(mp_x8_pipeline(ctx, "kernel_mp_x8_down_half")) < 128) return false;
    for (int i = at + 1; i < ctx->n_nodes() && i <= at + 64; ++i) {
        const auto * t = ctx->node(i);
        if (t->op != GGML_OP_MUL || t->src[0] != down) continue;
        int n = 1;
        const auto * found = ctx->can_fuse(i, GGML_METAL_FUSION_FULL, &n);
        return found && ggml_metal_fusion_get_id(found) == GGML_METAL_FUSION_MOE_REDUCE;
    }
    return false;
}
static void mp_x8_round(ggml_metal_op_t ctx, const char * name, ggml_metal_buffer_id from, const mp_x8_plan & plan, int width, int rows) {
    int dims[4] = {width, 0, 0, 0};
    ggml_metal_encoder_set_pipeline(ctx->enc, mp_x8_pipeline(ctx, name));
    ggml_metal_encoder_set_bytes(ctx->enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, from, 1);
    ggml_metal_encoder_set_buffer(ctx->enc, plan.rows, 2);
    ggml_metal_encoder_set_buffer(ctx->enc, plan.row_scales, 3);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, rows, 1, 1, 32, 1, 1);
}
"""
TRACE = r"""std::fprintf(stderr, "MPTRACE X8 %d %d %d\n", ne00, ne01, ne21);"""


def attach(host, audit):
    mark = "static int ggml_metal_op_mul_mat_id_impl(ggml_metal_op_t ctx, int idx) {"
    host = replace_once(host, mark, PLAN + mark)
    mark = """

        {
            ggml_metal_kargs_mul_mm_id_map0 args = {"""
    host = replace_once(host, mark, """
        mp_x8_plan x8;
        if (next_down) x8 = mp_x8_make(ctx, op, ctx->node(idx+1), ctx->node(idx+2), next_down, bid_dst);
""" + mark)
    mark = "        if (next_down && ne11 == 1 && op->src[0]->type == GGML_TYPE_IQ4_XS &&"
    host = replace_once(host, mark, """        if (x8.on) {
            mp_x8_round(ctx, "kernel_mp_x8_inputs", bid_src1, x8, ne00, ne21);
            bid_src1 = x8.rows;
        } else
""" + mark)
    host = replace_once(host, 'const char * name = prepared ? "kernel_mp_compact_prepared"',
                        'const char * name = x8.on ? "kernel_mp_x8_pair" : prepared ? "kernel_mp_compact_prepared"')
    mark = "            const int max_tiles = (int) ggml_metal_op_mul_mat_id_max_tiles(op);"
    host = replace_once(host, mark, """            if (x8.on) {
                ggml_metal_encoder_set_buffer(enc, x8.gate, 7);
                ggml_metal_encoder_set_buffer(enc, x8.up, 8);
                ggml_metal_encoder_set_buffer(enc, x8.row_scales, 9);
            }
""" + mark)
    mark = "ggml_metal_encoder_dispatch_threadgroups(enc, max_tiles, (ne01+31)/32, 1, 128, 1, 1);"
    host = replace_once(host, mark, mark.replace("(ne01+31)/32", "x8.on ? ne01/64 : (ne01+31)/32"))
    # The first barrier after the gated product separates it from the zero pass and from this rounding.
    mark = """                if (next_down) {
                    ggml_metal_op_concurrency_reset(ctx);
"""
    host = replace_once(host, mark, mark + """                    bool half_ = false;
                    if (x8.on) mp_x8_round(ctx, "kernel_mp_x8_gated", bid_dst, x8, ne01, ne20*ne21);
""")
    # Look for the weighted sum before the zero pass, which then clears half rows.
    mark = "            const auto * zero = next_down ? next_down : op;\n"
    at = host.index(mark, host.index('mp_x8_round(ctx, "kernel_mp_x8_gated"'))
    host = host[:at] + """            if (x8.on && !ctx->mp_x8_half) half_ = mp_x8_find_sum(ctx, idx + 3);
            if (half_) ctx->mp_x8_half = next_down;
""" + host[at:]
    at = host.index("            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);", at)
    host = host[:at] + "            if (half_) { args.ne0 /= 2; args.nb1 /= 2; args.nb2 /= 2; }\n\n" + host[at:]
    mark = '                    const char * name = "kernel_mp_compact_down";'
    host = replace_once(host, mark, """                    if (x8.on) ggml_metal_op_concurrency_reset(ctx);
                    const char * name = half_ ? "kernel_mp_x8_down_half" : x8.on ? "kernel_mp_x8_down" : "kernel_mp_compact_down";""")
    mark = "                    ggml_metal_encoder_set_buffer(enc,bid_dst,2);\n"
    host = replace_once(host, mark, """                    ggml_metal_encoder_set_buffer(enc,x8.on ? x8.rows : bid_dst,2);
                    if (x8.on) {
                        ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(w),6);
                        ggml_metal_encoder_set_buffer(enc,x8.down,7);
                        ggml_metal_encoder_set_buffer(enc,x8.down,8);
                        ggml_metal_encoder_set_buffer(enc,x8.row_scales,9);
                        """ + (TRACE if audit else "") + """
                    }
""")
    mark = "ggml_metal_encoder_dispatch_threadgroups(enc,max_tiles,(args.ne0+63)/64,1,128,1,1);"
    host = replace_once(host, mark, mark.replace("(args.ne0+63)/64", "x8.on ? args.ne0/128 : (args.ne0+63)/64"))
    # The weighted sum reads the half rows of the output marked above.
    mark = "    auto pipeline = ggml_metal_library_get_pipeline_moe_reduce(lib, (int32_t) experts->ne[1]);"
    host = replace_once(host, mark, """    if (experts == ctx->mp_x8_half) {
        int dims[4] = {int(experts->ne[0]), int(experts->ne[2]), int(experts->ne[1]), 0};
        ctx->mp_x8_half = nullptr;
        ggml_metal_encoder_set_pipeline(enc, mp_x8_pipeline(ctx, "kernel_mp_x8_sum"));
        ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(experts), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(weights), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(dst), 3);
        ggml_metal_encoder_dispatch_threadgroups(enc, dims[0]/4/32, dims[1], 1, 32, 1, 1);
        ctx->count_fusions(fusion);
        """ + ('std::fprintf(stderr, "MPTRACE X8SUM %d %d %d\\n", dims[0], dims[1], dims[2]);' if audit else "") + """
        return n_fuse;
    }

""" + mark)
    mark = "    int mp_draft_rows = 0;\n"
    host = replace_once(host, mark, mark + "    const ggml_tensor * mp_x8_half = nullptr;   // expert output stored as half\n")
    mark = "    // whether to attempt fusion; the toggle lives in the shared fusion debugging context owned"
    return replace_once(host, mark, """    // the node is read by exactly one other node and is not a requested output
    bool mp_single_use(int i) const { return ggml_node_has_n_uses(gf, idxs[i], 1); }

""" + mark)


def apply(src, audit=False):
    """Add the mode to patched sources that still have the joint expert block. Needs MATMUL, HOST and OBJC."""
    src[MATMUL] += "\n#ifdef GGML_METAL_HAS_TENSOR" + SHADER + "#endif\n"
    src[HOST] = attach(src[HOST], audit)
    obj = src[OBJC]
    mark = "struct ggml_metal_buffer {"
    obj = replace_once(obj, mark, "struct mp_x8_scales;\n" + mark + "\n    struct mp_x8_scales * mp_x8;")
    mark = "void ggml_metal_buffer_free(ggml_metal_buffer_t buf) {\n    @autoreleasepool {"
    obj = replace_once(obj, mark, STORE + mark + """
        while (buf->mp_x8) {
            struct mp_x8_scales * e = buf->mp_x8;
            buf->mp_x8 = e->next;
            [e->data release];
            free(e);
        }""")
    # Weights that change need new scales.
    for start, buf in (("void ggml_metal_buffer_memset_tensor(", "buf"), ("void ggml_metal_buffer_set_tensor(", "buf"),
                       ("void ggml_metal_buffer_set_tensor_n(", "buf"), ("bool ggml_metal_buffer_cpy_tensor(", "buf_dst"),
                       ("bool ggml_metal_buffer_cpy_tensor_n(", "buf_dst"), ("void ggml_metal_buffer_clear(", "buf")):
        if obj.count(start) != 1:
            raise ValueError(start)
        at = obj.index("{\n", obj.index(start)) + 2
        obj = obj[:at] + f"    if ({buf}->mp_x8) mp_x8_written({buf});\n" + obj[at:]
    src[OBJC] = obj
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    base, name = BASES[mode.removesuffix("Audit")]
    src = base.patch_sources({k: v for k, v in raw.items() if k in base.HASHES}, name)
    src.setdefault(OBJC, raw[OBJC])
    return apply(src, mode.endswith("Audit"))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

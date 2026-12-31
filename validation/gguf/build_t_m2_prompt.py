"""Optional: faster prompt matrix steps for Macs without a GPU matrix unit (M1 to M4), on top of the exact release. Same bits.

The reference unpacks every weight again for each 32 tokens, passes weights and inputs through threadgroup memory with two
barriers per 32 columns, and reads the FP32 inputs again for each 64 rows. Here one pass per product writes the weights and
one the inputs as half values to scratch space behind the output, in the order the products read them: 8 x 8 tiles, one
column block after the other. The product kernel is then only loads and products, without threadgroup memory or barriers.
Every output still adds the same half products in the same column order, each step one fused FP32 addition.

m2Tiles: tiles only. m2Prompt: also adds the residual that follows a product while storing it. *Audit prints a line per use.
m2Pair: also gives the last output rows of large products to the CPU's matrix unit (Accelerate SGEMM), while the GPU does the others.
Both add the same exact half products in column order with one rounding per step, so the bits do not depend on the split.
That SGEMM adds in this order is an observation (macOS 15.7 on an M2, macOS 26 on an M5), not a documented promise. So every
call compares eight outputs with a plain loop (one token alone does add in another order, so no call has one token). If one bit differs, that loop computes the rows and the CPU gets no more work.
build_modes puts prompt() into exact and fast mode, few_rows() into fast mode, and m2Pair into fast mode only with --pair.
MP_M2_NO=PROMPT,PAIR,FEW,Q4ROWS switches parts off.
m2Rows: only for measuring. The exact release with the few-row matrix kernels of llama.cpp for draft checks of every type.
Nothing changes on a GPU with the matrix unit, below 384 tokens, or for other types and shapes. Only an M2 was measured, so other chips
without the unit need MP_M2_UNIT=1.
Scratch: 2 bytes per weight of the largest eligible matrix plus 2 per input value, 151 MB for a 9B at 2,048 tokens. m2Pair adds 46 MB there.
"""
from . import build_t_exact_prompt as exact
from . import build_t_m2_decode as one_token
from .build_moe import build_variants, replace_once
from .build_prefill import CONTEXT, HOST
from .build_prefill_v2 import MATMUL
from .build_projection_stage import BUFFER

HASHES = exact.HASHES
MODES = ("m2Tiles", "m2Prompt", "m2PromptAudit", "m2Pair", "m2PairAudit", "m2Rows")
DEVICE, DEVICE_H = "ggml-metal-device.m", "ggml-metal-device.h"
LEAST = 384   # tokens: below, writing the weights once costs more than it saves
TYPES = {"q4_0": "2", "q8_0": "2", "q4_K": "QK_NL", "q5_K": "QK_NL", "q6_K": "QK_NL", "iq4_xs": "QK_NL"}

SHADER = r"""
struct mp_m2_args { int K, M, N, sum, first, pitch; };
// Inputs as half: [stripe of 64 tokens][k/8][token%64/8][token%8][k%8]. Tokens past the end become zeros.
kernel void kernel_mp_m2_inputs(constant mp_m2_args & a [[buffer(0)]], device const float4 * x [[buffer(1)]], device half4 * out [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    const uint kb = at.x, n = at.y;
    const bool live = int(n) < a.N;
    device const float4 * from = x + ulong(live ? n : 0)*(a.K/4) + 2*kb;
    device half4 * to = out + ulong(n/64)*(16*a.K) + kb*128 + (n%64)*2;
    to[0] = live ? half4(from[0]) : half4(0);
    to[1] = live ? half4(from[1]) : half4(0);
}
// Weights as half: [stripe of 32 rows][k/8][row%32/8][k%8][row%8]. Eight rows per thread, so each write is 16 bytes in a row.
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
kernel void kernel_mp_m2_weights(constant mp_m2_args & a [[buffer(0)]], device const block_q * w [[buffer(1)]], device half4 * out [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    const uint i = at.x, r8 = at.y, blocks = a.K/(16*nl);
    half4x4 v[8];
    device const block_q * from = w + ulong(r8)*8*blocks + i/nl;
    FOR_UNROLL (short r = 0; r < 8; ++r) dequantize_func(from + r*blocks, short(i%nl), v[r]);
    device half4 * to = out + ulong(r8/4)*(8*a.K) + i*128 + (r8%4)*16;
    FOR_UNROLL (short k = 0; k < 16; ++k) {
        device half4 * line = to + (k/8)*64 + (k%8)*2;
        line[0] = half4(v[0][k/4][k%4], v[1][k/4][k%4], v[2][k/4][k%4], v[3][k/4][k%4]);
        line[1] = half4(v[4][k/4][k%4], v[5][k/4][k%4], v[6][k/4][k%4], v[7][k/4][k%4]);
    }
}
@WEIGHTS@
// Rows for the CPU: the same half values, as FP32 and row by row.
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
kernel void kernel_mp_m2_slice(constant mp_m2_args & a [[buffer(0)]], device const block_q * w [[buffer(1)]], device float4x4 * out [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    const uint row = at.y + a.M, blocks = a.K/(16*nl);   // M: rows of the GPU
    half4x4 v;
    dequantize_func(w + ulong(row)*blocks + at.x/nl, short(at.x%nl), v);
    out[ulong(at.y)*(a.K/16) + at.x] = float4x4(v);
}
@SLICES@
// 8*T tokens x 32 rows per SIMD group, stored in the product's own buffer. That has room for whole tiles behind the last token.
// ADD: then every lane adds the residual for its live tokens. No threadgroup memory, which would limit how many tiles run at once.
template<short T, bool ADD>
kernel void kernel_mp_m2_product(constant mp_m2_args & a [[buffer(0)]], device const half * w [[buffer(1)]], device const half * x [[buffer(2)]], device float * dst [[buffer(3)]],
        device const float * add [[buffer(4)]], device float * sum [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int stripe = tg.x + a.first;
    simdgroup_float8x8 mc[4*T];
    FOR_UNROLL (short i = 0; i < 4*T; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    w += ulong(tg.y)*32*a.K; x += ulong(stripe)*64*a.K;
    for (int k = 0; k < a.K; k += 8) {
        simdgroup_half8x8 ma[4], mb[T];
        FOR_UNROLL (short i = 0; i < 4; ++i) simdgroup_load(ma[i], w + 64*i, 8, 0, false);
        FOR_UNROLL (short i = 0; i < T; ++i) simdgroup_load(mb[i], x + 64*i, 8, 0, false);
        FOR_UNROLL (short i = 0; i < 4*T; ++i) simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
        w += 256; x += 512;
    }
    const ulong at = ulong(stripe)*64*a.pitch + tg.y*32;
    FOR_UNROLL (short i = 0; i < 4*T; ++i) simdgroup_store(mc[i], dst + at + 8*(i%4) + ulong(8)*a.pitch*(i/4), a.pitch, 0, false);
    if (!ADD) return;
    threadgroup_barrier(mem_flags::mem_device);
    for (short t = lane; t < 8*T; t += 32) {
        if (stripe*64 + t >= a.N) break;
        const ulong to = at + ulong(t)*a.pitch;
        FOR_UNROLL (short j = 0; j < 8; ++j)
            *(device float4 *)(sum + to + 4*j) = *(device const float4 *)(dst + to + 4*j) + *(device const float4 *)(add + to + 4*j);
    }
}
#define MP_M2_PRODUCT(t, tokens) template [[host_name("kernel_mp_m2_product_" #tokens)]] kernel decltype(kernel_mp_m2_product<t, false>) kernel_mp_m2_product<t, false>; \
    template [[host_name("kernel_mp_m2_sum_" #tokens)]] kernel decltype(kernel_mp_m2_product<t, true>) kernel_mp_m2_product<t, true>;
MP_M2_PRODUCT(8, 64) MP_M2_PRODUCT(4, 32) MP_M2_PRODUCT(2, 16)
"""
WEIGHT = """template [[host_name("kernel_mp_m2_weights_@T@")]] kernel decltype(kernel_mp_m2_weights<block_@T@, @NL@, dequantize_@T@>) kernel_mp_m2_weights<block_@T@, @NL@, dequantize_@T@>;"""

# Used by the allocator and by the encoder, so both see the same rule.
SLICE = WEIGHT.replace("weights", "slice")
FITS = r"""
#include <cstdlib>
#include <cstring>
// Measured on an M2 (Apple family 8) only, so other chips need MP_M2_UNIT=1. With a matrix unit other kernels own the scratch.
static bool mp_m2_chip(const ggml_metal_device_props * props) {
    static const char * unit = std::getenv("MP_M2_UNIT");
    return !props->has_tensor && props->has_simdgroup_mm && (props->gpu_family == 8 || (unit && !std::strcmp(unit, "1")));
}
static size_t mp_m2_scratch(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT || op->view_src || op->type != GGML_TYPE_F32 || !op->src[0] || !op->src[1] || op->src[2] ||
        ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED || ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) return 0;
    const auto * w = op->src[0], * x = op->src[1];
    if (w->type != GGML_TYPE_Q4_0 && w->type != GGML_TYPE_Q8_0 && w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q6_K && w->type != GGML_TYPE_IQ4_XS) return 0;
    const int64_t K = w->ne[0], M = w->ne[1], N = x->ne[1];
    if (x->type != GGML_TYPE_F32 || !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(op) || K != x->ne[0] || M != op->ne[0] || N != op->ne[1] ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) || K < 256 || K > 65536 || K % 256 || M < 256 || M > 65536 || M % 32 ||
        N < @MIN@ || N > 65536 || K*M > 128*1024*1024) return 0;
    return 32 + 4*M*((N + 63)/64*64 - N) + 2*K*(M + (N + 63)/64*64) + @SLICE@;
}
"""
RUN = r"""
// Returns the number of nodes done, or 0.
static int mp_m2_encode(ggml_metal_op_t ctx, int idx) {
    const auto * op = ctx->node(idx);
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    const size_t need = mp_m2_chip(props) ? mp_m2_scratch(op) : 0;
    const auto * w = op->src[0], * x = op->src[1];
    if (!need || !op->buffer || ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(op->buffer), op) < ggml_nbytes(op) + need ||
        uintptr_t(w->data) % 4 || uintptr_t(x->data) % 16 || uintptr_t(op->data) % 16) return 0;
    const std::string unpack = std::string("kernel_mp_m2_weights_") + ggml_type_name(w->type);
    auto inputs = mp_late_pipeline(ctx, "kernel_mp_m2_inputs"), weights = mp_late_pipeline(ctx, unpack.c_str());
    if (!inputs.pipeline || !weights.pipeline) return 0;
    // A sum with a residual of the same shape, read by nobody else before it is added.
    const ggml_tensor * out = op, * add = nullptr;
    if (@SUM@ && ctx->use_fusion() && idx + 1 < ctx->n_nodes() && ctx->mp_private(idx, 1) && !ggml_get_src_scale(op, 0)) {
        const auto * sum = ctx->node(idx + 1);
        if (sum->op == GGML_OP_ADD && sum->type == GGML_TYPE_F32 && !sum->view_src && (sum->src[0] == op) != (sum->src[1] == op)) {
            const auto * other = sum->src[0] == op ? sum->src[1] : sum->src[0];
            if (other->type == GGML_TYPE_F32 && ggml_are_same_shape(other, op) && ggml_are_same_shape(sum, op) && ggml_is_contiguous(other) && ggml_is_contiguous(sum) &&
                uintptr_t(other->data) % 16 == 0 && uintptr_t(sum->data) % 16 == 0 && (sum->data == other->data || mp_apart(sum, other)) &&
                (sum->data == op->data || mp_apart(sum, op)) && mp_apart(other, op)) { out = sum; add = other; }
        }
    }
    // Whole stripes of 64 tokens, then the last tokens with the smallest tile that holds them.
    const int rest = int(x->ne[1] % 64);
    const auto tile = [&](int tokens) { return mp_late_pipeline(ctx, (std::string(add ? "kernel_mp_m2_sum_" : "kernel_mp_m2_product_") + std::to_string(tokens)).c_str()); };
    auto most = tile(64), last = tile(rest > 32 ? 64 : rest > 16 ? 32 : 16);
    if (!most.pipeline || !last.pipeline) return 0;
    auto enc = ctx->enc;
    struct { int K, M, N, sum, first, pitch; } args = { int(w->ne[0]), int(w->ne[1]), int(x->ne[1]), add != nullptr, 0, int(w->ne[1]) };
    @PLAN@
    const int stripes = (args.N + 63)/64;
    auto wide = ggml_metal_get_buffer_id(op);
    wide.offs = GGML_PAD(wide.offs + size_t(4)*args.pitch*((args.N + 63)/64*64), 16);
    auto half = wide;
    half.offs += size_t(2)*args.K*args.M;
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_pipeline(enc, inputs);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x), 1);
    ggml_metal_encoder_set_buffer(enc, half, 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, args.K/256, stripes*8, 1, 32, 8, 1);
    ggml_metal_encoder_set_pipeline(enc, weights);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w), 1);
    ggml_metal_encoder_set_buffer(enc, wide, 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, args.K/256, args.M/8, 1, 16, 1, 1);
    @START@
    ggml_metal_encoder_set_buffer(enc, wide, 1);
    ggml_metal_encoder_set_buffer(enc, half, 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(add ? add : op), 4);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 5);
    if (args.N/64) ggml_metal_encoder_set_pipeline(enc, most);
    for (; args.first < args.N/64; args.first += 4) {   // 256 tokens at a time with all weights, so their inputs stay in the cache
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, std::min(4, args.N/64 - args.first), args.M/32, 1, 32, 1, 1);
    }
    if (rest) {
        args.first = args.N/64;
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_pipeline(enc, last);
        ggml_metal_encoder_dispatch_threadgroups(enc, 1, args.M/32, 1, 32, 1, 1);
    }
    @JOIN@
    @TRACE@
    return add ? 2 : 1;
}
"""


# Work for the CPU between two shared events: the GPU signals that inputs and weights are ready, and waits for the rows before the next operation.
EVENTS_H = """
typedef void (*mp_pair_work)(const void * args);
void mp_pair_allow(void * list);   // where cut command buffers go, or NULL
void * mp_pair_last(void * first);
bool mp_pair_ready(void);
void mp_pair_start(ggml_metal_encoder_t encoder, mp_pair_work work, const void * args, size_t size);
void mp_pair_join (ggml_metal_encoder_t encoder);
"""
EVENTS = r"""
// Values rise in encoding order, which is also the order of execution: one queue, and only the path that encodes on one thread.
static struct { id<MTLSharedEvent> go, done; dispatch_queue_t queue; uint64_t value; NSMutableArray * list; id<MTLCommandBuffer> now; } mp_pair;
void mp_pair_allow(void * list) { mp_pair.list = (NSMutableArray *) list; }
bool mp_pair_ready(void) { return mp_pair.list != nil; }
void * mp_pair_last(void * first) { void * last = mp_pair.now ? (void *) mp_pair.now : first; mp_pair.now = nil; return last; }
// Hand-overs sit between command buffers. Inside one, GPU work behind a signal does not run beside the CPU (measured on an M2).
static void mp_pair_cut(ggml_metal_encoder_t encoder, bool signal) {
    [encoder->obj endEncoding];
    [encoder->obj release];
    if (signal) [encoder->cmd encodeSignalEvent:mp_pair.go value:mp_pair.value];
    id<MTLCommandBuffer> next = [[encoder->cmd.commandQueue commandBufferWithUnretainedReferences] retain];
    [next enqueue];
    [encoder->cmd commit];
    [mp_pair.list addObject:encoder->cmd];   // checked and released by ggml_metal_synchronize, like the last one
    encoder->cmd = mp_pair.now = next;
    if (!signal) [next encodeWaitForEvent:mp_pair.done value:mp_pair.value];
    encoder->obj = [encoder->concurrent ? [next computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [next computeCommandEncoder] retain];
}
void mp_pair_start(ggml_metal_encoder_t encoder, mp_pair_work work, const void * args, size_t size) {
    if (!mp_pair.go) {
        id<MTLDevice> device = encoder->cmd.device;
        mp_pair.go = [device newSharedEvent];
        mp_pair.done = [device newSharedEvent];
        mp_pair.queue = dispatch_queue_create("mp-pair", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
    }
    const uint64_t value = ++mp_pair.value;
    mp_pair_cut(encoder, true);
    void * copy = malloc(size);
    memcpy(copy, args, size);
    dispatch_async(mp_pair.queue, ^{
        // A failed command buffer never signals. Its status stops the request, so only the wait must end.
        for (int i = 0; mp_pair.go.signaledValue < value && i < 500000; ++i) usleep(20);
        const double from = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6;
        if (mp_pair.go.signaledValue >= value) work(copy);
        @TIMES@
        free(copy);
        mp_pair.done.signaledValue = value;
    });
}
void mp_pair_join(ggml_metal_encoder_t encoder) { mp_pair_cut(encoder, false); }
"""
CPU = r"""
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <cmath>
#include <dispatch/dispatch.h>
#include <atomic>
__asm__(".linker_option \"-framework\", \"Accelerate\"");
static std::atomic<bool> mp_pair_off{false};
struct mp_pair_args { int K, rows, N, pitch; const float * w, * x, * add; float * out; };
// T x rows products as the GPU adds them, whatever order SGEMM uses.
static void mp_pair_plain(int T, int rows, int K, const float * x, const float * w, float * out, int pitch) {
    dispatch_apply(T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
        for (int m = 0; m < rows; ++m) { float sum = 0; for (int k = 0; k < K; ++k) sum = std::fma(x[t*K + k], w[size_t(m)*K + k], sum); out[t*pitch + m] = sum; }
    });
}
static void mp_pair_product(int T, int rows, int K, const float * x, const float * w, float * out, int pitch) {
    if (mp_pair_off) return mp_pair_plain(T, rows, K, x, w, out, pitch);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, rows, K, 1, x, K, w, K, 0, out, pitch);
    const float * xs[8], * ws[8];
    float sum[8] = {};
    int token[8], row[8];
    for (int i = 0; i < 8; ++i) {   // first and last, and six in between that move with the shape
        token[i] = i == 7 ? T - 1 : int(int64_t(i)*T/8);
        row[i] = i == 7 ? rows - 1 : int((int64_t(i)*rows*3/8 + i) % rows);
        xs[i] = x + size_t(token[i])*K; ws[i] = w + size_t(row[i])*K;
    }
    for (int k = 0; k < K; ++k) for (int i = 0; i < 8; ++i) sum[i] = std::fma(xs[i][k], ws[i][k], sum[i]);
    for (int i = 0; i < 8; ++i) {
        const float got = out[size_t(token[i])*pitch + row[i]];
        if (std::memcmp(&sum[i], &got, 4) == 0 || (sum[i] != sum[i] && got != got)) continue;
        mp_pair_off = true;
        std::fprintf(stderr, "MetalPort: SGEMM adds in another order on this Mac, prompts stay on the GPU\n");
        return mp_pair_plain(T, rows, K, x, w, out, pitch);
    }
}
// N x rows outputs, @CHUNK@ tokens at a time. Inputs take the same rounding to half as on the GPU.
static void mp_pair_cpu(const void * raw) {
    const mp_pair_args a = *(const mp_pair_args *) raw;
    static std::vector<float> room;   // used by one serial queue
    const int chunk = @CHUNK@;
    if (room.size() < size_t(chunk + 1)*a.K) room.resize(size_t(chunk + 1)*a.K);
    float * y = room.data();
    for (int n = 0, T; n < a.N; n += T) {
        T = std::min(chunk, a.N - n);
        if (a.N - n - T == 1) ++T;   // one token alone takes another path in Accelerate, with other bits
        const float * x = a.x + size_t(n)*a.K;
        const size_t values = size_t(T)*a.K;
        dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t p) {
            for (size_t i = values/8*p; i < values/8*(p + 1); i += 8) {
                vst1q_f32(y + i, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(x + i))));
                vst1q_f32(y + i + 4, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(x + i + 4))));
            }
        });
        float * out = a.out + size_t(n)*a.pitch;
        const float * add = a.add ? a.add + size_t(n)*a.pitch : nullptr;
        if (!add) { mp_pair_product(T, a.rows, a.K, y, a.w, out, a.pitch); continue; }
        static std::vector<float> part;
        if (part.size() < size_t(chunk + 1)*a.rows) part.resize(size_t(chunk + 1)*a.rows);
        mp_pair_product(T, a.rows, a.K, y, a.w, part.data(), a.rows);
        for (int t = 0; t < T; ++t) vDSP_vadd(part.data() + size_t(t)*a.rows, 1, add + size_t(t)*a.pitch, 1, out + size_t(t)*a.pitch, 1, a.rows);
    }
}
"""
CHUNK, SHARE, WORK = 1024, 23, 4_000_000_000   # tokens per SGEMM, the CPU's share of the rows in percent, least products for a hand-over
PLAN = r"""// Rows for the CPU, whole cache lines on both sides: neither writes to a line of the other.
    const int slice = int(int64_t(args.M)*(args.M > 1024 ? @SHARE@ : 17)/100/32*32);   // SGEMM is slower on few rows
    mp_pair_args cpu = { args.K, slice, args.N, args.M, nullptr, (const float *) x->data, add ? (const float *) add->data : nullptr, (float *) out->data };
    const bool pair = mp_pair_ready() && !mp_pair_off && props->use_shared_buffers && slice >= 64 && int64_t(args.K)*args.M*args.N >= @WORK@ &&
        uintptr_t(out->data) % 128 == 0;
    if (pair) args.M -= slice;"""
START = r"""if (pair) {
        auto rows = mp_late_pipeline(ctx, (std::string("kernel_mp_m2_slice_") + ggml_type_name(w->type)).c_str());
        auto at = half;
        const size_t skip = GGML_PAD(size_t(2)*args.K*(args.pitch + (args.N + 63)/64*64), 64);
        at.offs = wide.offs + skip;
        cpu.w = (const float *) ((char *) op->data + (at.offs - ggml_metal_get_buffer_id(op).offs));
        cpu.out += args.M;
        if (cpu.add) cpu.add += args.M;
        ggml_metal_encoder_set_pipeline(enc, rows);
        ggml_metal_encoder_set_buffer(enc, at, 2);
        ggml_metal_encoder_dispatch_threadgroups(enc, args.K/256, slice/8, 1, 16, 8, 1);
        mp_pair_start(enc, mp_pair_cpu, &cpu, sizeof(cpu));
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    } else ggml_metal_encoder_memory_barrier(enc);"""


def apply(src, add=True, audit=False, pair=False, switched=False):
    """switched: on top of one_token.lossless(), whose switches then decide where and when the CPU gets rows."""
    def fill(text):
        extra = f"64 + 4*K*(M*{SHARE}/100/32*32)" if pair else "0"
        for key, value in {"MIN": LEAST, "SLICE": extra, "SUM": str(add).lower(), "PLAN": PLAN if pair else "", "JOIN": "if (pair) mp_pair_join(enc);" if pair else "",
                           "START": START if pair else "ggml_metal_encoder_memory_barrier(enc);", "TRACE": trace, "SHARE": SHARE, "CHUNK": CHUNK, "WORK": WORK}.items():
            text = text.replace(f"@{key}@", str(value))
        return text
    trace = (r'std::fprintf(stderr, "MPTRACE M2PROMPT %s %d %d %d %d %d\n", ggml_type_name(w->type), args.K, args.pitch, args.N, args.sum, args.pitch - args.M);') if audit else ""
    each = lambda text: "\n".join(text.replace("@T@", t).replace("@NL@", nl) for t, nl in TYPES.items())
    src = {**src, MATMUL: src[MATMUL] + SHADER.replace("@WEIGHTS@", each(WEIGHT)).replace("@SLICES@", each(SLICE) if pair else "")}
    mark = "static int ggml_metal_op_mul_mat_impl("
    host = replace_once(src[HOST], mark, fill(FITS + (CPU if pair else "") + RUN) + mark)
    mark = "        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);"
    src[HOST] = replace_once(host, mark, "        if (const int done = mp_m2_encode(ctx, idx)) return done;\n" + mark)
    mark = "static size_t ggml_backend_metal_buffer_type_get_alloc_size("
    buffer = replace_once(src[BUFFER], mark, fill(FITS) + mark)
    mark = "    // some operations require additional memory for fleeting data:"
    src[BUFFER] = replace_once(buffer, mark, "    if (mp_m2_chip(ggml_metal_device_get_props((ggml_metal_device_t) buft->device->context))) res += mp_m2_scratch(tensor);\n" + mark)
    if pair:
        mark = "static size_t ggml_backend_metal_buffer_type_shared_get_alignment(ggml_backend_buffer_type_t buft) {\n    return 32;"
        wide = "mp_m2_chip(ggml_metal_device_get_props((ggml_metal_device_t) buft->device->context)) ? 128 : 32" if switched else "128"
        src[BUFFER] = replace_once(src[BUFFER], mark, mark.replace("32", wide))
        mark = "void ggml_metal_encoder_end_encoding(ggml_metal_encoder_t encoder);"
        src[DEVICE_H] = replace_once(src[DEVICE_H], mark, mark + EVENTS_H)
        code = replace_once(src[DEVICE], "struct ggml_metal_encoder {\n", "struct ggml_metal_encoder {\n    id<MTLCommandBuffer> cmd;   // borrowed\n    bool concurrent;\n")
        code = replace_once(code, "    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;\n\n    if (concurrent) {", "    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;\n    res->cmd = cmd_buf;\n    res->concurrent = concurrent;\n\n    if (concurrent) {")
        mark = "void ggml_metal_encoder_end_encoding(ggml_metal_encoder_t encoder) {\n    [encoder->obj endEncoding];\n}\n"
        src[DEVICE] = replace_once(code, mark, mark + EVENTS.replace("@TIMES@", 'fprintf(stderr, "MPTRACE PAIR %llu %.3f %.3f\\n", value, from, clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6);' if audit else "(void) from;"))
        mark = "            const bool single = mp_m2_single(gf);\n" if switched else "            const int n_nodes_chunk = 256;\n"
        when = 'if (!single && mp_m2_part(ctx->dev, "PAIR")) ' if switched else ""
        code = replace_once(src[CONTEXT], mark, mark + f"            {when}mp_pair_allow((void *) ctx->cmd_bufs_ext);\n")
        mark = "                if (reads && i1 == gf->n_nodes) ctx->mp_tag = cmd_buf;\n" if switched else "                if (i1 == gf->n_nodes) mp_chain_after(cmd_buf);\n"
        code = replace_once(code, mark, "                cmd_buf = (id<MTLCommandBuffer>) mp_pair_last((void *) cmd_buf);\n" + mark)
        end = code.index("            return GGML_STATUS_SUCCESS;", code.index("mp_pair_allow((void *)"))
        src[CONTEXT] = code[:end] + "            mp_pair_allow(NULL);\n" + code[end:]
    return src


def prompt(src, pair=False):
    """m2Prompt on top of an exact or a fast build, with the switch of the one-token parts. Never on a chip with a matrix unit:
    its own prompt kernels are faster, and some of them keep their scratch in the same place behind the output.
    pair: m2Pair, the CPU's share of large products too, for fast mode only. MP_M2_NO=PAIR turns it off."""
    src = apply({**src, HOST: one_token.part(src[HOST])}, pair=pair, switched=True)
    mark = "        if (const int done = mp_m2_encode(ctx, idx)) return done;\n"
    src[HOST] = replace_once(src[HOST], mark, mark.replace("if (const int done = mp_m2_encode(ctx, idx))", 'if (const int done = mp_m2_part(ctx->dev, "PROMPT") ? mp_m2_encode(ctx, idx) : 0)'))
    return src


DIRECT = "        op->src[1]->ne[1] >= 2 && op->src[1]->ne[1] <= 8 &&\n        op->src[1]->ne[2] == 1 && op->src[1]->ne[3] == 1) {\n        const auto type = op->src[0]->type;\n"
FEW = 2   # rows. On the M2 the matrix kernels win at 2, 3, 4, 5 and 8 rows. Above 8 rows every build uses them already
LIST = "        if (((mp_direct_mask & 1) && type == GGML_TYPE_Q5_K) ||\n"


def few_rows(src, least=FEW):
    """NOT bit-exact against one-row graphs. Checks of drafted tokens with this many rows or more use llama.cpp's few-row matrix kernels
    (kernel_mul_mv_mma) on chips without a matrix unit. The builds before sent Q5_K, Q6_K, Q8_0, BF16 and F32 through the one-row kernels."""
    host = one_token.part(src[HOST])
    off = f'        !(op->src[1]->ne[1] >= {least} && !props_dev->has_tensor && mp_m2_part(ctx->dev, "FEW")) &&\n'
    return {**src, HOST: replace_once(host, DIRECT, off + DIRECT)}


def one_row_q4(src):
    """Exact mode: Q4_K products of a draft check take the one-row kernels too, like the other types before. From 3 rows on they
    took the few-row matrix kernels, which add in another order, so scores differed from direct generation at depth 2 and more."""
    host = one_token.part(src[HOST])
    return {**src, HOST: replace_once(host, LIST, LIST.replace("if (", 'if ((type == GGML_TYPE_Q4_K && mp_m2_part(ctx->dev, "Q4ROWS")) || ', 1))}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "m2Rows":
        src = exact.patch_sources(raw, "exactAllRelease")
        mark = "constexpr int mp_direct_mask = 31;"
        return {**src, HOST: replace_once(src[HOST], mark, "const int mp_direct_mask = props_dev->has_tensor ? 31 : 0;")}
    return apply(exact.patch_sources(raw, "exactAllRelease"), mode != "m2Tiles", mode.endswith("Audit"), mode.startswith("m2Pair"))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

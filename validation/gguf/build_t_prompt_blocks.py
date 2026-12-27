"""Optional prompt kernels, NOT bit-exact: same mathematics, other order of sums.

blockDelta: the gated delta net advances 16 tokens at a time. Within a block the updates
form a small triangular system, solved once per head. The rows of the state then need only
matrix products in FP32. Against FP64 the error equals that of the token-by-token kernel.
Pending tokens are replayed by the ordinary kernel first.
indexTensor: sparse index scores use the matrix hardware, with queries and keys rounded to half
like the ordinary kernel. Against FP64 both are equally far off.
Both apply to shapes, and every other case keeps the ordinary kernel.
Bases: exactStack, or every exact prompt change that passed (blocksExact).
"""
from . import build_t_prompt_exact as exact
from . import build_t_prompt_stage as stage
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

BUFFER = exact.BUFFER
CONTEXT = "ggml-metal-context.m"
HASHES = exact.HASHES
PARTS = ("blockDelta", "indexTensor")
MODES = tuple(m + a for m in PARTS + ("blocks", "blocksExact") for a in ("", "Audit"))

DELTA_SHADER = r"""
struct mp_delta_args { int T, H, KH, nq, nk, nv; };   // n*: floats from one token to the next
constant int MP_DELTA_B = @B@;
// With X = V - decayed K A, a block's outputs are decayed Q A + M X and the state gains (U X)^T K. Finds U and M.
kernel void kernel_mp_delta_plan(constant mp_delta_args & a [[buffer(0)]], device float * q [[buffer(1)]], device float * k [[buffer(2)]],
        device const float * g [[buffer(4)]], device const float * b [[buffer(5)]], device float * out [[buffer(7)]],
        threadgroup float * KK [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int D = 128, B = MP_DELTA_B;
    using namespace mpp::tensor_ops;
    threadgroup float * QK = KK + B*B;
    const uint head = tg.y, t0 = tg.x*B;
    const float scale = 1.0f/sqrt((float)D);
    q += ulong(t0)*a.nq + (head%a.KH)*D;
    k += ulong(t0)*a.nk + (head%a.KH)*D;
    out += (ulong(head)*(a.T/B) + tg.x)*2*B*B;
    matmul2d<matmul2d_descriptor(B, B, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<1>> gram;
    auto tk = tensor(k, dextents<int, 2>(D, B), array<int, 2>({1, a.nk}));
    auto tq = tensor(q, dextents<int, 2>(D, B), array<int, 2>({1, a.nq}));
    auto c = gram.get_destination_cooperative_tensor<decltype(tk), decltype(tk), float>();
    gram.run(tk, tk, c); c.store(tensor(KK, dextents<int, 2>(B, B)));
    gram.run(tq, tk, c); c.store(tensor(QK, dextents<int, 2>(B, B)));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float gain[B];
    for (int t = 0; t < B; ++t) gain[t] = exp(g[head + (t0 + t)*a.H]);
    for (int j = lane; j < B; j += 32) {
        float x[B];
        for (int t = 0; t < B; ++t) {
            float sum = t == j, d = 1;
            for (int u = t - 1; u >= j; --u) { d *= gain[u + 1]; sum -= (d*KK[t*B + u])*x[u]; }
            x[t] = t < j ? 0.f : sum*b[head + (t0 + t)*a.H];
            float y = 0;
            d = 1;
            for (int u = t; u >= j; --u) { y += (d*QK[t*B + u])*x[u]; d *= gain[u]; }
            out[B*B + t*B + j] = y*scale;
        }
        float all = 1;
        for (int t = B - 1; t >= 0; --t) { out[t*B + j] = x[t]*all; all *= gain[t]; }
    }
}
// R rows of one head's state, from the state buffer and back into it.
kernel void kernel_mp_delta_apply(constant mp_delta_args & a [[buffer(0)]], device float * q [[buffer(1)]], device float * k [[buffer(2)]],
        device const float * v [[buffer(3)]], device const float * g [[buffer(4)]], device float * state [[buffer(6)]], device float * pre [[buffer(7)]],
        device float * dst [[buffer(8)]], threadgroup float * X [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr int D = 128, B = MP_DELTA_B, R = @R@, S = @S@;
    using namespace mpp::tensor_ops;
    threadgroup float * local = X + R*B;    // X holds [R][B], then the update as [B][R]
    const uint head = tg.y, row = tg.x*R;
    state += (head*D + row)*D;
    q += (head%a.KH)*D; k += (head%a.KH)*D; v += head*D + row; dst += head*D + row;
    pre += ulong(head)*(a.T/B)*2*B*B;
    const float scale = 1.0f/sqrt((float)D);
    matmul2d<matmul2d_descriptor(B, R, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> look;
    matmul2d<matmul2d_descriptor(R, D, B, true, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> put;
    auto tX = tensor(X, dextents<int, 2>(B, R)), tZ = tensor(X, dextents<int, 2>(R, B)), tL = tensor(local, dextents<int, 2>(D, R));
    auto shape = tensor(k, dextents<int, 2>(D, B), array<int, 2>({1, a.nk}));
    auto A = put.get_destination_cooperative_tensor<decltype(tZ), decltype(shape), float>();
    FOR_UNROLL (ushort i = 0; i < A.get_capacity(); ++i) if (A.is_valid_element(i)) { auto p = A.get_multidimensional_index(i); A[i] = state[p[1]*D + p[0]]; }
    A.store(tL);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t0 = 0; t0 < a.T; t0 += B, pre += 2*B*B) {
        auto tk = tensor(k + ulong(t0)*a.nk, dextents<int, 2>(D, B), array<int, 2>({1, a.nk}));
        auto tq = tensor(q + ulong(t0)*a.nq, dextents<int, 2>(D, B), array<int, 2>({1, a.nq}));
        auto tU = tensor(pre, dextents<int, 2>(B, B)), tM = tensor(pre + B*B, dextents<int, 2>(B, B));
        float gain[B], all = 1;
        FOR_UNROLL (int t = 0; t < B; ++t) { all *= exp(g[head + (t0 + t)*a.H]); gain[t] = all; }
        auto p = look.get_destination_cooperative_tensor<decltype(tk), decltype(tL), float>();
        auto y = look.get_destination_cooperative_tensor<decltype(tk), decltype(tL), float>();
        FOR_UNROLL (ushort i = 0; i < p.get_capacity(); ++i) if (p.is_valid_element(i)) { p[i] = 0; y[i] = 0; }
        look.run(tk, tL, p);
        look.run(tq, tL, y);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (ushort i = 0; i < p.get_capacity(); ++i) if (p.is_valid_element(i)) {
            auto at = p.get_multidimensional_index(i);
            X[at[0]*B + at[1]] = v[ulong(t0 + at[1])*a.nv + at[0]] - p[i]*gain[at[1]];
            y[i] *= gain[at[1]]*scale;
            p[i] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        look.run(tM, tX, y);
        look.run(tU, tX, p);
        y.store(tensor(dst + ulong(t0)*a.H*D, dextents<int, 2>(R, B), array<int, 2>({1, a.H*D})));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p.store(tZ);
        FOR_UNROLL (ushort i = 0; i < A.get_capacity(); ++i) if (A.is_valid_element(i)) A[i] *= all;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        put.run(tZ, tk, A);
        A.store(tL);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    A.store(tensor(state, dextents<int, 2>(D, R)));
}
"""

DELTA_RULE = r"""
// One sequence, 128 x 128 states, one decay per head, and a whole number of blocks.
static size_t mp_delta_bytes(const ggml_tensor * op) {
    if (op->op != GGML_OP_GATED_DELTA_NET || op->view_src) return 0;
    const auto * q = op->src[0], * k = op->src[1], * v = op->src[2], * g = op->src[3];
    if (!op->src[6] || ggml_get_op_params_i32(op, 0) != 1 || ggml_get_op_params_i32(op, 2) != 0 || v->ne[0] != 128 || v->ne[3] != 1 ||
        g->ne[0] != 1 || v->ne[2] < 256 || v->ne[2] % @B@ || v->ne[2] > 65536 || q->ne[1] != k->ne[1] || v->ne[1] % q->ne[1]) return 0;
    for (const auto * t : {q, k, v})
        if (t->ne[0] != 128 || t->ne[2] != v->ne[2] || t->nb[0] != 4 || t->nb[1] != 512 || t->nb[2] % 16 || t->nb[2]/4 > INT32_MAX) return 0;
    return v->ne[1]*v->ne[2]*2*@B@*sizeof(float);
}
"""

DELTA_LAUNCH = r"""
    // Optional block kernel. The ordinary pipeline replays pending tokens and writes the state it reaches.
    if (const size_t bytes = mp_delta_bytes(op); bytes && ggml_metal_device_get_props(ctx->dev)->has_tensor &&
        uintptr_t(op->src[0]->data) % 16 == 0 && uintptr_t(op->src[1]->data) % 16 == 0) {
        auto get = [&](const char * name) {
            auto p = ggml_metal_library_get_pipeline(lib, name);
            return p.pipeline ? p : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        };
        ggml_metal_buffer_id scratch = { ggml_mp_scratch(ggml_metal_device_get_obj(ctx->dev), bytes), 0 };
        auto plan = get("kernel_mp_delta_plan"), apply = get("kernel_mp_delta_apply");
        if (scratch.metal && plan.pipeline && apply.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(apply) >= 32*@S@) {
            auto state = bid_out;
            if (n_fuse == 1) state.offs += size_t(ne22)*ne21*ne20*sizeof(float);
            auto before = args;
            before.ne22 = 0;
            before.nb_out = size_t(ne20)*ne20;
            ggml_metal_encoder_set_bytes (enc, &before, sizeof(before), 0);
            ggml_metal_encoder_set_buffer(enc, state, 8);
            ggml_metal_encoder_dispatch_threadgroups(enc, ne20/(pipeline.nsg*4), ne21, 1, 32, pipeline.nsg, 1);
            int dims[6] = {ne22, ne21, ne11, int(nb02/4), int(nb12/4), int(nb22/4)};
            ggml_metal_encoder_set_bytes (enc, dims, sizeof(dims), 0);
            ggml_metal_encoder_set_buffer(enc, state, 6);
            ggml_metal_encoder_set_buffer(enc, scratch, 7);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 8);
            ggml_metal_encoder_set_pipeline(enc, plan);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, 2*@B@*@B@*4, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, ne22/@B@, ne21, 1, 32, 1, 1);
            ggml_metal_encoder_memory_barrier(enc);
            ggml_metal_encoder_set_pipeline(enc, apply);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, @R@*(@B@ + 128)*4, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, 128/@R@, ne21, 1, 32*@S@, 1, 1);
            @TRACE@
            return n_fuse;
        }
    }
"""

INDEX_SHADER = r"""
struct mp_index_args { int keys, tokens, heads; };
kernel void kernel_mp_index_half(device const float4 * k [[buffer(1)]], device half4 * out [[buffer(2)]], uint i [[thread_position_in_grid]]) { out[i] = half4(k[i]); }
kernel void kernel_mp_index_scores(constant mp_index_args & a [[buffer(0)]], device half * q [[buffer(1)]], device half * k [[buffer(2)]],
        device const float * w [[buffer(3)]], device const half * mask [[buffer(4)]], device float * dst [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr int D = 128, T = @IT@, P = @IP@;
    using namespace mpp::tensor_ops;
    const int key0 = tg.x*P, t0 = tg.y*T, keys = min(P, a.keys - key0), tokens = min(T, a.tokens - t0);
    matmul2d<matmul2d_descriptor(T, P, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<@IS@>> op;
    auto tk = tensor(k + key0*D, dextents<int, 2>(D, keys));
    q += ulong(t0)*a.heads*D;
    auto shape = tensor(q, dextents<int, 2>(D, tokens), array<int, 2>({1, a.heads*D}));
    auto dots = op.get_destination_cooperative_tensor<decltype(shape), decltype(tk), float>();
    auto sum = op.get_destination_cooperative_tensor<decltype(shape), decltype(tk), float>();
    FOR_UNROLL (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] = 0;
    for (int h = 0; h < a.heads; ++h) {
        auto tq = tensor(q + h*D, dextents<int, 2>(D, tokens), array<int, 2>({1, a.heads*D}));
        op.run(tq, tk, dots);
        FOR_UNROLL (ushort i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
            auto p = dots.get_multidimensional_index(i);
            if (int(p[1]) < tokens) sum[i] += max(dots[i], 0.f)*w[ulong(t0 + p[1])*a.heads + h];
        }
    }
    FOR_UNROLL (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) {
        auto p = sum.get_multidimensional_index(i);
        if (int(p[0]) < keys && int(p[1]) < tokens) { const ulong at = ulong(t0 + p[1])*a.keys + key0 + p[0]; dst[at] = sum[i] + float(mask[at]); }
    }
}
"""

INDEX_RULE = r"""
static size_t mp_index_bytes(const ggml_tensor * op) {
    if (op->op != GGML_OP_LIGHTNING_INDEXER || op->view_src) return 0;
    const auto * q = op->src[0], * k = op->src[1], * w = op->src[2], * m = op->src[3];
    if (q->ne[0] != 128 || q->ne[1] > 64 || q->ne[2] < 256 || q->ne[3] != 1 || k->ne[2] < 256 || k->ne[2] > 1 << 20 || k->type != GGML_TYPE_F32 ||
        m->ne[3] != 1 || !ggml_is_contiguous(op)) return 0;
    for (const auto * t : {q, k, w, m}) if (!ggml_is_contiguous(t)) return 0;
    return (k->ne[2] + q->ne[1]*q->ne[2])*128*sizeof(ggml_fp16_t);
}
"""

INDEX_LAUNCH = r"""
    if (const size_t bytes = mp_index_bytes(op); bytes && ggml_metal_device_get_props(ctx->dev)->has_tensor &&
        uintptr_t(q->data) % 16 == 0 && uintptr_t(k->data) % 16 == 0) {
        auto get = [&](const char * name) {
            auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
            return p.pipeline ? p : ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
        };
        ggml_metal_buffer_id scratch = { ggml_mp_scratch(ggml_metal_device_get_obj(ctx->dev), bytes), 0 };
        auto keys = get("kernel_mp_index_half"), scores = get("kernel_mp_index_scores");
        if (scratch.metal && keys.pipeline && scores.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(scores) >= 32*@IS@) {
            auto wide = scratch;
            wide.offs += k->ne[2]*256;
            int dims[3] = {int(k->ne[2]), int(q->ne[2]), int(q->ne[1])};
            ggml_metal_encoder_set_pipeline(enc, keys);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k), 1);
            ggml_metal_encoder_set_buffer(enc, scratch, 2);
            ggml_metal_encoder_dispatch_threadgroups(enc, dims[0], 1, 1, 32, 1, 1);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(q), 1);
            ggml_metal_encoder_set_buffer(enc, wide, 2);
            ggml_metal_encoder_dispatch_threadgroups(enc, dims[1]*dims[2], 1, 1, 32, 1, 1);
            ggml_metal_encoder_memory_barrier(enc);
            ggml_metal_encoder_set_pipeline(enc, scores);
            ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
            ggml_metal_encoder_set_buffer(enc, wide, 1);
            ggml_metal_encoder_set_buffer(enc, scratch, 2);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w), 3);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(m), 4);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 5);
            ggml_metal_encoder_dispatch_threadgroups(enc, (dims[0] + @IP@ - 1)/@IP@, (dims[1] + @IT@ - 1)/@IT@, 1, 32*@IS@, 1, 1);
            @TRACE@
            return 1;
        }
    }
"""


# ggml lets few operations ask for scratch memory behind their output, and neither of these two. Both run once per
# layer and every layer waits for the one before, so one tracked buffer serves them all. A larger request makes a new
# buffer and keeps the old one, which command buffers in flight may still use.
SCRATCH = r"""
void * ggml_mp_scratch(void * device, size_t bytes) {
    static NSMutableArray<id<MTLBuffer>> * all = nil;
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&lock);
    if (!all) all = [[NSMutableArray alloc] init];
    id<MTLBuffer> buffer = [all lastObject];
    if (!buffer || [buffer length] < bytes || [buffer device] != (id<MTLDevice>) device) {
        buffer = [(id<MTLDevice>) device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (buffer) { [all addObject:buffer]; [buffer release]; }
    }
    pthread_mutex_unlock(&lock);
    return buffer;
}
"""


def apply(src, parts, audit):
    at = "struct ggml_metal {"
    src[CONTEXT] = replace_once(src[CONTEXT], at, "#include <pthread.h>\n" + SCRATCH + at)
    values = {"B": 16, "R": 16, "S": 2, "IT": 64, "IP": 64, "IS": 8}

    def fill(code, trace):
        for key, value in values.items():
            code = code.replace(f"@{key}@", str(value))
        return code.replace("@TRACE@", trace if audit else "")

    for part, shader, rule, launch, mark, trace in (
        ("blockDelta", DELTA_SHADER, DELTA_RULE, DELTA_LAUNCH,
         "    const int nsg = pipeline.nsg;\n\n    const int rows = ne20 == 128",
         r'std::fprintf(stderr, "MPTRACE DELTA %d %d %d\n", ne22, ne21, n_fuse);'),
        ("indexTensor", INDEX_SHADER, INDEX_RULE, INDEX_LAUNCH,
         "    ggml_metal_kargs_lightning_indexer args = {",
         r'std::fprintf(stderr, "MPTRACE INDEX %d %d %d\n", dims[0], dims[1], dims[2]);'),
    ):
        if part not in parts:
            continue
        src[MATMUL] += "\n#ifdef GGML_METAL_HAS_TENSOR" + fill(shader, "") + "#endif\n"
        src[HOST] = replace_once(src[HOST], mark, fill(launch, trace) + "\n" + mark)
        at = "static ggml_metal_buffer_id ggml_metal_get_buffer_id(const ggml_tensor * t) {"
        if "ggml_mp_scratch(void" not in src[HOST]:
            src[HOST] = replace_once(src[HOST], at, 'extern "C" void * ggml_mp_scratch(void * device, size_t bytes);\n' + at)
        src[HOST] = replace_once(src[HOST], at, fill(rule, "") + at)
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit, name = mode.endswith("Audit"), mode.removesuffix("Audit")
    if name == "blocksExact":
        src = stage.patch_sources(raw, "promptExact" + ("Audit" if audit else ""))
    else:
        src = exact.parent.patch_sources({f: raw[f] for f in exact.parent.HASHES}, "exactStackAudit" if audit else "exactStack")
        src[BUFFER] = raw[BUFFER]
    return apply(src, PARTS if name.startswith("blocks") else (name,), audit)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

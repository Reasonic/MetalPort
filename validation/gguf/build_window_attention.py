"""Optional prompt attention on the matrix hardware, for sparse masks.

NOT bit-exact. Keys, values and rounded queries match the reference, but sums run in
another order and probabilities round to half, as in the stock dense tensor kernel.
Never compare these builds with score hashes or mix their timings with exact results.

Neighbouring queries select many of the same cache rows. Four queries and the eight heads
that share keys form one matrix, multiplied by the union of the rows they selected. A mask
keeps each query to its own rows. Other shapes and devices keep the reference kernel.
Windows of 2 and 8 queries were slower overall on the M5 Max; the audit builds still take
MP_ATTN_WINDOW to retest that elsewhere.

windowAttention builds on exactStack, windowInt8 on int8Stored.
"""
from . import build_exact_stack, build_int8_prompt
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

BASES = {"windowAttention": (build_exact_stack, "exactStack"), "windowInt8": (build_int8_prompt, "int8Stored")}
MODES = tuple(BASES) + tuple(m + "Audit" for m in BASES)
HASHES = {**build_exact_stack.HASHES, **build_int8_prompt.HASHES}

SHADER = r"""
// Optional sparse attention for windows of neighbouring queries.
struct mp_window_args {
    int keys, queries, heads, kvheads, window, stride;   // stride: list entries per window
    int row, kvhead, mask;                               // distances in half values
    float scale;
    ulong nb01, nb02;
};
constant int MP_WINDOW_D = 256; // head size
constant int MP_WINDOW_G = 8;   // heads that share keys
constant int MP_WINDOW_C = 32;  // keys per tile
constant int MP_WINDOW_S = 8;   // SIMD groups per threadgroup

// Scale the queries once and order them as [kv head][query][head][D].
kernel void kernel_mp_window_queries(constant mp_window_args & a [[buffer(0)]], device const char * q [[buffer(1)]],
        device half4 * out [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
    device const float4 * row = (device const float4 *)(q + at.y*a.nb02 + at.z*a.nb01);
    const uint slot = (at.y/MP_WINDOW_G*a.queries + at.z)*MP_WINDOW_G + at.y%MP_WINDOW_G;
    out[slot*(MP_WINDOW_D/4) + at.x] = half4(row[at.x]*a.scale);
}

// List every cache row that some query in the window selected, in order.
kernel void kernel_mp_window_rows(constant mp_window_args & a [[buffer(0)]], device const ushort * mask [[buffer(1)]],
        device int * list [[buffer(2)]], uint w [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device int * out = list + w*a.stride;
    int count = 0;
    for (int at = 0; at < a.keys; at += 128) {
        bool4 any = false;
        const int col = at + 4*lane;
        for (int n = 0; n < a.window; ++n) {
            device const ushort * bits = mask + ulong(w*a.window + n)*a.mask + col;
            for (int j = 0; j < 4; ++j) if (col + j < a.keys) any[j] |= (bits[j] & 0x7c00) != 0x7c00;
        }
        const int4 on = int4(any);
        const int mine = on.x + on.y + on.z + on.w;
        int pos = count + simd_prefix_exclusive_sum(mine);
        for (int j = 0; j < 4; ++j) if (any[j]) { if (pos < a.stride) out[pos] = col + j; ++pos; }
        count += simd_sum(mine);
    }
    // Fill the last tile, then mark the start of the next one: readers stop at a tile that begins with -1.
    const int end = min((count + MP_WINDOW_C - 1)/MP_WINDOW_C*MP_WINDOW_C + 1, a.stride);
    for (int i = count + lane; i < end; i += 32) out[i] = -1;
}

template<int W>
kernel void kernel_mp_window_attention(constant mp_window_args & a [[buffer(0)]], device half * q [[buffer(1)]],
        device const half * k [[buffer(2)]], device const half * v [[buffer(3)]], device const half * mask [[buffer(4)]],
        device const int * list [[buffer(5)]], device float * dst [[buffer(6)]], threadgroup float * scores [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort me [[thread_index_in_threadgroup]]) {
    constexpr int D = MP_WINDOW_D, G = MP_WINDOW_G, C = MP_WINDOW_C, NSG = MP_WINDOW_S, R = W*G, NR = R/NSG;
    // scores: [R, C], filled only when a maximum has to move
    threadgroup float * top = scores + R*C;                          // [R] running maximum
    threadgroup float * gain = top + R;                              // [R] rescale of earlier sums
    threadgroup int * moved = (threadgroup int *)(gain + R);         // tile whose maximum moved
    threadgroup half * bias = (threadgroup half *)(moved + 4);       // [W, C] mask of this tile
    threadgroup half * probs = bias + W*C;                           // [R, C]
    threadgroup half * rows = probs + R*C;                           // [C, D] gathered keys, then values
    const int first = tg.x*W;
    q += (tg.y*a.queries + first)*G*D;
    k += tg.y*a.kvhead;
    v += tg.y*a.kvhead;
    list += tg.x*a.stride;
    auto tq = tensor(q, dextents<int, 2>(D, R));
    auto tp = tensor(probs, dextents<int, 2>(C, R));
    auto tr = tensor(rows, dextents<int, 2>(D, C));
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    matmul2d<matmul2d_descriptor(R, C, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<NSG>> score;
    matmul2d<matmul2d_descriptor(R, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<NSG>> blend;
    auto dots = score.template get_destination_cooperative_tensor<decltype(tq), decltype(tr), float>();
    auto sum = blend.template get_destination_cooperative_tensor<decltype(tp), decltype(tr), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] = 0;
    float total[NR];
    for (int j = 0; j < NR; ++j) total[j] = 0;
    for (int i = me; i < R; i += NSG*32) top[i] = -FLT_MAX/2;
    if (me == 0) moved[0] = -1;
    const auto live = [](half b) { return (as_type<ushort>(b) & 0x7c00) != 0x7c00; };
    const auto gather = [&](device const half * from, int at) {
        for (int i = me; i < C*D/4; i += NSG*32) {
            const int row = list[at + i/(D/4)];
            ((threadgroup half4 *)rows)[i] = row < 0 ? half4(0) : ((device const half4 *)(from + ulong(row)*a.row))[i%(D/4)];
        }
    };
    for (int at = 0; at < a.stride && list[at] >= 0; at += C) {
        gather(k, at);
        for (int i = me; i < W*C; i += NSG*32) {
            const int row = list[at + i%C];
            bias[i] = row < 0 ? -HUGE_VALH : mask[ulong(first + i/C)*a.mask + row];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        score.run(tq, tr, dots);
        // Each lane turns the scores it holds into weights against the last known maximum.
        bool over = false;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
            auto p = dots.get_multidimensional_index(i);
            const half b = bias[p[1]/G*C + p[0]];
            const float x = dots[i] + float(b) - top[p[1]];
            over |= live(b) && x > 8;
            probs[p[1]*C + p[0]] = live(b) ? half(exp(min(x, 8.f))) : 0.h;
        }
        if (over) moved[0] = at;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (moved[0] == at) {
            // Rare: some maximum grew by more than 8. Move it, redo this tile and rescale the sums.
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < dots.get_capacity(); ++i) if (dots.is_valid_element(i)) {
                auto p = dots.get_multidimensional_index(i);
                const half b = bias[p[1]/G*C + p[0]];
                scores[p[1]*C + p[0]] = live(b) ? dots[i] + float(b) : -FLT_MAX;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = 0; j < NR; ++j) {
                const int r = j*NSG + sg;
                const float x = scores[r*C + lane], m = simd_max(x), old = simd_broadcast_first(top[r]);
                const float next = m > old + 8 ? m : old, g = next == old ? 1.f : exp(old - next);
                total[j] *= g;
                probs[r*C + lane] = x == -FLT_MAX ? 0.h : half(exp(x - next));
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0) { top[r] = next; gain[r] = g; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] *= gain[sum.get_multidimensional_index(i)[1]];
        }
        gather(v, at);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        blend.run(tp, tr, sum);
        for (int j = 0; j < NR; ++j) total[j] += simd_sum(float(probs[(j*NSG + sg)*C + lane]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int j = 0; j < NR; ++j) if (lane == 0) gain[j*NSG + sg] = total[j] == 0 ? 0 : 1/total[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) {
        auto p = sum.get_multidimensional_index(i);
        dst[(ulong(first + p[1]/G)*a.heads + tg.y*G + p[1]%G)*D + p[0]] = sum[i]*gain[p[1]];
    }
}
typedef decltype(kernel_mp_window_attention<4>) mp_window_attention_t;
template [[host_name("kernel_mp_window_attention_2")]] kernel mp_window_attention_t kernel_mp_window_attention<2>;
template [[host_name("kernel_mp_window_attention_4")]] kernel mp_window_attention_t kernel_mp_window_attention<4>;
template [[host_name("kernel_mp_window_attention_8")]] kernel mp_window_attention_t kernel_mp_window_attention<8>;
"""

HELPERS = r"""
// Shapes that the window kernels accept. The caller has already chosen the sparse path.
static bool mp_window_fits(const ggml_tensor * op) {
    const auto * q = op->src[0], * k = op->src[1], * v = op->src[2], * m = op->src[3];
    return q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && m && m->type == GGML_TYPE_F16 &&
        !op->src[4] && !op->src[5] && !op->src[6] && !op->src[7] && !op->src[8] && q->ne[0] == 256 && k->ne[0] == 256 && v->ne[0] == 256 &&
        q->ne[1] >= 256 && q->ne[1] % 8 == 0 && q->ne[3] == 1 && k->ne[3] == 1 && q->ne[2] == 8*k->ne[2] && v->ne[2] == k->ne[2] &&
        m->ne[0] == k->ne[1] && m->ne[1] == q->ne[1] && m->ne[2] == 1 && m->ne[3] == 1 &&
        k->nb[0] == 2 && v->nb[0] == 2 && q->nb[0] == 4 && k->nb[1] == v->nb[1] && k->nb[2] == v->nb[2] &&
        k->nb[1] % 8 == 0 && k->nb[2] % 8 == 0 && m->nb[1] % 8 == 0 && k->nb[1] < INT32_MAX && k->nb[2] < INT32_MAX &&
        k->ne[1] < 1 << 24 && ggml_is_contiguous(op);
}
static size_t mp_window_queries(const ggml_tensor * op) { // scratch for rounded queries, after the lists
    return mp_window_fits(op) ? size_t(op->src[0]->ne[1]*op->src[0]->ne[2])*256*sizeof(ggml_fp16_t) : 0;
}
"""

ENCODE = r"""
static bool mp_window_encode(ggml_metal_op_t ctx, const ggml_tensor * op, ggml_metal_buffer_id lists, size_t list_bytes,
                             int padded, float scale) {
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    if (!props->has_tensor || !mp_window_fits(op)) return false;
    float max_bias, softcap;
    memcpy(&max_bias, ((const int32_t *) op->op_params) + 1, sizeof(float));
    memcpy(&softcap,  ((const int32_t *) op->op_params) + 2, sizeof(float));
    if (max_bias > 0 || softcap != 0) return false;
    const auto * q = op->src[0], * k = op->src[1], * m = op->src[3];
    int window = 4; // wider windows read fewer rows but multiply more masked ones
    @TUNE@
    auto get = [&](const std::string & name) {
        auto p = ggml_metal_library_get_pipeline(ctx->lib, name.c_str());
        return p.pipeline ? p : ggml_metal_library_compile_pipeline(ctx->lib, name.c_str(), name.c_str(), nullptr);
    };
    auto load = get("kernel_mp_window_queries"), pick = get("kernel_mp_window_rows");
    auto main = get("kernel_mp_window_attention_" + std::to_string(window));
    const int rows = 8*window;
    const size_t memory = GGML_PAD(size_t(rows)*32*6 + rows*8 + 16 + window*32*2 + 32*256*2, 16);
    if (!load.pipeline || !pick.pipeline || !main.pipeline || memory > props->max_theadgroup_memory_size ||
        ggml_metal_pipeline_max_theads_per_threadgroup(main) < 256) return false;
    struct { int keys, queries, heads, kvheads, window, stride, row, kvhead, mask; float scale; uint64_t nb01, nb02; } args = {
        int(k->ne[1]), int(q->ne[1]), int(q->ne[2]), int(k->ne[2]), window,
        int(std::min<int64_t>(GGML_PAD(k->ne[1], 32), int64_t(window)*padded)),
        int(k->nb[1]/2), int(k->nb[2]/2), int(m->nb[1]/2), scale, q->nb[1], q->nb[2] };
    auto halves = lists;
    halves.offs += list_bytes;
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, load);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(q), 1);
    ggml_metal_encoder_set_buffer(enc, halves, 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, 1, args.heads/8, args.queries, 64, 8, 1);
    ggml_metal_encoder_set_pipeline(enc, pick);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(m), 1);
    ggml_metal_encoder_set_buffer(enc, lists, 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, args.queries/window, 1, 1, 32, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, main);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, halves, 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(m), 4);
    ggml_metal_encoder_set_buffer(enc, lists, 5);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 6);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, memory, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, args.queries/window, args.kvheads, 1, 256, 1, 1);
    @TRACE@
    return true;
}

"""
TUNE = r"""if (const char * w = std::getenv("MP_ATTN_WINDOW")) window = atoi(w);"""
TRACE = r"""std::fprintf(stderr, "MPTRACE WINDOW %d %d %d\n", args.keys, args.queries, window);"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = mode.endswith("Audit")
    module, base = BASES[mode.removesuffix("Audit")]
    src = module.patch_sources({f: raw[f] for f in module.HASHES}, base)
    src[MATMUL] += "\n#ifdef GGML_METAL_HAS_TENSOR" + SHADER + "#endif\n"
    host = src[HOST]
    mark = "// size of the sparse index lists: one list of KV indices per mask row,"
    host = replace_once(host, mark, HELPERS + mark)
    mark = "    return GGML_PAD(sizeof(int32_t)*(size_t) n_kv_max_padded*ne31*ne32*ne33, 16);"
    host = replace_once(host, mark, mark.replace(", 16);", ", 16) + mp_window_queries(op);"))
    encode = ENCODE.replace("@TUNE@", TUNE if audit else "").replace("@TRACE@", TRACE if audit else "")
    mark = "int ggml_metal_op_flash_attn_ext(ggml_metal_op_t ctx, int idx) {"
    host = replace_once(host, mark, encode + mark)
    mark = "        if (use_sparse) {\n            assert(ggml_metal_op_flash_attn_ext_extra_idx(op) != 0);"
    src[HOST] = replace_once(host, mark, """        if (use_sparse && nqptg == 8 && mp_window_encode(ctx, op, bid_idx,
                ggml_metal_op_flash_attn_ext_extra_idx(op) - mp_window_queries(op), n_kv_max_padded, scale)) return 1;

""" + mark)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

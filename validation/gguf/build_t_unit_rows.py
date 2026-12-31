"""unitRows: checks of 2 to 16 drafted tokens for Q4_K on the matrix unit of M5, fed from registers. NOT bit-exact, fast mode only.

Each weight is unpacked once, into registers, and multiplied with up to 16 rows of inputs there. See M5_MAX_FINAL.md, "What the chip can do".
Earlier kernels for Muse on this chip let the matrix unit read the packed codes from memory (build_t_muse_checks) or unpacked them in
threadgroup memory (build_t_muse_few), and were no faster than stock at 8 rows.
Two codes at a time become FP16 numbers by moving bits, as in build_t_m4_checks. Scale and minimum follow in one multiply-add.
For files in which all groups of a block share scale and minimum, such as the published Muse file.
usage: python -m validation.gguf.build_t_unit_rows FILE.metal    all variants as one shader text for t_unit_rows.mm
"""
import sys
from pathlib import Path

from . import build_t_compact as compact, build_t_muse as muse, build_t_muse_apart as apart
from .build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_t_compact import BACKEND
from .build_t_m2_prompt import BUFFER, CONTEXT
from .build_t_muse_flat import flat
from .build_t_muse_rows import DEVICE

# WEIGHTS reads the stock blocks of 144 bytes (0) or the order of build_t_compact (1).
KERNELS = r"""
#ifdef GGML_METAL_HAS_TENSOR
struct mp_unit_args { int K, M, N, unused; };
template<short LAYOUT>
struct mp_unit_row {
    device const uchar * codes; device const half2 * pairs; ushort slot;
    void at(device const uchar * w, int K, int row) {
        if (LAYOUT == 2) { codes = w + ulong(row/32)*(K/256*4224); slot = row%32; return; }
        w += ulong(row)*(K/256*(LAYOUT ? 132 : 144));
        codes = LAYOUT ? w : w + 16;
        pairs = (device const half2 *)(w + K/2);
    }
    uint four(int g, ushort j) const {
        if (LAYOUT == 2) return *(device const uint *)(codes + g/4*4224 + g%4*1024 + slot*32 + j);
        return *(device const uint *)(codes + (LAYOUT ? 32*g : g/4*144 + g%4*32) + j); }
    float2 scale(int g) const {
        if (LAYOUT == 2) return float2(((device const half2 *)(codes + g/4*4224 + 4096))[slot]);
        if (LAYOUT) return float2(pairs[g/4]);
        device const uchar * head = codes + g/4*144 - 16;       // two FP16 factors, then the 6-bit scales and minimums
        return float2(*(device const half2 *) head)*float2(head[4] & 63, head[8] & 63);
    }
};

// The inputs in 16 bits, one threadgroup of 256 for a token. A power of two for each token keeps very large values in range.
kernel void kernel_mp_unit_inputs(constant mp_unit_args & a [[buffer(0)]], device const float * x [[buffer(1)]], device half * out [[buffer(2)]], device float * steps [[buffer(3)]],
        threadgroup float * tops [[threadgroup(0)]], uint n [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    x += ulong(n)*a.K; out += ulong(n)*a.K;
    float top = 0;
    for (int i = id; i < a.K; i += 256) top = max(top, abs(x[i]));
    top = simd_max(top);
    if (lane == 0) tops[sg] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (ushort i = 0; i < 8; ++i) top = max(top, tops[i]);
    const float step = top > 1024 ? exp2(ceil(log2(top)) - 10) : 1, scale = 1/step;
    for (int i = id; i < a.K; i += 256) out[i] = half(x[i]*scale);
    if (id == 0) steps[n] = step;
}

// The same with the work of the operations before the product, so that these need no pass of their own. FROM:
// 1 SwiGLU of x and y. 2 x times y. 3 RMS norm of x times w1. 4 RMS norm of x times w1, plus y, kept in sum, then its RMS norm times w2.
struct mp_unit_from { int K, M, N, unused; float first, second; };
template<short FROM>
kernel void kernel_mp_unit_gather(constant mp_unit_from & a [[buffer(0)]], device const float * x [[buffer(1)]], device const float * y [[buffer(2)]], device const float * w1 [[buffer(3)]],
        device const float * w2 [[buffer(4)]], device float * sum [[buffer(5)]], device half * out [[buffer(6)]], device float * steps [[buffer(7)]],
        threadgroup float2 * parts [[threadgroup(0)]], uint n [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    x += ulong(n)*a.K; y += ulong(n)*a.K; sum += ulong(n)*a.K; out += ulong(n)*a.K;
    // The sum of squares of all threads, and the largest value.
    const auto all = [&](float squares, float top) {
        const float2 mine(simd_sum(squares), simd_max(top));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) parts[sg] = mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 v = 0;
        FOR_UNROLL (ushort i = 0; i < 8; ++i) v = float2(v.x + parts[i].x, max(v.y, parts[i].y));
        return v;
    };
    float norm = 1, top = 0;
    if (FROM >= 3) {
        float squares = 0;
        for (int i = id; i < a.K; i += 256) { squares += x[i]*x[i]; if (FROM == 3) top = max(top, abs(x[i]*w1[i])); }
        const float2 v = all(squares, top);
        norm = 1/sqrt(v.x/a.K + a.first); top = v.y*norm;
    }
    if (FROM == 4) {
        float squares = 0; top = 0;
        for (int i = id; i < a.K; i += 256) { const float t = y[i] + x[i]*norm*w1[i]; sum[i] = t; squares += t*t; top = max(top, abs(t*w2[i])); }
        const float2 v = all(squares, top);
        norm = 1/sqrt(v.x/a.K + a.second); top = v.y*norm;
    }
    const auto value = [&](int i) { return FROM == 1 ? x[i]/(1 + exp(-x[i]))*y[i] : FROM == 2 ? x[i]*y[i] : FROM == 3 ? x[i]*norm*w1[i] : sum[i]*norm*w2[i]; };
    if (FROM < 3) { for (int i = id; i < a.K; i += 256) top = max(top, abs(value(i))); top = all(0, top).y; }
    const float step = top > 1024 ? exp2(ceil(log2(top)) - 10) : 1, scale = 1/step;
    for (int i = id; i < a.K; i += 256) out[i] = half(value(i)*scale);
    if (id == 0) steps[n] = step;
}
template [[host_name("kernel_mp_unit_gather_1")]] kernel decltype(kernel_mp_unit_gather<1>) kernel_mp_unit_gather<1>;
template [[host_name("kernel_mp_unit_gather_2")]] kernel decltype(kernel_mp_unit_gather<1>) kernel_mp_unit_gather<2>;
template [[host_name("kernel_mp_unit_gather_3")]] kernel decltype(kernel_mp_unit_gather<1>) kernel_mp_unit_gather<3>;
template [[host_name("kernel_mp_unit_gather_4")]] kernel decltype(kernel_mp_unit_gather<1>) kernel_mp_unit_gather<4>;

// SG SIMD groups in a threadgroup, each with TILES times 32 rows of weights. T: the type of the inputs.
// SPLIT: the groups work on the same rows, group sg on columns 64*sg, 64*(sg + SG) and so on, and their sums are added at the end.
// Otherwise each has rows of its own and all read the same inputs at about the same time.
template<short SG, short LAYOUT, short TILES, bool SPLIT, typename T>
kernel void kernel_mp_unit_rows(constant mp_unit_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]], device const T * x [[buffer(2)]],
        device float * dst [[buffer(3)]], device const float * steps [[buffer(4)]], threadgroup float * part [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
        ushort id [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr short SLOTS = 8*TILES, OUT = 32*TILES;
    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto l = mm.template get_left_input_cooperative_tensor<half, half, float>();
    auto r0 = mm.template get_right_input_cooperative_tensor<half, half, float>(), r1 = mm.template get_right_input_cooperative_tensor<half, half, float>();
    auto c0 = mm.template get_destination_cooperative_tensor<decltype(l), decltype(r0), float>(), c1 = mm.template get_destination_cooperative_tensor<decltype(l), decltype(r0), float>();
    const int first = SPLIT ? tg*OUT : (tg*SG + sg)*OUT;
    if (first >= a.M) return;
    mp_unit_row<LAYOUT> rows[SLOTS]; ushort step[8]; device const T * in[4]; bool live[4];
    FOR_UNROLL (ushort i = 0; i < SLOTS; ++i) {
        const auto at = r0.get_multidimensional_index(ushort(4*(i%8)));
        step[i%8] = at[0]; rows[i].at(w, a.K, first + i/8*32 + int(at[1]));
    }
    FOR_UNROLL (ushort k = 0; k < 4; ++k) {
        const auto at = l.get_multidimensional_index(ushort(4*k));
        live[k] = int(at[1]) < a.N;
        in[k] = x + ulong(live[k] ? int(at[1]) : 0)*a.K + at[0];
    }
    FOR_UNROLL (ushort i = 0; i < 16; ++i) { c0[i] = 0; c1[i] = 0; }
    for (int g = SPLIT ? sg : 0; g < a.K/64; g += SPLIT ? SG : 1) {
        uint four[SLOTS]; half2 pair[SLOTS];
        FOR_UNROLL (ushort i = 0; i < SLOTS; ++i) {
            four[i] = rows[i].four(g, step[i%8]);
            const float2 s = rows[i].scale(g);
            pair[i] = half2(2*s.x, -16*s.x - s.y);
        }
        FOR_UNROLL (ushort h = 0; h < 2; ++h) {
            FOR_UNROLL (ushort k = 0; k < 4; ++k) {
                const half4 v = live[k] ? half4(*(device const vec<T, 4> *)(in[k] + 64*g + 32*h)) : half4(0);
                l[4*k] = v[0]; l[4*k + 1] = v[1]; l[4*k + 2] = v[2]; l[4*k + 3] = v[3];
            }
            FOR_UNROLL (ushort i = 0; i < SLOTS; ++i) {
                // Codes 0 and 2, then 1 and 3, of one half of the bytes: as FP16 8 + code/2.
                const uint low = h ? four[i] << 2 : four[i] << 6, high = h ? four[i] >> 6 : four[i] >> 2;
                const half2 p = as_type<half2>((low & 0x03c003c0u) | 0x48004800u), q = as_type<half2>((high & 0x03c003c0u) | 0x48004800u);
                const half4 v = fma(half4(p.x, q.x, p.y, q.y), half4(pair[i].x), half4(pair[i].y));
                const ushort e = i%8*4;
                if (i < 8) { r0[e] = v[0]; r0[e + 1] = v[1]; r0[e + 2] = v[2]; r0[e + 3] = v[3]; }
                else       { r1[e] = v[0]; r1[e + 1] = v[1]; r1[e + 2] = v[2]; r1[e + 3] = v[3]; }
            }
            mm.run(l, r0, c0);
            if (TILES == 2) mm.run(l, r1, c1);
        }
    }
    FOR_UNROLL (ushort i = 0; i < 16; ++i) {
        const auto at = c0.get_multidimensional_index(i);
        const int n = at[1], m = at[0];
        if (n >= a.N) continue;
        if (SPLIT) { part[(sg*a.N + n)*OUT + m] = c0[i]; if (TILES == 2) part[(sg*a.N + n)*OUT + 32 + m] = c1[i]; }
        else       { dst[ulong(n)*a.M + first + m] = steps[n]*c0[i]; if (TILES == 2) dst[ulong(n)*a.M + first + 32 + m] = steps[n]*c1[i]; }
    }
    if (!SPLIT) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < a.N*OUT; i += 32*SG) {
        float sum = 0;
        FOR_UNROLL (short s = 0; s < SG; ++s) sum += part[s*a.N*OUT + i];
        dst[ulong(i/OUT)*a.M + first + i%OUT] = sum*steps[i/OUT];
    }
}
@NAMES@

// For the test only: reads the same bytes and does next to nothing with them. What the memory allows.
template<short SG, short LAYOUT>
kernel void kernel_mp_unit_read(constant mp_unit_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]],
        device float * dst [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint all = 0;
    const int bytes = a.K/256*(LAYOUT ? 132 : 144);
    for (int row = sg; row < 32; row += SG) {
        device const packed_uint4 * p = (device const packed_uint4 *)(w + ulong(tg*32 + row)*bytes);
        for (int i = lane; i < bytes/16; i += 32) { const uint4 v = uint4(p[i]); all ^= v.x ^ v.y ^ v.z ^ v.w; }
    }
    dst[tg*32 + lane] = as_type<float>(simd_xor(all) & 0x3fffffffu);
}
typedef decltype(kernel_mp_unit_read<8, 0>) kernel_mp_unit_read_t;
template [[host_name("kernel_mp_unit_read_q4_K_8")]] kernel kernel_mp_unit_read_t kernel_mp_unit_read<8, 0>;
template [[host_name("kernel_mp_unit_read_compact_8")]] kernel kernel_mp_unit_read_t kernel_mp_unit_read<8, 1>;
#endif
"""

# name: SIMD groups, layout, tiles of 32 rows of weights, split by columns, type of the inputs
VARIANTS = {f"{layout}_{kind}_{'columns' if split else 'rows'}_o{32*tiles}_{sg}": (sg, number, tiles, str(split).lower(), kind)
            for number, layout in enumerate(("q4_K", "compact", "tiles")) for kind in ("float", "half") for split in (True, False) for tiles in (1, 2) for sg in (4, 8)}
NAME = 'template [[host_name("kernel_mp_unit_rows_%s")]] kernel decltype(kernel_mp_unit_rows<%s>) kernel_mp_unit_rows<%s>;'
def kernels(variants=VARIANTS):
    return KERNELS.replace("@NAMES@", "\n".join(NAME % (n, *[", ".join(map(str, v))]*2) for n, v in variants.items()))


# What the engine uses: the split by columns with 16-bit inputs was the fastest for every shape of Muse.
USED = {"q4_K": (8, 0, 1, "true", "half"), "tiles": (8, 2, 1, "true", "half")}
FITS = """// Products on the matrix unit, see build_t_unit_rows. Behind the output: the inputs in 16 bits and a factor for each row.
static size_t mp_unit_scratch(const ggml_tensor * op) {
    static const char * on = std::getenv("MP_UNIT_ROWS");
    if (on && !std::strcmp(on, "0")) return 0;
    const auto * w = op->src[0], * x = op->src[1];
    if (op->op != GGML_OP_MUL_MAT || op->view_src || !w || !x || op->src[2] || w->type != GGML_TYPE_Q4_K || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED ||
        ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD || w->ne[0] % 256 || w->ne[0] < 1024 || w->ne[1] % 32 || w->ne[1] < 256 || x->ne[1] > 127) return 0;
    return 256 + GGML_PAD(size_t(2*w->ne[0]*x->ne[1]), 256) + 4*x->ne[1];
}
"""
READY = "    struct mp_unit_kept { const ggml_tensor * x; ggml_metal_buffer_id half, steps; };\n    std::vector<mp_unit_kept> mp_unit_own;     // 16-bit inputs that mp_unit_gather made\n    struct { const ggml_tensor * x = nullptr; int idx = 0; ggml_metal_buffer_id half = {nullptr, 0}, steps = {nullptr, 0}; } mp_unit;     // 16-bit inputs that the last product left\n"
RUN = """// Whether mp_unit_encode takes this product. Weights in tiles only have this kernel for 1 token and for 17 to 127, 16 at a time.
static bool mp_unit_takes(ggml_metal_op_t ctx, const ggml_tensor * op, bool & small) {
    if (!ggml_metal_device_get_props(ctx->dev)->has_tensor || !mp_unit_scratch(op) || ggml_get_src_scale(op, 0)) return false;
    small = mp_tiles_fit(op);
    if (!small && (op->src[1]->ne[1] < 2 || op->src[1]->ne[1] > 16 || !mp_unit_uniform(op->src[0]))) return false;
    for (const char * name : {"kernel_mp_unit_inputs", "kernel_mp_unit_rows_tiles", "kernel_mp_unit_rows_q4_K"}) {
        auto p = mp_late_pipeline(ctx, name);
        if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 256) return false;
    }
    return true;
}
static const ggml_metal_op::mp_unit_kept * mp_unit_find(ggml_metal_op_t ctx, const ggml_tensor * x) {
    auto & all = ctx->mp_unit_own;
    for (size_t i = all.size(); i > 0 && i + 4 > all.size(); --i) if (all[i - 1].x == x) return &all[i - 1];
    return nullptr;
}
static bool mp_unit_encode(ggml_metal_op_t ctx, const ggml_tensor * op, int idx) {
    bool small = false;
    if (!mp_unit_takes(ctx, op, small)) return false;
    const auto * w = op->src[0], * x = op->src[1];
    auto inputs = mp_late_pipeline(ctx, "kernel_mp_unit_inputs"), rows = mp_late_pipeline(ctx, small ? "kernel_mp_unit_rows_tiles" : "kernel_mp_unit_rows_q4_K");
    int args[4] = {int(w->ne[0]), int(w->ne[1]), int(x->ne[1]), 0};
    auto enc = ctx->enc;
    // Gate and up have the same inputs, and so do query, key and value. Only views may lie between two such products, so the memory is still theirs.
    auto ready = ctx->mp_unit;
    bool kept = ready.x == x && ready.half.metal;
    const auto * own = mp_unit_find(ctx, x);
    for (int i = ready.idx + 1; kept && i < idx; ++i) { const auto o = ctx->node(i)->op; kept = o == GGML_OP_NONE || o == GGML_OP_VIEW || o == GGML_OP_RESHAPE || o == GGML_OP_PERMUTE || o == GGML_OP_TRANSPOSE; }
    if (own) { ready.half = own->half; ready.steps = own->steps; }
    else if (!kept) {
        ready.x = x;
        ready.half = ggml_metal_get_buffer_id(op);
        ready.half.offs = GGML_PAD(ready.half.offs + ggml_nbytes(op), 256);
        ready.steps = ready.half;
        ready.steps.offs += GGML_PAD(size_t(2*w->ne[0]*x->ne[1]), 256);
        ggml_metal_encoder_set_pipeline(enc, inputs);
        ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x), 1);
        ggml_metal_encoder_set_buffer(enc, ready.half, 2);
        ggml_metal_encoder_set_buffer(enc, ready.steps, 3);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 32, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, args[2], 1, 1, 32, 8, 1);
        ggml_metal_op_concurrency_reset(ctx);
    }
    ready.idx = idx;
    if (!own) ctx->mp_unit = ready;
    auto at = [](ggml_metal_buffer_id b, size_t bytes) { b.offs += bytes; return b; };
    for (int first = 0; first < x->ne[1]; first += 16) {
        args[2] = std::min(16, int(x->ne[1]) - first);
        ggml_metal_encoder_set_pipeline(enc, rows);
        ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, small ? mp_compact_place(w) : ggml_metal_get_buffer_id(w), 1);
        ggml_metal_encoder_set_buffer(enc, at(ready.half, size_t(2*w->ne[0]*first)), 2);
        ggml_metal_encoder_set_buffer(enc, at(ggml_metal_get_buffer_id(op), size_t(4*w->ne[1]*first)), 3);
        ggml_metal_encoder_set_buffer(enc, at(ready.steps, size_t(4*first)), 4);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 8*32*4*args[2], 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, args[1]/32, 1, 1, 32, 8, 1);
    }
    return true;
}
// Norms, sums and activations whose result only goes into such products: one pass writes their inputs. Returns the number of nodes done, or 0.
// The inputs lie in a buffer of their own with four places in turn. The place of the skipped result can overlap what this pass reads.
static int mp_unit_gather(ggml_metal_op_t ctx, int idx) {
    const auto * first = ctx->node(idx);
    if (!ctx->use_fusion() || !ggml_metal_device_get_props(ctx->dev)->has_tensor || first->type != GGML_TYPE_F32 || first->ne[0] < 1024 || first->ne[0] > 32768 || first->ne[1] > 16 || !ggml_is_matrix(first)) return 0;
    const int64_t K = first->ne[0], N = first->ne[1];
    const auto flat = [&](const ggml_tensor * t, int64_t rows) { return t && t->type == GGML_TYPE_F32 && t->ne[0] == K && ggml_nrows(t) == rows && ggml_is_contiguous(t); };
    const auto node = [&](int i) { return idx + i < ctx->n_nodes() ? ctx->node(idx + i) : nullptr; };
    // RMS_NORM and MUL with a row of weights, from node i on
    const auto norm = [&](int i) {
        const auto * a = node(i), * b = node(i + 1);
        return a && b && a->op == GGML_OP_RMS_NORM && b->op == GGML_OP_MUL && b->src[0] == a && ctx->mp_private(idx + i, 1) && flat(a->src[0], N) && flat(b->src[1], 1) && flat(b, N);
    };
    int kind = 0, count = 1;
    const ggml_tensor * x = first->src[0], * y = first->src[1], * w1 = nullptr, * w2 = nullptr, * sum = nullptr;
    if (first->op == GGML_OP_GLU && ggml_get_glu_op(first) == GGML_GLU_OP_SWIGLU && flat(x, N) && flat(y, N)) kind = 1;
    else if (first->op == GGML_OP_MUL && flat(x, N) && flat(y, N) && N > 1) kind = 2;
    else if (norm(0)) {
        kind = 3; count = 2; w1 = node(1)->src[1];
        const auto * add = node(2);
        if (add && add->op == GGML_OP_ADD && ctx->mp_private(idx + 1, 1) && (add->src[0] == node(1) || add->src[1] == node(1)) && add->src[0] != add->src[1] && flat(add, N) && norm(3) && node(3)->src[0] == add) {
            y = add->src[add->src[0] == node(1) ? 1 : 0];
            if (flat(y, N)) { kind = 4; count = 5; w2 = node(4)->src[1]; sum = add; }
        }
    }
    if (!kind) return 0;
    const auto * last = node(count - 1);
    int uses = 0;
    bool small;
    for (int i = count; i < count + 24 && node(i); ++i) uses += node(i)->op == GGML_OP_MUL_MAT && node(i)->src[1] == last && mp_unit_takes(ctx, node(i), small);
    if (!uses || !ctx->mp_private(idx + count - 1, uses)) return 0;
    auto p = mp_late_pipeline(ctx, ("kernel_mp_unit_gather_" + std::to_string(kind)).c_str());
    if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 256) return 0;
    const size_t place = 2*32768*16 + 256;
    ggml_metal_buffer_id half = {ggml_mp_unit_scratch(ggml_metal_device_get_obj(ctx->dev), 4*place), ctx->mp_unit_own.size()%4*place};
    if (!half.metal) return 0;
    auto steps = half;
    steps.offs += place - 256;
    struct { int K, M, N, unused; float first, second; } args = {int(K), 0, int(N), 0, kind > 2 ? ggml_get_op_params_f32(first, 0) : 0, kind == 4 ? ggml_get_op_params_f32(node(3), 0) : 0};
    auto enc = ctx->enc;
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, p);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    const auto id = [&](const ggml_tensor * t) { return ggml_metal_get_buffer_id(t ? t : x); };
    ggml_metal_encoder_set_buffer(enc, id(x), 1);
    ggml_metal_encoder_set_buffer(enc, id(kind == 3 ? nullptr : y), 2);
    ggml_metal_encoder_set_buffer(enc, id(w1), 3);
    ggml_metal_encoder_set_buffer(enc, id(w2), 4);
    ggml_metal_encoder_set_buffer(enc, sum ? id(sum) : half, 5);
    ggml_metal_encoder_set_buffer(enc, half, 6);
    ggml_metal_encoder_set_buffer(enc, steps, 7);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 64, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, N, 1, 1, 32, 8, 1);
    ggml_metal_op_concurrency_reset(ctx);
    ctx->mp_unit_own.push_back({last, half, steps});
    return count;
}
"""


def smaller(kernel, name):
    """A kernel of build_t_muse_apart for weights in tiles."""
    text = apart.KERNELS
    first = text.index(f"kernel void kernel_mp_apart_{name}(")
    text = text[first:text.index("\n}\n", first) + 3].replace(f"kernel_mp_apart_{name}(", f"kernel_mp_apart_{name}_tiles(", 1)
    for old, new in (("device const block_q4_K * w [[buffer(1)]]", "device const uchar * w [[buffer(1)]]"),
                     ("ushort(rint(float(from.d)*(from.scales[0] & 63)*to_codes))", "ushort(rint(pair.x*to_codes))"),
                     ("float(from.dmin)*(from.scales[4] & 63)*to_codes", "pair.y*to_codes"), *kernel):
        text = replace_once(text, old, new)
    return text


def tile_kernels():
    """The kernels of museApartOnce that read weights, for weights in tiles."""
    row = "    w += ulong(%s/32)*(a.K/256*4224);\n    const uint line32 = (%s)%%32;\n"
    pair = "const float2 pair = float2(((device const half2 *) (w + %s*4224 + 4096))[line32]);\n"
    tile = (("    w += ulong(ra + row)*blocks;\n", row % ("(ra + row)", "ra + row")), ("        device const block_q4_K & from = w[b];\n", "        " + pair % "b"),
            ("        device const uint4 * packed = (device const uint4 *)(from.qs + 64*lane);\n", ""),
            ("packed[v/4][v%4]", "((device const uint *) (w + b*4224 + (2*lane + v/8)*1024 + line32*32))[v%8]"))
    few = (("    w += ulong(m)*(a.K/256);\n", row % ("m", "m")), ("        device const block_q4_K & from = w[p/256];\n", "        " + pair % "p/256"),
           ("from.qs[p%256/2]", "w[p/256*4224 + p%256/64*1024 + line32*32 + p%64/2]"))
    rows = """
kernel void kernel_mp_flat_rows_tiles(constant mp_int8_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]],
        device float * scales [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    w += ulong(row/32)*(a.K/256*4224) + 4096 + row%32*4;
    float top = 1e-30f;
    for (int b = 0; b < a.K/256; ++b) {
        const float2 v = float2(*(device const half2 *) (w + b*4224));
        top = max(top, max(abs(v.y), abs(15*v.x - v.y)));
    }
    scales[row] = top/127;
}
"""
    return "#ifdef GGML_METAL_HAS_TENSOR\n" + rows + smaller(tile, "matmul") + smaller(tile, "matmul_all") + smaller(few, "weights") + "#endif\n"


def prompts(src):
    """museApartOnce for long prompts, for both orders of the weights."""
    src = flat(src)
    src[MATMUL] += apart.KERNELS + tile_kernels()
    code = apart.host_code(apart.COLUMNS["museApartOnce"], False, True, True)
    first, last = code.index("static bool mp_muse_even("), code.index("static bool mp_muse_encode(")
    code = code[:first] + code[last:]
    code = replace_once(code, "!mp_muse_uniform(op->src[0])) return false;\n", "!(mp_tiles_fit(op) || mp_unit_uniform(op->src[0]))) return false;\n    const bool small = mp_tiles_fit(op);\n")
    for name in ('"kernel_mp_flat_rows_1"', '"kernel_mp_apart_weights"'):
        code = replace_once(code, name, "small ? %s : %s" % (name.replace("rows_1", "rows").replace('s"', 's_tiles"'), name))
    code = replace_once(code, 'all ? "kernel_mp_apart_matmul_all" : "kernel_mp_apart_matmul"',
                        'small ? all ? "kernel_mp_apart_matmul_all_tiles" : "kernel_mp_apart_matmul_tiles" : all ? "kernel_mp_apart_matmul_all" : "kernel_mp_apart_matmul"')
    code = replace_once(code, "w = ggml_metal_get_buffer_id(op->src[0]), x =", "w = small ? mp_compact_place(op->src[0]) : ggml_metal_get_buffer_id(op->src[0]), x =")
    host = replace_once(src[HOST], muse.EXTRA_HEAD, code + muse.EXTRA_HEAD)
    host = replace_once(host, muse.EXTRA_BODY, muse.EXTRA_BODY.replace(" : 0;", " : mp_muse_extra(op);"))
    host = replace_once(host, muse.CALL, "    if (mp_muse_encode(ctx, op, idx)) return 1;\n" + muse.CALL)
    src[HOST] = replace_once(host, apart.LATE, apart.READY + apart.LATE)
    own = src[CONTEXT][src[CONTEXT].index(apart.SCRATCH):]
    own = own[:own.index("\n}\n") + 3]
    src[CONTEXT] = replace_once(src[CONTEXT], own, own + own.replace("ggml_mp_scratch", "ggml_mp_muse_scratch") + own.replace("ggml_mp_scratch", "ggml_mp_unit_scratch"))
    return src


def smaller_weights(src):
    """build_t_compact on chips with a matrix unit, in another order: tiles of 32 rows and 256 columns with 4 times 32 bytes for each row, one group of
    64 columns after the other, then the 32 pairs of scale and minimum. A SIMD group reads 1,024 bytes in a row instead of 32 pieces. That took 14% less time."""
    text = replace_once(src[BACKEND], "    const bool on = !props->has_tensor && props->has_simdgroup_mm &&",
                        '    const char * rows = std::getenv("MP_UNIT_ROWS");\n    if (props->has_tensor) return props->use_shared_buffers && props->max_theadgroup_memory_size >= 32768 &&'
                        ' !(rows && !std::strcmp(rows, "0")) && !(off && std::strstr(off, "COMPACT")) ? &type : nullptr;\n    const bool on = !props->has_tensor && props->has_simdgroup_mm &&')
    mark = "bool mp_compact_pack(const ggml_tensor * t, const uint8_t * from, uint8_t * to) {\n"
    text = replace_once(text, mark, """bool mp_compact_tiles(const ggml_tensor * t) { return ggml_metal_device_get_props((ggml_metal_device_t) t->buffer->buft->device->context)->has_tensor; }
// Copies between the 128 bytes of codes of a block and their place in a tile.
void mp_tile_codes(uint8_t * tile, size_t row, uint8_t * codes, bool back) {
    for (int g = 0; g < 4; ++g) {
        uint8_t * a = tile + g*1024 + row%32*32, * b = codes + g*32;
        std::memcpy(back ? b : a, back ? a : b, 32);
    }
}
""" + mark + "    const bool tiles = mp_compact_tiles(t);\n    if (tiles && (t->ne[0] < 1024 || t->ne[1] < 256 || t->ne[1] % 64)) return false;     // no kernel would read it\n")
    old = """                if (!mp_compact_block(a + i*mp_block, (__fp16 *) (b + blocks*128 + 4*i))) { *ok = false; return; }
                std::memcpy(b + i*128, a + i*mp_block + 16, 128);
"""
    text = replace_once(text, old, """                uint8_t * tile = to + (r/32*blocks + i)*32*mp_small;
                if (!mp_compact_block(a + i*mp_block, (__fp16 *) (tiles ? tile + 4096 + r%32*4 : b + blocks*128 + 4*i))) { *ok = false; return; }
                if (tiles) mp_tile_codes(tile, r, const_cast<uint8_t *>(a) + i*mp_block + 16, false);
                else std::memcpy(b + i*128, a + i*mp_block + 16, 128);
""")
    text = replace_once(text, "void mp_compact_unpack(const ggml_tensor * t, const uint8_t * from, uint8_t * to) {\n", "void mp_compact_unpack(const ggml_tensor * t, const uint8_t * from, uint8_t * to) {\n    const bool tiles = mp_compact_tiles(t);\n")
    text = replace_once(text, "            std::memcpy(b, a + blocks*128 + 4*i, 4);\n", "            uint8_t * tile = const_cast<uint8_t *>(from) + (r/32*blocks + i)*32*mp_small;\n            std::memcpy(b, tiles ? tile + 4096 + r%32*4 : a + blocks*128 + 4*i, 4);\n")
    text = replace_once(text, "            std::memcpy(b + 16, a + i*128, 128);\n", "            if (tiles) mp_tile_codes(tile, r, b + 16, true);\n            else std::memcpy(b + 16, a + i*128, 128);\n")
    # The kernels of build_t_compact read rows, so they get the usual order here.
    mark = 'extern "C" bool mp_compact_fits(const ggml_tensor * op) {\n'
    text = replace_once(text, mark, "static bool mp_compact_product(const ggml_tensor * op) {\n")
    mark = 'extern "C" ggml_metal_buffer_id mp_compact_place(const ggml_tensor * t) {'
    text = replace_once(text, mark, 'extern "C" bool mp_compact_fits(const ggml_tensor * op) { return mp_compact_product(op) && !mp_compact_tiles(op->src[0]); }\n'
                        'extern "C" bool mp_tiles_fit(const ggml_tensor * op) { return mp_compact_product(op) && mp_compact_tiles(op->src[0]); }\n' + mark)
    src[BACKEND] = text
    mark = "bool mp_compact_fits(const struct ggml_tensor * op); "
    src[compact.DEVICE_H] = replace_once(src[compact.DEVICE_H], mark, "bool mp_tiles_fit(const struct ggml_tensor * op);                                 // the same for the order that chips with a matrix unit use\n" + mark)
    return src


ATTENTION = r"""
#ifdef GGML_METAL_HAS_TENSOR
// The first of the two kernels of build_t_attn_few for the matrix unit: a SIMD group takes up to 16 rows of one head and every groups-th block of
// 32 stored tokens. Both products run from registers. A lane's 16 values of the inputs or a result belong to its rows t and t + 8, see mp_unit_rows.
// The second kernel, kernel_mp_attn_join, adds the parts. It counts rows by eight.
kernel void kernel_mp_unit_attn(
        constant mp_attn_few_args & a [[buffer(0)]], device const char * q [[buffer(1)]], device const half * k [[buffer(2)]], device const half * v [[buffer(3)]],
        device const half * mask [[buffer(4)]], device float * tmp [[buffer(6)]], constant int & groups [[buffer(7)]],
        uint3 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    const int first = at.x*16, head = at.y;
    k += head/a.shared*(long) a.k_head; v += head/a.shared*(long) a.v_head; mask += first*(long) a.m_row; q += head*(long) a.q_head + first*(long) a.q_row;
    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> match;
    matmul2d<matmul2d_descriptor(16, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> blend;
    auto l0 = match.get_left_input_cooperative_tensor<half, half, float>(), l1 = match.get_left_input_cooperative_tensor<half, half, float>(),
         l2 = match.get_left_input_cooperative_tensor<half, half, float>(), l3 = match.get_left_input_cooperative_tensor<half, half, float>();
    auto keys = match.get_right_input_cooperative_tensor<half, half, float>();
    auto score = match.get_destination_cooperative_tensor<decltype(l0), decltype(keys), float>();
    auto part = blend.get_left_input_cooperative_tensor<half, half, float>();
    auto values = blend.get_right_input_cooperative_tensor<half, half, float>();
    auto o0 = blend.get_destination_cooperative_tensor<decltype(part), decltype(values), float>(), o1 = blend.get_destination_cooperative_tensor<decltype(part), decltype(values), float>(),
         o2 = blend.get_destination_cooperative_tensor<decltype(part), decltype(values), float>(), o3 = blend.get_destination_cooperative_tensor<decltype(part), decltype(values), float>();
    ushort2 mine[4], key[8], value[8];      // column and row of every fourth register
    FOR_UNROLL (ushort i = 0; i < 4; ++i) { const auto p = l0.get_multidimensional_index(ushort(4*i)); mine[i] = ushort2(p[0], p[1]); }
    FOR_UNROLL (ushort i = 0; i < 8; ++i) { const auto p = keys.get_multidimensional_index(ushort(4*i)); key[i] = ushort2(p[0], p[1]); }
    FOR_UNROLL (ushort i = 0; i < 8; ++i) { const auto p = values.get_multidimensional_index(ushort(4*i)); value[i] = ushort2(p[0], p[1]); }
    bool live[4];
    FOR_UNROLL (ushort i = 0; i < 4; ++i) {
        live[i] = first + mine[i].y < a.rows;
        device const float * from = (device const float *) (q + (live[i] ? mine[i].y : 0)*(long) a.q_row) + mine[i].x;
        FOR_UNROLL (ushort e = 0; e < 4; ++e) {
            l0[4*i + e] = live[i] ? half(from[e]) : 0; l1[4*i + e] = live[i] ? half(from[32 + e]) : 0;
            l2[4*i + e] = live[i] ? half(from[64 + e]) : 0; l3[4*i + e] = live[i] ? half(from[96 + e]) : 0;
        }
    }
    FOR_UNROLL (ushort i = 0; i < 16; ++i) { o0[i] = 0; o1[i] = 0; o2[i] = 0; o3[i] = 0; }
    float2 most = -FLT_MAX/2, sum = 0;      // of rows t and t + 8
    for (int c = at.z*32; c < a.cells; c += groups*32) {
        half4 seen[4];
        bool any = false;
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            seen[i] = live[i] ? *(device const half4 *) (mask + mine[i].y*(long) a.m_row + c + mine[i].x) : half4(-MAXHALF);
            any = any || metal::any(seen[i] > -MAXHALF);
        }
        if (!simd_any(any)) continue;
        FOR_UNROLL (ushort i = 0; i < 16; ++i) score[i] = 0;
        FOR_UNROLL (ushort d = 0; d < 4; ++d) {
            FOR_UNROLL (ushort i = 0; i < 8; ++i) {
                const half4 x = *(device const half4 *) (k + (c + key[i].y)*(long) a.k_row + 32*d + key[i].x);
                keys[4*i] = x[0]; keys[4*i + 1] = x[1]; keys[4*i + 2] = x[2]; keys[4*i + 3] = x[3];
            }
            if (d == 0) match.run(l0, keys, score); else if (d == 1) match.run(l1, keys, score); else if (d == 2) match.run(l2, keys, score); else match.run(l3, keys, score);
        }
        float4 s[4];
        FOR_UNROLL (ushort i = 0; i < 4; ++i) s[i] = float4(score[4*i], score[4*i + 1], score[4*i + 2], score[4*i + 3])*a.scale + float4(seen[i]);
        // Lanes that differ in bits 0 and 3 hold other columns of the same rows.
        float2 top(max(max(max(s[0].x, s[0].y), max(s[0].z, s[0].w)), max(max(s[2].x, s[2].y), max(s[2].z, s[2].w))),
                   max(max(max(s[1].x, s[1].y), max(s[1].z, s[1].w)), max(max(s[3].x, s[3].y), max(s[3].z, s[3].w))));
        top = max(top, simd_shuffle_xor(top, 1)); top = max(top, simd_shuffle_xor(top, 8)); top = max(top, most);
        float2 more = 0;
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            const float4 e = exp(s[i] - top[i & 1]);
            more[i & 1] += dot(e, float4(1));
            part[4*i] = half(e[0]); part[4*i + 1] = half(e[1]); part[4*i + 2] = half(e[2]); part[4*i + 3] = half(e[3]);
        }
        more += simd_shuffle_xor(more, 1); more += simd_shuffle_xor(more, 8);
        const float2 keep = exp(most - top);
        sum = sum*keep + more; most = top;
        if (simd_any(keep.x != 1 || keep.y != 1)) FOR_UNROLL (ushort i = 0; i < 16; ++i) { const float f = keep[i/4 & 1]; o0[i] = o0[i]*f; o1[i] = o1[i]*f; o2[i] = o2[i]*f; o3[i] = o3[i]*f; }
        FOR_UNROLL (ushort d = 0; d < 4; ++d) {
            FOR_UNROLL (ushort i = 0; i < 8; ++i) {
                const half4 x = *(device const half4 *) (v + (c + value[i].y)*(long) a.v_row + 32*d + value[i].x);
                values[4*i] = x[0]; values[4*i + 1] = x[1]; values[4*i + 2] = x[2]; values[4*i + 3] = x[3];
            }
            if (d == 0) blend.run(part, values, o0); else if (d == 1) blend.run(part, values, o1); else if (d == 2) blend.run(part, values, o2); else blend.run(part, values, o3);
        }
    }
    FOR_UNROLL (ushort i = 0; i < 4; ++i) {
        if (!live[i]) continue;
        const int row = first + mine[i].y;
        device float * to = tmp + ((row/8*a.heads + head)*(long) groups + at.z)*1040;
        if (mine[i].x == 0) ((device float2 *) (to + 1024))[row%8] = float2(most[i & 1], sum[i & 1]);
        to += row%8*128 + mine[i].x;
        FOR_UNROLL (ushort e = 0; e < 4; ++e) { to[e] = o0[4*i + e]; to[32 + e] = o1[4*i + e]; to[64 + e] = o2[4*i + e]; to[96 + e] = o3[4*i + e]; }
    }
}
#endif
"""


def long_attention(kernel):
    """The same kernel for prompts: a SIMD group takes all stored tokens for its 16 rows and one head, so nothing is left to add up."""
    for a, b in (("kernel_mp_unit_attn(", "kernel_mp_unit_attn_long("),
                 ("device float * tmp [[buffer(6)]], constant int & groups [[buffer(7)]]", "device float * dst [[buffer(5)]]"),
                 ("for (int c = at.z*32; c < a.cells; c += groups*32) {", "for (int c = 0; c < a.cells; c += 32) {")):
        kernel = replace_once(kernel, a, b)
    end = kernel.index("        const int row = first + mine[i].y;\n")
    return kernel[:end] + """        const float f = sum[i & 1] > 0 ? 1/sum[i & 1] : 0;
        device float * to = dst + ((first + mine[i].y)*(long) a.heads + head)*128 + mine[i].x;
        FOR_UNROLL (ushort e = 0; e < 4; ++e) { to[e] = o0[4*i + e]*f; to[32 + e] = o1[4*i + e]*f; to[64 + e] = o2[4*i + e]*f; to[96 + e] = o3[4*i + e]*f; }
    }
}
#endif
"""


def attention(src):
    """The kernel above in build_t_attn_few's place on chips with a matrix unit."""
    src[MATMUL] += ATTENTION + long_attention(ATTENTION)
    text = replace_once(src[HOST], 'if (!unit || std::strcmp(unit, "1") || ggml_metal_device_get_props(ctx->dev)->has_tensor || !mp_m2_part(ctx->dev, "ATTN")) return false;',
                        'const bool tensor = ggml_metal_device_get_props(ctx->dev)->has_tensor;\n    static const char * rows = std::getenv("MP_UNIT_ROWS"), * no = std::getenv("MP_M2_NO");\n'
                        '    if (tensor ? (rows && !std::strcmp(rows, "0")) || (no && std::strstr(no, "ATTN")) : !unit || std::strcmp(unit, "1") || !mp_m2_part(ctx->dev, "ATTN")) return false;')
    text = replace_once(text, 'mp_late_pipeline(ctx, "kernel_mp_attn_part")', 'mp_late_pipeline(ctx, tensor ? "kernel_mp_unit_attn" : "kernel_mp_attn_part")')
    text = replace_once(text, "k->ne[1] % 32 || k->ne[1] < 512 ||", "k->ne[1] % 32 || k->ne[1] < (tensor ? 256 : 512) ||")
    text = replace_once(text, "const int groups = 16;", "const int groups = !tensor ? 16 : k->ne[1] <= 1024 ? 4 : k->ne[1] <= 4096 ? 8 : 16;")
    text = replace_once(text, "q->ne[1] < 4 || q->ne[1] >= 20 ||", "q->ne[1] < 4 || (q->ne[1] >= 20 && (!tensor || std::getenv(\"MP_TRY_NOLONG\"))) ||")
    text = replace_once(text, "    ggml_metal_encoder_set_pipeline(enc, part);\n", """    const bool whole = q->ne[1] >= 20;
    if (whole) part = mp_late_pipeline(ctx, "kernel_mp_unit_attn_long");
    ggml_metal_encoder_set_pipeline(enc, part);
""")
    text = replace_once(text, "    ggml_metal_encoder_set_threadgroup_memory_size(enc, 8*32*4, 0);\n", """    ggml_metal_encoder_set_threadgroup_memory_size(enc, 8*32*4, 0);
    if (whole) { ggml_metal_encoder_dispatch_threadgroups(enc, (args.rows + 15)/16, args.heads, 1, 32, 1, 1); return true; }
""")
    src[HOST] = replace_once(text, "ggml_metal_encoder_dispatch_threadgroups(enc, (args.rows + 7)/8, args.heads, groups, 32, 1, 1);",
                             "ggml_metal_encoder_dispatch_threadgroups(enc, tensor ? (args.rows + 15)/16 : (args.rows + 7)/8, args.heads, groups, 32, 1, 1);")
    return src


def apply(src):
    """On top of the fast mode of build_t_muse_halves."""
    src = attention(smaller_weights(prompts({**src, MATMUL: src[MATMUL] + kernels(USED)})))
    mark = "static size_t ggml_backend_metal_buffer_type_get_alloc_size("
    buffer = replace_once(src[BUFFER], mark, FITS + mark)
    mark = "    // some operations require additional memory for fleeting data:"
    src[BUFFER] = replace_once(buffer, mark, "    if (ggml_metal_device_get_props((ggml_metal_device_t) buft->device->context)->has_tensor) res += mp_unit_scratch(tensor);\n" + mark)
    mark = "static bool mp_checks_on(ggml_metal_library_t lib, const ggml_tensor * op) {"
    src[DEVICE] = replace_once(src[DEVICE], mark, "bool mp_unit_uniform(const ggml_tensor * w) { return mp_muse_uniform(w); }\n" + mark)
    host = replace_once(src[HOST], apart.LATE, READY + apart.LATE)
    mark = "int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {\n    ggml_tensor * op = ctx->node(idx);\n"
    host = replace_once(host, mark, FITS + RUN + mark + "    if (mp_unit_encode(ctx, op, idx)) return 1;\n")
    mark = "    if (!res) res = ggml_metal_op_encode_impl(ctx, idx);\n"       # after build_t_draft_conv
    host = replace_once(host, mark, "    if (!res) res = mp_unit_gather(ctx, idx);\n" + mark)
    at = host.index("\nstruct ggml_metal_op {")
    src[HOST] = host[:at] + "\nbool mp_unit_uniform(const ggml_tensor * w);     // all groups of a block have the same scale\nextern \"C\" void * ggml_mp_unit_scratch(void * device, size_t bytes);\nstatic int mp_unit_gather(ggml_metal_op_t ctx, int idx);\n" + host[at:]
    return src


HEAD = """#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define GGML_METAL_HAS_TENSOR
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
using namespace metal;
"""

if __name__ == "__main__":
    Path(sys.argv[1]).write_text(HEAD + kernels())

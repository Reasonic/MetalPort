"""unitShare: build_t_muse_halves on a chip with a GPU matrix unit, measured on an M5 with 10 GPU cores. NOT bit-exact.

A long Muse prompt goes through the layers in pieces, and the Neural Engine and the processor cores take rows of one piece's feed-forward products
while the GPU works on another piece. The GPU's own rows go through museApartOnce here, not through the kernels for older chips. The numbers of the
other rows are those of build_t_muse_halves. This part connects the two and adds the helper kernels for weights in the tiles of build_t_unit_rows.
Like there it needs MP_SHARE. MP_M2_NO=PAIR turns it off.
"""
from . import build_t_m2_prompt as m2
from . import build_t_muse_apart as apart
from . import build_t_muse_halves as halves
from . import t_muse_layer as layer
from .build_moe import replace_once
from .build_prefill import CONTEXT, HOST
from .build_prefill_v2 import MATMUL

KERNELS = r"""
typedef mp_int8_args mp_share_args;
// A SIMD group for a tile, each lane has a row. It reads 1,024 bytes in a row for a group of 64 columns.
kernel void kernel_mp_share_unpack_tiles(constant mp_share_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]],
        device const float * scales [[buffer(2)]], device char4 * out [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort line [[thread_index_in_simdgroup]]) {
    w += ulong(tg.x*(a.K/256) + tg.y)*4224;
    const uint m = tg.x*32 + line;
    out += ulong(m)*(a.K/4) + tg.y*64;
    const float2 pair = float2(((device const half2 *) (w + 4096))[line])*(256/scales[m]);
    const ushort step = ushort(rint(pair.x)), zero = ushort(rint(128*256 + 128 - pair.y));
    FOR_UNROLL (short g = 0; g < 4; ++g) {
        device const uint4 * from = (device const uint4 *) (w + g*1024 + line*32);
        FOR_UNROLL (short h = 0; h < 2; ++h) {
            const uint4 four = from[h];
            char4 wide[8];
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                const ushort4 lo = (ushort4(as_type<uchar4>(four[i] & 0x0f0f0f0fu))*step + zero) >> 8;
                const ushort4 hi = (ushort4(as_type<uchar4>((four[i] >> 4) & 0x0f0f0f0fu))*step + zero) >> 8;
                wide[2*i]     = as_type<char4>(uchar4(lo.x, hi.x, lo.y, hi.y) ^ uchar4(128));
                wide[2*i + 1] = as_type<char4>(uchar4(lo.z, hi.z, lo.w, hi.w) ^ uchar4(128));
            }
            device uint4 * to = (device uint4 *) (out + 16*g + 8*h);
            to[0] = uint4(as_type<uint>(wide[0]), as_type<uint>(wide[1]), as_type<uint>(wide[2]), as_type<uint>(wide[3]));
            to[1] = uint4(as_type<uint>(wide[4]), as_type<uint>(wide[5]), as_type<uint>(wide[6]), as_type<uint>(wide[7]));
        }
    }
}
kernel void kernel_mp_pieces_apart_tiles(constant mp_share_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]], device const uint * list [[buffer(2)]],
        device const float * scales [[buffer(3)]], device half * out [[buffer(4)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int most = a.unused, line = row%32;
    w += ulong(row/32)*(a.K/256*4224);
    const float to_codes = 256/scales[row];
    for (int t = 0; t < a.N; ++t) for (int i = lane; i < most; i += 32) {
        const uint p = list[t*most + i];
        half v = 0;
        if (p != MP_APART_NONE) {
            const float2 pair = float2(((device const half2 *) (w + p/256*4224 + 4096))[line])*to_codes;
            const ushort step = ushort(rint(pair.x)), zero = ushort(rint(128*256 + 128 - pair.y));
            v = half(int(((w[p/256*4224 + p%256/64*1024 + line*32 + p%64/2] >> (p%2*4) & 15)*step + zero) >> 8 & 255) - 128);
        }
        out[(ulong(t)*a.M + row)*most + i] = v;
    }
}
#define MP_WIDE_ADD \
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < s.get_capacity(); ++i) { \
        if (i >= 128 || !s.is_valid_element(i)) continue; \
        auto at = s.get_multidimensional_index(i); \
        const int t = first + int(at[1]); \
        if (rb + t < a.N) dst[ulong(t)*a.M + at[0]] += s[i]*scales[at[0]]*steps[t].y; \
    }
// SwiGLU of two products straight from the sums of the other workers, in 16 bits. In between nothing is written.
kernel void kernel_mp_unit_glu(constant mp_share_args & a [[buffer(0)]], device half * apart_up [[buffer(1)]], device half * apart_gate [[buffer(2)]],
        device half * large [[buffer(3)]], device const float2 * steps [[buffer(4)]], device const float * scales_up [[buffer(5)]], device const float * scales_gate [[buffer(6)]],
        device const half * sums_up [[buffer(7)]], device const half * sums_gate [[buffer(8)]], device half * dst [[buffer(9)]],
        constant int & pitch [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    const int ra = tg.y*32, rb = tg.x*64, most = a.unused;
    apart_up += ulong(ra)*most;
    apart_gate += ulong(ra)*most;
    large += ulong(rb)*most;
    matmul2d<matmul2d_descriptor(64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    const array<int, 2> apart = {1, most};
    auto x = tensor(large, dextents<int, 2>(64, a.N - rb), apart);
    auto w = tensor(apart_up, dextents<int, 2>(64, 32), apart);
    auto up = mm.get_destination_cooperative_tensor<decltype(x), decltype(w), float>(), gate = mm.get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    for (ushort i = 0; i < up.get_capacity(); ++i) if (up.is_valid_element(i)) { up[i] = 0; gate[i] = 0; }
    for (int k = 0; k < most; k += 64) {
        auto xs = tensor(large + k, dextents<int, 2>(64, a.N - rb), apart);
        auto us = tensor(apart_up + k, dextents<int, 2>(64, 32), apart), gs = tensor(apart_gate + k, dextents<int, 2>(64, 32), apart);
        mm.run(xs, us, up);
        mm.run(xs, gs, gate);
    }
    for (ushort i = 0; i < up.get_capacity(); ++i) {
        if (!up.is_valid_element(i)) continue;
        const auto at = up.get_multidimensional_index(i);
        const long t = rb + long(at[1]), j = ra + long(at[0]);
        if (t >= a.N) continue;
        const float2 step = steps[t];
        const float u = (float(sums_up[t*a.M + j])*32768*step.x + up[i]*step.y)*scales_up[j], g = (float(sums_gate[t*a.M + j])*32768*step.x + gate[i]*step.y)*scales_gate[j];
        dst[t*pitch + j] = half(clamp(g/(1 + exp(-g))*u, -65000.f, 65000.f));
    }
}
// The same for the rows that the GPU has calculated. One threadgroup of 32 for 128 rows of a token.
kernel void kernel_mp_unit_glu_rest(constant mp_share_args & a [[buffer(0)]], device const float4 * up [[buffer(1)]], device const float4 * gate [[buffer(2)]], device half4 * dst [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int i = tg.x*32 + lane;
    if (i >= a.M/4) return;
    const long at = long(tg.y)*(a.K/4) + i;
    const float4 g = gate[at];
    dst[at] = half4(clamp(g/(1 + exp(-g))*up[at], -65000.f, 65000.f));
}
// The product of build_t_muse_apart for weights in tiles, with 256 tokens and 32 rows in a threadgroup instead of 128 and 64. The multiplication
// alone would reach 15 T products/s on an M5. Unpacking the weights costs the difference, and here they are unpacked half as often: 12.0 instead of 9.6.
// The last tokens of a prompt get a threadgroup for 64, 128 or 192 of them, because empty places cost as much as full ones: 190 tokens take 0.56 instead of 0.70 ms.
// ALL: the same columns are taken out for all tokens, and their weights come from a pass of their own. Else each 128 tokens have columns of their own.
template<bool ALL, int TOKENS>
kernel void kernel_mp_apart_wide(constant mp_share_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]],
        device char * x [[buffer(2)]], device half * large [[buffer(3)]], device const float2 * steps [[buffer(4)]],
        device char * other [[buffer(5)]], device const float * scales [[buffer(6)]], device float * dst [[buffer(7)]], constant int & mine [[buffer(8)]], constant int2 & span [[buffer(9)]],         // span: the first token and the number of threadgroups for tokens
        threadgroup char4 * codes [[threadgroup(0)]], threadgroup char * apart [[threadgroup(1)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr int ROWS = 32;
    // Neighbouring threadgroups share the weights. That reads 44 MB for 4,096 rows of 6,656 columns and 1,024 tokens, sharing the tokens 63.
    const uint across = span.y, slot = tg.y*across + tg.x;
    const int ra = slot/across*ROWS, rb = span.x + slot%across*TOKENS, blocks = a.K/256, most = a.unused;
    const ushort row = t/4, lane = t%4;         // a lane has 64 columns of a block
    w += ulong(ra/32)*(blocks*4224);
    x += ulong(rb)*a.K;
    large += ulong(rb)*most;
    dst += ulong(rb)*a.M + ra;
    steps += rb;
    scales += ra;
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, 256, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto weights = tensor((threadgroup int8_t *) codes, dextents<int, 2>(256, ROWS));
    auto shape = tensor((device int8_t *) x, dextents<int, 2>(256, a.N - rb), array<int, 2>({1, a.K}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(weights), int>();
    for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;
    // Lanes 0 and 1 take turns with the list of the first 128 tokens, 2 and 3 with that of the others.
    const int part = lane/2;
    const bool two = rb + 128 < a.N;
    device const uint * list = (device const uint *) other + ulong(rb/128 + part)*most;
    int next = ALL || (part && !two) ? most : lane%2;
    threadgroup const char * line = (threadgroup const char *) codes + row*256;
    threadgroup char * out = apart + (part*ROWS + row)*most;
    const float to_codes = 256/scales[row];
    for (int b = 0; b < blocks; ++b, w += 4224) {
        const float2 pair = float2(((device const half2 *) (w + 4096))[row])*to_codes;
        const ushort step = ushort(rint(pair.x)), zero = ushort(rint(128*256 + 128 - pair.y));
        device const uint4 * packed = (device const uint4 *) (w + lane*1024 + row*32);
        char4 wide[16];
        FOR_UNROLL (short v = 0; v < 8; ++v) {
            const uint four = packed[v/4][v%4];
            const ushort4 lo = (ushort4(as_type<uchar4>(four & 0x0f0f0f0fu))*step + zero) >> 8;
            const ushort4 hi = (ushort4(as_type<uchar4>((four >> 4) & 0x0f0f0f0fu))*step + zero) >> 8;
            wide[2*v]     = as_type<char4>(uchar4(lo.x, hi.x, lo.y, hi.y) ^ uchar4(128));
            wide[2*v + 1] = as_type<char4>(uchar4(lo.z, hi.z, lo.w, hi.w) ^ uchar4(128));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short v = 0; v < 16; ++v) codes[row*64 + lane*16 + v] = wide[v];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto inputs = tensor((device int8_t *) x + b*256, dextents<int, 2>(256, a.N - rb), array<int, 2>({1, a.K}));
        mm.run(inputs, weights, c);
        if (!ALL) for (; next < most && list[next] < uint(b + 1)*256; next += 2) out[next] = line[list[next] & 255];
    }
    if (!ALL) for (; next < most; next += 2) out[next] = 0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (i >= 128 || !c.is_valid_element(i)) continue;
        auto at = c.get_multidimensional_index(i);
        if (rb + int(at[1]) < a.N) dst[ulong(at[1])*a.M + at[0]] = float(c[i])*scales[at[0]]*steps[at[1]].x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // The small product: 64 columns at a time, inputs in 16 bits.
    constexpr int SOME = ALL || TOKENS < 128 ? TOKENS : 128;
    for (int first = 0; first < TOKENS && rb + first < a.N; first += SOME) {
        matmul2d<matmul2d_descriptor(SOME, ROWS, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> few;
        device half * from = large + ulong(first)*most;
        const auto shape = dextents<int, 2>(64, a.N - rb - first);
        const array<int, 2> steps_in = {1, most};
        auto some = tensor(from, shape, steps_in);
        if (ALL) {
            auto part = tensor((device int8_t *) other + ulong(ra)*most, dextents<int, 2>(64, ROWS), steps_in);
            auto s = few.template get_destination_cooperative_tensor<decltype(some), decltype(part), float>();
            for (ushort i = 0; i < s.get_capacity(); ++i) if (s.is_valid_element(i)) s[i] = 0;
            for (int k = 0; k < most; k += 64) {
                auto inputs = tensor(from + k, shape, steps_in);
                auto columns = tensor((device int8_t *) other + ulong(ra)*most + k, dextents<int, 2>(64, ROWS), steps_in);
                few.run(inputs, columns, s);
            }
            MP_WIDE_ADD
        } else {
            threadgroup int8_t * at_first = (threadgroup int8_t *) apart + first/128*ROWS*most;
            auto part = tensor(at_first, dextents<int, 2>(64, ROWS), steps_in);
            auto s = few.template get_destination_cooperative_tensor<decltype(some), decltype(part), float>();
            for (ushort i = 0; i < s.get_capacity(); ++i) if (s.is_valid_element(i)) s[i] = 0;
            for (int k = 0; k < most; k += 64) {
                auto inputs = tensor(from + k, shape, steps_in);
                auto columns = tensor(at_first + k, dextents<int, 2>(64, ROWS), steps_in);
                few.run(inputs, columns, s);
            }
            MP_WIDE_ADD
        }
    }
}
#define MP_WIDE(T) \
template [[host_name("kernel_mp_apart_wide_" #T)]]     kernel decltype(kernel_mp_apart_wide<false, T>) kernel_mp_apart_wide<false, T>; \
template [[host_name("kernel_mp_apart_wide_all_" #T)]] kernel decltype(kernel_mp_apart_wide<true, T>)  kernel_mp_apart_wide<true, T>;
MP_WIDE(64) MP_WIDE(128) MP_WIDE(192) MP_WIDE(256)
// kernel_mp_apart_sizes, _peaks and _inputs for these 16-bit inputs.
kernel void kernel_mp_apart_sizes_thin(constant mp_share_args & a [[buffer(0)]], device const half * x [[buffer(1)]],
        device float * sizes [[buffer(2)]], uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    x += ulong(n)*a.K;
    float total = 0;
    for (int g = 0; g < a.K/64; g += 4) { const float2 v = float2(x[64*g + lane], x[64*g + 32 + lane]); total += dot(v, v); }
    const float all = simd_sum(total);
    if (lane == 0) sizes[n] = all > 1e-30f ? 1/sqrt(all) : 0;
}
kernel void kernel_mp_apart_peaks_thin(constant mp_share_args & a [[buffer(0)]], device const half * x [[buffer(1)]],
        device const float * sizes [[buffer(2)]], device ushort * classes [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int first = tg.y*128, tokens = min(128, a.N - first);
    device const half4 * from = (device const half4 *) (x + ulong(first)*a.K + tg.x*256) + lane;
    float4 peak[2] = {};
    for (int n = 0; n < tokens; ++n, from += a.K/4) {
        const float size = sizes[first + n];
        FOR_UNROLL (short j = 0; j < 2; ++j) peak[j] = max(peak[j], abs(float4(from[32*j]))*size);
    }
    device ushort4 * to = (device ushort4 *) (classes + ulong(tg.y)*a.K + tg.x*256) + lane;
    FOR_UNROLL (short j = 0; j < 2; ++j) to[32*j] = ushort4(clamp(floor(log2(max(peak[j], 1e-30f))*32) + 320, 0.f, 511.f));
}
kernel void kernel_mp_apart_inputs_thin(constant mp_share_args & a [[buffer(0)]], device const half * x [[buffer(1)]],
        device const uint * bits [[buffer(2)]], device const uint * list [[buffer(3)]],
        device char2 * out [[buffer(4)]], device half * large [[buffer(5)]], device float2 * steps [[buffer(6)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int groups = a.K/64;
    x += ulong(n)*a.K;
    bits += ulong(n/128)*(a.K/32);
    list += ulong(n/128)*a.unused;
    out += ulong(n)*(a.K/2);
    large += ulong(n)*a.unused;
    half top = 0;
    float peak = 0;
    for (int g = 0; g < groups; ++g) {
        const bool2 off = bool2(bits[2*g] >> lane & 1, bits[2*g + 1] >> lane & 1);
        const half2 v = select(abs(half2(x[64*g + lane], x[64*g + 32 + lane])), half2(0), off);
        top = max(top, max(v.x, v.y));
    }
    const float step = max(float(simd_max(top)), 1e-30f)/127, scale = 1/step;
    for (int g = 0; g < groups; ++g) {
        const bool2 off = bool2(bits[2*g] >> lane & 1, bits[2*g + 1] >> lane & 1);
        const float2 v = select(float2(half2(x[64*g + lane], x[64*g + 32 + lane])), float2(0), off);
        out[32*g + lane] = char2(clamp(rint(v*scale), -127.f, 127.f));
    }
    for (int i = lane; i < a.unused; i += 32) if (list[i] != MP_APART_NONE) peak = max(peak, abs(float(x[MP_APART_COLUMN(list[i])])));
    peak = max(simd_max(peak), 1e-30f);
    for (int i = lane; i < a.unused; i += 32) large[i] = list[i] == MP_APART_NONE ? half(0) : half(x[MP_APART_COLUMN(list[i])]/peak);
    if (lane == 0) steps[n] = float2(step, peak);
}
"""
EARLY = r"""// Scales of the rows of a weight matrix, in weights that never change: calculated once and kept. Returns false where there is no room.
static bool mp_scales_keep(ggml_metal_op_t ctx, const ggml_tensor * w, ggml_metal_buffer_id & at, bool & fresh) {
    static std::map<const void *, std::pair<size_t, int64_t>> places;
    static size_t used = 0;
    static uint64_t seen = 0;
    static void * buffer = nullptr;
    constexpr size_t room = 20u << 20;
    if (seen != mp_buffers_freed()) { places.clear(); used = 0; seen = mp_buffers_freed(); }      // another matrix may get the address of a freed one
    if (!buffer) buffer = ggml_mp_scales_scratch(ggml_metal_device_get_obj(ctx->dev), room);
    const auto it = places.find(w->data);
    fresh = it == places.end() || it->second.second != w->ne[1];
    if (fresh && (!buffer || used + size_t(w->ne[1])*4 > room)) return false;
    if (fresh) { places[w->data] = {used, w->ne[1]}; used += GGML_PAD(size_t(w->ne[1])*4, 256); }
    at = {buffer, places[w->data].first};
    return true;
}
static void mp_scales_run(ggml_metal_op_t ctx, const ggml_tensor * w, ggml_metal_buffer_id at) {
    int dims[4] = {int(w->ne[0]), int(w->ne[1]), 0, 0};
    ggml_metal_encoder_set_pipeline(ctx->enc, mp_late_pipeline(ctx, "kernel_mp_flat_rows_tiles"));
    ggml_metal_encoder_set_bytes(ctx->enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, mp_compact_place(w), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, at, 2);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, dims[1]/64, 1, 1, 64, 1, 1);
}
static void mp_share_early(ggml_metal_op_t ctx, int idx);
static void mp_share_collect(ggml_metal_op_t ctx);
"""
AHEAD = r"""// The weights of the product started last for the columns taken out, beside its rows on the GPU.
static void mp_share_collect(ggml_metal_op_t ctx) {
    auto & share = mp_share_all.open.back();
    share.parts([&](const auto & v) { v.collect(ctx); });
    share.collected = true;
}
// Unpacks the weights of a shared product that comes soon, beside another product. That one waits for the calculation, this for the memory.
static void mp_share_early(ggml_metal_op_t ctx, int idx) {
    auto & all = mp_share_all;
    if (all.graph != mp_pair_graph() || !mp_pair_ready()) return;       // the first shared product of a graph starts afresh
    std::vector<const void *> soon;
    for (int i = idx + 1; i < std::min(ctx->n_nodes(), idx + 48); ++i) {
        const auto * op = ctx->node(i);
        if (op->op != GGML_OP_MUL_MAT || !mp_tiles_fit(op) || !mp_muse_takes(op)) continue;
        const auto * w = op->src[0];
        mp_share_area a = {};
        if (!mp_share_open(ctx->enc, int(w->ne[0]), int(w->ne[1]), int(op->src[1]->ne[1]), mp_share_pieces(ctx, op), &a) || a.alone) continue;
        const int k = a.index & 1, count = k ? 2 : MP_SHARE_MATRICES;
        auto * places = all.matrices[k];
        int oldest = 0;
        bool there = false;
        for (int j = 0; j < count; ++j) { there = there || places[j].key == w->data; if (places[j].used < places[oldest].used) oldest = j; }
        if (there) { soon.push_back(w->data); continue; }
        if (std::find(soon.begin(), soon.end(), places[oldest].key) != soon.end()) return;
        for (const auto & o : all.open) if ((o.a.index & 1) == k && o.a.matrix == oldest) return;
        mp_share_steps share = {};
        bool fresh = false;
        if (!mp_scales_keep(ctx, w, share.kept, fresh)) return;
        if (fresh) { mp_scales_run(ctx, w, share.kept); ggml_metal_encoder_memory_barrier(ctx->enc); }
        a.matrix = oldest;
        mp_share_place(&a);
        places[oldest] = {w->data, ++all.turn, false, true};
        share.op = op; share.a = a; share.w = mp_compact_place(w); share.K = int(w->ne[0]); share.N = int(op->src[1]->ne[1]); share.pitch = int(w->ne[1]); share.first = share.pitch - a.rows; share.tiles = true;
        share.whole().parts([&](const auto & v) { v.unpack(ctx); });
        return;
    }
}
"""
GLU = r"""// SwiGLU of the two products that are under way, if only the next product reads the result.
static int mp_share_glu(ggml_metal_op_t ctx, int idx) {
    auto & all = mp_share_all;
    const auto * op = ctx->node(idx);
    if (op->op != GGML_OP_GLU || all.open.size() < 2 || all.graph != mp_pair_graph() || ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU || !op->src[1] || ggml_get_op_params_i32(op, 1) || !ctx->mp_private(idx, 1)) return 0;
    const auto * gate = op->src[0], * up = op->src[1];
    int at[2] = {-1, -1};
    for (size_t i = 0; i < all.open.size(); ++i) for (int j = 0; j < 2; ++j) if (all.open[i].op == (j ? gate : up)) at[j] = int(i);
    if (at[0] < 0 || at[1] < 0 || up->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || !mp_apart(op, up) || !mp_apart(op, gate)) return 0;
    const auto u = all.open[at[0]], g = all.open[at[1]];
    if (!u.tiles || !g.tiles || u.a.inputs != g.a.inputs || u.a.index != g.a.index || u.a.alone != g.a.alone || u.a.rows != g.a.rows) return 0;
    // The one reader has to be a product that other workers share too.
    const ggml_tensor * next = nullptr;
    for (int i = idx + 1; i < ctx->n_nodes() && !next; ++i) {
        if (ctx->node(i)->op == GGML_OP_GLU) return 0;          // only one result in 16 bits is remembered
        for (const auto * src : ctx->node(i)->src) if (src == op) next = ctx->node(i);
    }
    mp_share_area area = {};
    if (!next || next->op != GGML_OP_MUL_MAT || next->src[1] != op || !mp_tiles_fit(next) || !mp_muse_takes(next) || !mp_share_open(ctx->enc, int(next->src[0]->ne[0]), int(next->src[0]->ne[1]), int(op->ne[1]), mp_share_pieces(ctx, next), &area)) return 0;
    // Other nodes that are not complete and that this one touches: none, they are the two products.
    mp_pair_join_at(ctx->enc, std::max(u.value, g.value));
    ggml_metal_op_concurrency_reset(ctx);
    for (const auto * p : {&u, &g}) if (!p->collected) p->parts([&](const auto & v) { v.collect(ctx); });
    if (!u.collected || !g.collected) ggml_metal_encoder_memory_barrier(ctx->enc);
    std::vector<mp_share_steps> parts;
    g.parts([&](const auto & v) { parts.push_back(v); });
    size_t part = 0;
    const auto dst = ggml_metal_get_buffer_id(op);
    u.parts([&](const auto & v) {
        const auto & w = parts[part++];
        auto to = dst;
        to.offs += size_t(v.first)*2;
        int pitch = v.pitch;
        ggml_metal_encoder_set_bytes(ctx->enc, &pitch, sizeof(int), 10);
        v.run(ctx, "kernel_mp_unit_glu", v.a.rows, {v.few(), w.few(), v.own(0), v.own(1), v.scales(), w.scales(), {v.a.sums, 0}, {w.a.sums, 0}, to}, (v.N + 63)/64, v.a.rows/32, 32);
    });
    if (u.first) {
        auto rest = u;
        rest.K = u.pitch;
        rest.run(ctx, "kernel_mp_unit_glu_rest", u.first, {ggml_metal_get_buffer_id(up), ggml_metal_get_buffer_id(gate), dst}, (u.first + 127)/128, u.N, 32);
    }
    ggml_metal_op_concurrency_reset(ctx);
    all.thin = op;
    all.open.erase(all.open.begin() + std::max(at[0], at[1]));
    all.open.erase(all.open.begin() + std::min(at[0], at[1]));
    return 1;
}
"""
GATE = """// Do the Neural Engine and the processor take a part of long prompts on this chip with a matrix unit?
static bool mp_unit_share(ggml_metal_device_t dev) {
    const char * no = getenv("MP_M2_NO"), * share = getenv("MP_SHARE"), * rows = getenv("MP_UNIT_ROWS");
    return share && ggml_metal_device_get_props(dev)->has_tensor && !(no && strstr(no, "PAIR")) && !(rows && !strcmp(rows, "0"));
}
"""


def plain(text):
    """A shader part without its guard against chips with a matrix unit."""
    text = text.strip("\n")
    assert text.startswith("#ifndef GGML_METAL_HAS_TENSOR\n") and text.endswith("#endif")
    return text[text.index("\n") + 1:-len("#endif")]


def apply(src):
    """On top of build_t_unit_rows, which has the kernels of museApartOnce."""
    src = dict(src)
    unpack = layer.KERNELS[layer.KERNELS.index("kernel void kernel_mp_share_unpack("):]
    unpack = unpack[:unpack.index("\n}\n") + 3]
    src[MATMUL] += "#ifdef GGML_METAL_HAS_TENSOR" + KERNELS + unpack + plain(halves.APART) + "#endif\n"
    # The GPU's product takes the first rows only, so it needs their number beside the distance of two tokens.
    shader = src[MATMUL]
    for name in ("matmul", "matmul_all", "matmul_tiles", "matmul_all_tiles"):
        first = shader.index(f"kernel void kernel_mp_apart_{name}(")
        last = shader.index("\n}\n", first)
        code = replace_once(shader[first:last], "device float * dst [[buffer(7)]],", "device float * dst [[buffer(7)]], constant int & mine [[buffer(8)]],")
        shader = shader[:first] + replace_once(code, "down = uint(a.M)/ROWS", "down = uint(mine)/ROWS") + shader[last:]
    src[MATMUL] = shader
    text = src[HOST]
    # The helper kernels for each order of the weights.
    for name in ("flat_rows", "share_unpack", "pieces_apart"):
        text = replace_once(text, f'small ? "kernel_mp_{name}_compact"', f'tiles ? "kernel_mp_{name}_tiles" : small ? "kernel_mp_{name}_compact"')
    text = replace_once(text, "auto r = w; r.offs += size_t(first)*(K/256)*(small ? 132 : 144); return r; }", "auto r = w; r.offs += size_t(first)*(K/256)*(small || tiles ? 132 : 144); return r; }")
    text = replace_once(text, "int K, N, pitch, first; uint64_t value; bool small;\n", "int K, N, pitch, first; uint64_t value; bool small, tiles;\n")
    text = replace_once(text, "    const bool small = mp_compact_fits(op);\n    bool inputs = true", "    const bool small = mp_compact_fits(op), tiles = mp_tiles_fit(op);\n    bool inputs = true")
    text = replace_once(text, "{ op, area, small ? mp_compact_place(w)", "{ op, area, small || tiles ? mp_compact_place(w)")
    text = replace_once(text, "args.M - area.rows, 0, small };\n", "args.M - area.rows, 0, small, tiles };\n")
    text = replace_once(text, "{ run(ctx, tiles ? \"kernel_mp_share_unpack_tiles\" : ", "{ if (tiles) run(ctx, \"kernel_mp_share_unpack_tiles\", a.rows, {rows(), scales(), {a.weights, 0}}, a.rows/32, K/256, 32); else run(ctx, ")
    # SwiGLU straight from the sums, and the kernels for its 16-bit result.
    text = replace_once(text, "bool small, tiles;\n", "bool small, tiles, thin = false, collected = false; ggml_metal_buffer_id kept = {nullptr, 0};\n")
    text = replace_once(text, "    ggml_metal_buffer_id scales() const { return {a.scales, size_t(skip)*4}; }\n", "    ggml_metal_buffer_id scales() const { return kept.metal ? ggml_metal_buffer_id{kept.metal, kept.offs + size_t(first)*4} : ggml_metal_buffer_id{a.scales, size_t(skip)*4}; }\n")
    text = replace_once(text, "        if (matrix) whole().parts([&](const auto & v) { v.flat(ctx); });\n", "        if (matrix && !kept.metal) whole().parts([&](const auto & v) { v.flat(ctx); });\n")
    text = replace_once(text, "for (size_t i = 0; i < count; ++i) open[i].parts([&](const auto & v) { v.collect(ctx); });", "for (size_t i = 0; i < count; ++i) if (!open[i].collected) open[i].parts([&](const auto & v) { v.collect(ctx); });")
    text = replace_once(text, "uint64_t used = 0; bool part = false; }", "uint64_t used = 0; bool part = false, early = false; }")
    text = replace_once(text, "    area.fresh = inputs | matrix << 1;\n", "    auto & early = mp_share_all.matrices[area.index & 1][area.matrix].early;       // unpacked before, but the processor has no copy yet\n    area.fresh = inputs | (matrix || early) << 1;\n    early = false;\n")
    for name in ("sizes", "peaks"):
        text = replace_once(text, f'run(ctx, "kernel_mp_apart_{name}", ', f'run(ctx, thin ? "kernel_mp_apart_{name}_thin" : "kernel_mp_apart_{name}", ')
    text = replace_once(text, 'run(ctx, all ? "kernel_mp_apart_inputs_all" : ', 'run(ctx, all ? "kernel_mp_apart_inputs_all" : thin ? "kernel_mp_apart_inputs_thin" : ')
    text = replace_once(text, "    share.prepare(ctx, inputs, matrix);\n", "    share.thin = mp_share_all.thin == x;\n    bool fresh = false;\n    if (tiles && mp_scales_keep(ctx, w, share.kept, fresh) && fresh) { ggml_metal_encoder_memory_barrier(ctx->enc); mp_scales_run(ctx, w, share.kept); }\n    share.prepare(ctx, inputs, matrix);\n")
    text = replace_once(text, "    uint64_t seen = 0; bool pieces = false;\n", "    uint64_t seen = 0; bool pieces = false;\n    const ggml_tensor * thin = nullptr;      // a result in 16 bits\n")
    mark = "// Short prompts and short ends of long ones, whose GPU rows go to llama.cpp's kernel.\n"
    text = replace_once(text, mark, AHEAD + GLU + mark)
    mark = "static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {\n"
    text = replace_once(text, mark, "static int mp_share_glu(ggml_metal_op_t ctx, int idx);\n" + mark + "    if (mp_share_glu(ctx, idx)) return 1;\n")
    # The GPU's rows of a product.
    first, last = text.index("static bool mp_muse_encode("), None
    last = text.index("\n}\n", first) + 3
    code = text[first:last]
    # Its inputs are the ones that the other workers get, byte for byte, so they are prepared once.
    code = replace_once(code, "    bool kept = false;\n    if (once) {\n", """    int left = mp_unit_share(ctx->dev) ? mp_share_begin(ctx, op) : int(op->ne[0]);
    if (!left) return true;
    const bool pair = left < op->ne[0];
    bool kept = pair;
    if (once && !pair) {
""")
    code = replace_once(code, "    auto at = [&](size_t offset) {\n", """    ggml_metal_buffer_id scales = {nullptr, 0};
    bool fresh = false;
    if (small && !mp_scales_keep(ctx, op->src[0], scales, fresh)) scales.metal = nullptr;
    auto at = [&](size_t offset) {
        if (offset == plan.scales && scales.metal) return scales;
        if (pair && offset >= plan.inputs) return mp_share_input(offset == plan.inputs ? 6 : offset == plan.large ? 0 : offset == plan.steps ? 1 : offset == plan.sizes ? 2 : offset == plan.classes ? 3 : offset == plan.bits ? 4 : 5);
""")
    code = replace_once(code, """    start(rows, {w, at(plan.scales)});
    ggml_metal_encoder_dispatch_threadgroups(enc, dims[1]/64, 1, 1, 64, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
""", """    if (fresh && scales.metal) mp_scales_run(ctx, op->src[0], scales);
    if (!scales.metal) {
        start(rows, {w, at(plan.scales)});
        ggml_metal_encoder_dispatch_threadgroups(enc, left/64, 1, 1, 64, 1, 1);
    }
    if (fresh || !scales.metal || !kept) ggml_metal_op_concurrency_reset(ctx);
""")
    code = replace_once(code, "    start(matmul, {", """    if (small) mp_share_early(ctx, idx);
    // 256 tokens in a threadgroup, and the last ones in one of 64, 128, 192 or 256.
    const int last = dims[2]%256 ? (dims[2]%256 + 63)/64*64 : 0, full = dims[2]/256 + (last == 256);
    auto part_of = [&](int tokens) { return mp_late_pipeline(ctx, (std::string(all ? "kernel_mp_apart_wide_all_" : "kernel_mp_apart_wide_") + std::to_string(tokens)).c_str()); };
    ggml_metal_pipeline_with_params wides[2] = {};
    bool wide = small;
    for (int i = 0; wide && i < 2; ++i) if (i ? last % 256 : full) wide = (wides[i] = part_of(i ? last : 256)).pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(wides[i]) >= 128;
    if (wide) matmul = wides[full ? 0 : 1];
    start(matmul, {""")
    code = replace_once(code, "set_threadgroup_memory_size(enc, 16384, 0);", "set_threadgroup_memory_size(enc, wide ? 8192 : 16384, 0);")
    code = replace_once(code, "dispatch_threadgroups(enc, dims[1], 1, 1, 32, 1, 1)", "dispatch_threadgroups(enc, left, 1, 1, 32, 1, 1)")
    code = replace_once(code, "ggml_metal_encoder_dispatch_threadgroups(enc, tiles, dims[1]/64, 1, 128, 1, 1)", """ggml_metal_encoder_set_bytes(enc, &left, sizeof(left), 8);
    if (!wide) ggml_metal_encoder_dispatch_threadgroups(enc, tiles, left/64, 1, 128, 1, 1);
    else for (int i = 0; i < 2; ++i) if (const int span[2] = {i ? full*256 : 0, i ? last % 256 != 0 : full}; span[1]) {
        ggml_metal_encoder_set_pipeline(enc, wides[i]);
        ggml_metal_encoder_set_bytes(enc, (void *) span, sizeof(span), 9);
        ggml_metal_encoder_dispatch_threadgroups(enc, span[1], left/32, 1, 128, 1, 1);
    }
    if (pair && small) mp_share_collect(ctx);""")
    src[HOST] = text[:first] + EARLY + "static bool mp_muse_takes(const ggml_tensor * op) { mp_muse_plan plan; return mp_muse_plan_for(op, plan); }\n" + GATE.replace("getenv", "std::getenv").replace("strstr", "std::strstr").replace("strcmp", "std::strcmp") + \
        "static int mp_share_begin(ggml_metal_op_t ctx, const ggml_tensor * op);\nstatic ggml_metal_buffer_id mp_share_input(int i);\n" + code + text[last:]
    mark = "// Starts the shared rows of a product, if there are any. Returns the number of rows that are left for the GPU.\n"
    src[HOST] = replace_once(src[HOST], mark, "// The inputs of the product started last: 6 for the codes, else a place in own.\n"
                             "static ggml_metal_buffer_id mp_share_input(int i) { const auto & s = mp_share_all.open.back(); return i == 6 ? ggml_metal_buffer_id{s.a.codes, 0} : s.own(i); }\n" + mark)
    src[HOST] = replace_once(src[HOST], "\nstruct ggml_metal_op {", '\nextern "C" void * ggml_mp_scales_scratch(void * device, size_t bytes);\nextern "C" uint64_t mp_buffers_freed(void);\nstatic bool mp_scales_keep(ggml_metal_op_t ctx, const ggml_tensor * w, ggml_metal_buffer_id & at, bool & fresh);\n'
                             'static void mp_scales_run(ggml_metal_op_t ctx, const ggml_tensor * w, ggml_metal_buffer_id at);\nstatic bool mp_muse_takes(const ggml_tensor * op);\nstruct ggml_metal_op {')
    own = src[CONTEXT][src[CONTEXT].index(apart.SCRATCH):]
    own = own[:own.index("\n}\n") + 3]
    src[CONTEXT] = replace_once(src[CONTEXT], own, own + own.replace("ggml_mp_scratch", "ggml_mp_scales_scratch"))
    mark = "void ggml_metal_buffer_free(ggml_metal_buffer_t buf) {\n"
    src[m2.DEVICE] = replace_once(src[m2.DEVICE], mark, "static uint64_t mp_freed = 1;\nuint64_t mp_buffers_freed(void);\nuint64_t mp_buffers_freed(void) { return mp_freed; }\n" + mark + "    ++mp_freed;\n")
    old = '            if (!single && mp_m2_part(ctx->dev, "PAIR")) mp_pair_allow('
    text = replace_once(src[CONTEXT], old, old.replace('mp_m2_part(ctx->dev, "PAIR")', '(mp_unit_share(ctx->dev) || mp_m2_part(ctx->dev, "PAIR"))'))
    mark = "static bool mp_m2_single("
    src[CONTEXT] = replace_once(text, mark, GATE + mark)
    return src

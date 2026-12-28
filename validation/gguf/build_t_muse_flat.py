"""museFlat: dense Q4_K products of Muse Glimmer as one INT8 product for a whole row. NOT bit-exact, fast mode only.

Q4_K has a scale and a minimum for every 256 weights, so museWide has to scale the sums of every 256 columns on their own.
Here all blocks of a weight row are brought to one common INT8 scale while they are unpacked (value = d*q - m, rounded to a
multiple of the row's scale), and all columns of a token share one INT8 scale. The matrix unit then adds the whole row up in
integers, and the sum is scaled once. Both roundings are new errors: t_muse_flat.py measures them on real inputs.
PARTS cuts rows and tokens into that many pieces with scales of their own.

On the recorded inputs of Muse one scale for a weight row is good enough, but one for a token is not: 3 to 5 times the
error of museWide. SPIKES below repairs that.

Builds, all on top of fastTileChain: museFlat4, museFlat6 and museFlat8, where the number is LIMIT below. "Audit" at the end
adds one MPTRACE MUSE line for each product that uses the new path.
museFlat1 has a limit that no value of up to 65,536 can pass, so the list stays empty: plain flat, only to measure what its error does to the scores.
Result on an M5 with 10 cores: the sums are right, but the list costs far more than the scaling it saves (4 rms: 105 and 81 ms,
museWideWalk 45 and 41, plain flat 27 and 25). Dropped.
"""
from . import build_t_decode_release as release
from . import build_t_muse as muse
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

LIMITS = 4, 6, 8
LIMIT = {**{f"museFlat{n}": n for n in LIMITS}, "museFlat1": 256}
MODES = tuple(name + end for end in ("", "Audit") for name in LIMIT)
HASHES = muse.HASHES

KERNELS = r"""
#ifdef GGML_METAL_HAS_TENSOR
// The scale of each weight row (and part): the largest value that its blocks can hold becomes 127.
template<int PARTS>
kernel void kernel_mp_flat_rows(constant mp_int8_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]],
        device float * scales [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    const int blocks = a.K/256, part = blocks/PARTS;
    w += ulong(row)*blocks;
    for (int p = 0; p < PARTS; ++p) {
        float top = 1e-30f;
        for (int b = p*part; b < (p + 1)*part; ++b) {
            const float d = float(w[b].d)*(w[b].scales[0] & 63), m = float(w[b].dmin)*(w[b].scales[4] & 63);
            top = max(top, max(abs(m), abs(15*d - m)));
        }
        scales[row*PARTS + p] = top/127;
    }
}

// One threadgroup of 32 for each token. Bytes are written in the order of the packed codes: byte j of a group of 64 holds
// columns j and j + 32.
template<int PARTS>
kernel void kernel_mp_flat_inputs(constant mp_int8_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
        device char2 * out [[buffer(2)]], device float * steps [[buffer(3)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int groups = a.K/64, part = groups/PARTS;
    x += ulong(n)*a.K;
    out += ulong(n)*(a.K/2);
    for (int p = 0; p < PARTS; ++p) {
        float2 top = 0;
        for (int g = p*part; g < (p + 1)*part; ++g) top = max(top, abs(float2(x[64*g + lane], x[64*g + 32 + lane])));
        const float step = max(simd_max(max(top.x, top.y)), 1e-30f)/127, scale = 1/step;
        for (int g = p*part; g < (p + 1)*part; ++g) out[32*g + lane] = char2(clamp(rint(float2(x[64*g + lane], x[64*g + 32 + lane])*scale), -127.f, 127.f));
        if (lane == 0) steps[n*PARTS + p] = step;
    }
}

template<int PARTS>
kernel void kernel_mp_flat_matmul(constant mp_int8_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]],
        device char * x [[buffer(2)]], device const float * steps [[buffer(3)]], device float * dst [[buffer(4)]],
        device const float * scales [[buffer(5)]], threadgroup char4 * codes [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr int ROWS = 64, TOKENS = 128;
    // Neighbouring threadgroups share the tokens, so they read the same inputs at about the same time.
    const uint across = (uint(a.N) + TOKENS - 1)/TOKENS, down = uint(a.M)/ROWS, slot = tg.y*across + tg.x;
    const int ra = slot%down*ROWS, rb = slot/down*TOKENS, blocks = a.K/256, part = blocks/PARTS;
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, 256, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    const ushort row = t/2, lane = t%2;
    w += ulong(ra + row)*blocks;
    x += ulong(rb)*a.K;
    dst += ulong(rb)*a.M + ra;
    steps += rb*PARTS;
    scales += ra*PARTS;
    auto weights = tensor((threadgroup int8_t *) codes, dextents<int, 2>(256, ROWS));
    auto shape = tensor((device int8_t *) x, dextents<int, 2>(256, a.N - rb), array<int, 2>({1, a.K}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(weights), int>();
    float sum[128] = {};
    for (int p = 0; p < PARTS; ++p) {
        const float to_codes = 256/scales[row*PARTS + p];
        for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;
        for (int b = p*part; b < (p + 1)*part; ++b) {
            device const block_q4_K & from = w[b];
            // (step*q + zero)/256 is the rounded weight + 128. It stays between 1 and 255, so 16 bits are enough.
            const ushort step = ushort(rint(float(from.d)*(from.scales[0] & 63)*to_codes));
            const ushort zero = ushort(rint(128*256 + 128 - float(from.dmin)*(from.scales[4] & 63)*to_codes));
            device const uint4 * packed = (device const uint4 *)(from.qs + 64*lane);
            char4 wide[32];
            FOR_UNROLL (short v = 0; v < 16; ++v) {
                const uint four = packed[v/4][v%4];
                const ushort4 lo = (ushort4(as_type<uchar4>(four & 0x0f0f0f0fu))*step + zero) >> 8;
                const ushort4 hi = (ushort4(as_type<uchar4>((four >> 4) & 0x0f0f0f0fu))*step + zero) >> 8;
                wide[2*v]     = as_type<char4>(uchar4(lo.x, hi.x, lo.y, hi.y) ^ uchar4(128));
                wide[2*v + 1] = as_type<char4>(uchar4(lo.z, hi.z, lo.w, hi.w) ^ uchar4(128));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (short v = 0; v < 32; ++v) codes[row*64 + lane*32 + v] = wide[v];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto inputs = tensor((device int8_t *) x + b*256, dextents<int, 2>(256, a.N - rb), array<int, 2>({1, a.K}));
            mm.run(inputs, weights, c);
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < c.get_capacity(); ++i) {
            if (i >= 128 || !c.is_valid_element(i)) continue;
            auto at = c.get_multidimensional_index(i);
            if (rb + int(at[1]) < a.N) sum[i] += float(c[i])*scales[at[0]*PARTS + p]*steps[at[1]*PARTS + p];
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (i >= 128 || !c.is_valid_element(i)) continue;
        auto at = c.get_multidimensional_index(i);
        if (rb + int(at[1]) < a.N) dst[ulong(at[1])*a.M + at[0]] = sum[i];
    }
}
@INSTANCES@
#endif
"""


def flat(src, parts=(1,)):
    lines = [f'template [[host_name("kernel_mp_flat_{part}_{n}")]] kernel decltype(kernel_mp_flat_{part}<{n}>) kernel_mp_flat_{part}<{n}>;'
             for n in parts for part in ("rows", "inputs", "matmul")]
    src[MATMUL] += KERNELS.replace("@INSTANCES@", "\n".join(lines))
    return src


# "Flat with spikes". One INT8 scale per token is too coarse, because a few inputs are 20 to 130 times larger than the rest.
# Here the step covers only LIMIT times the rms of the token. A larger value keeps the largest code, 127, and the whole steps
# above it go to a list. The matrix unit multiplies the codes; normal GPU code multiplies the list by the weights that are
# already unpacked in threadgroup memory. Both sums are whole numbers, so nothing but the step rounds an input.
# At most K/LIMIT^2 values of a token can be larger than LIMIT times its rms. That bounds the list for any input.
SPIKES = r"""
#ifdef GGML_METAL_HAS_TENSOR
// a.unused is LIMIT. One threadgroup of 32 for each token; the order of the codes is the one of kernel_mp_flat_inputs.
kernel void kernel_mp_spike_inputs(constant mp_int8_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
        device char2 * out [[buffer(2)]], device float * steps [[buffer(3)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int groups = a.K/64;
    x += ulong(n)*a.K;
    out += ulong(n)*(a.K/2);
    float2 top = 0, squares = 0;
    for (int g = 0; g < groups; ++g) {
        const float2 v = float2(x[64*g + lane], x[64*g + 32 + lane]);
        top = max(top, abs(v));
        squares += v*v;
    }
    const float limit = a.unused*sqrt(simd_sum(squares.x + squares.y)/a.K);
    const float step = max(min(simd_max(max(top.x, top.y)), limit), 1e-30f)/127, scale = 1/step;
    for (int g = 0; g < groups; ++g) out[32*g + lane] = char2(clamp(rint(float2(x[64*g + lane], x[64*g + 32 + lane])*scale), -127.f, 127.f));
    if (lane == 0) steps[n] = step;
}

// One threadgroup of 32 for every 128 tokens. The entries of a block of 256 columns lie together; starts holds the first of
// each block and the end of the last. An entry: steps above the largest code << 15 | token << 8 | place of the code.
kernel void kernel_mp_spike_list(constant mp_int8_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
        device const uchar4 * codes [[buffer(2)]], device const float * steps [[buffer(3)]],
        device uint * starts [[buffer(4)]], device int * list [[buffer(5)]],
        uint tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int blocks = a.K/256, first = tile*128, tokens = min(128, a.N - first);
    const uint most = 128*uint(a.K/(a.unused*a.unused) + 1);
    starts += ulong(tile)*(blocks + 1);
    list += ulong(tile)*most;
    uint at = 0;
    for (int b = 0; b < blocks; ++b) {
        if (lane == 0) starts[b] = at;
        // Each lane looks at 8 codes of every token. Only 127 and -127 can have something above them.
        uint mine = 0;
        for (int n = 0; n < tokens; ++n) FOR_UNROLL (short h = 0; h < 2; ++h) {
            const uchar4 c = codes[ulong(first + n)*(a.K/4) + b*64 + 32*h + lane];
            const bool4 full = c == 127 || c == 129;
            if (any(full)) FOR_UNROLL (short i = 0; i < 4; ++i) if (full[i]) {
                const int place = 128*h + 4*lane + i, column = place/64*64 + place%2*32 + place%64/2;
                mine += abs(rint(x[ulong(first + n)*a.K + b*256 + column]*(1/steps[first + n]))) > 127;
            }
        }
        const uint all = simd_sum(mine);
        uint to = at + simd_prefix_exclusive_sum(mine);
        if (mine) for (int n = 0; n < tokens; ++n) FOR_UNROLL (short h = 0; h < 2; ++h) {
            const uchar4 c = codes[ulong(first + n)*(a.K/4) + b*64 + 32*h + lane];
            const bool4 full = c == 127 || c == 129;
            if (any(full)) FOR_UNROLL (short i = 0; i < 4; ++i) if (full[i]) {
                const int place = 128*h + 4*lane + i, column = place/64*64 + place%2*32 + place%64/2;
                const int q = int(rint(x[ulong(first + n)*a.K + b*256 + column]*(1/steps[first + n])));
                if (abs(q) <= 127) continue;
                if (to < most) list[to] = (q - (q > 0 ? 127 : -127))*32768 + (n << 8 | place);
                ++to;
            }
        }
        at = min(at + all, most);
    }
    if (lane == 0) starts[blocks] = at;
}

kernel void kernel_mp_spike_matmul(constant mp_int8_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]],
        device char * x [[buffer(2)]], device const float * steps [[buffer(3)]], device float * dst [[buffer(4)]],
        device const float * scales [[buffer(5)]], device const uint * starts [[buffer(6)]], device const int * list [[buffer(7)]],
        threadgroup char4 * codes [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr int ROWS = 64, TOKENS = 128;
    const uint across = (uint(a.N) + TOKENS - 1)/TOKENS, down = uint(a.M)/ROWS, slot = tg.y*across + tg.x;
    const int ra = slot%down*ROWS, rb = slot/down*TOKENS, blocks = a.K/256;
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, 256, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    const ushort row = t/2, lane = t%2;
    w += ulong(ra + row)*blocks;
    x += ulong(rb)*a.K;
    dst += ulong(rb)*a.M + ra;
    steps += rb;
    scales += ra;
    starts += ulong(rb/TOKENS)*(blocks + 1);
    list += ulong(rb/TOKENS)*(128*uint(a.K/(a.unused*a.unused) + 1));
    auto weights = tensor((threadgroup int8_t *) codes, dextents<int, 2>(256, ROWS));
    auto shape = tensor((device int8_t *) x, dextents<int, 2>(256, a.N - rb), array<int, 2>({1, a.K}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(weights), int>();
    for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;
    threadgroup const char * line = (threadgroup const char *) codes + row*256;
    int above[TOKENS] = {};         // for this row: the list times the weights, one sum for each token
    const float to_codes = 256/scales[row];
    for (int b = 0; b < blocks; ++b) {
        device const block_q4_K & from = w[b];
        const ushort step = ushort(rint(float(from.d)*(from.scales[0] & 63)*to_codes));
        const ushort zero = ushort(rint(128*256 + 128 - float(from.dmin)*(from.scales[4] & 63)*to_codes));
        device const uint4 * packed = (device const uint4 *)(from.qs + 64*lane);
        char4 wide[32];
        FOR_UNROLL (short v = 0; v < 16; ++v) {
            const uint four = packed[v/4][v%4];
            const ushort4 lo = (ushort4(as_type<uchar4>(four & 0x0f0f0f0fu))*step + zero) >> 8;
            const ushort4 hi = (ushort4(as_type<uchar4>((four >> 4) & 0x0f0f0f0fu))*step + zero) >> 8;
            wide[2*v]     = as_type<char4>(uchar4(lo.x, hi.x, lo.y, hi.y) ^ uchar4(128));
            wide[2*v + 1] = as_type<char4>(uchar4(lo.z, hi.z, lo.w, hi.w) ^ uchar4(128));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short v = 0; v < 32; ++v) codes[row*64 + lane*32 + v] = wide[v];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto inputs = tensor((device int8_t *) x + b*256, dextents<int, 2>(256, a.N - rb), array<int, 2>({1, a.K}));
        mm.run(inputs, weights, c);
        // The two threads of a row take turns, so all threads run this loop equally often.
        for (uint i = starts[b] + lane, end = starts[b + 1]; i < end; i += 2) {
            const int e = list[i];
            above[(e >> 8) & 127] += (e >> 15)*int(line[e & 255]);
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (i >= 128 || !c.is_valid_element(i)) continue;
        auto at = c.get_multidimensional_index(i);
        if (rb + int(at[1]) < a.N) dst[ulong(at[1])*a.M + at[0]] = float(c[i])*scales[at[0]]*steps[at[1]];
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (ushort n = lane; n < TOKENS; n += 2) {
        // The other thread of the row is at n ^ 1 now, so it hands over its sum for n.
        const int sum = above[n] + simd_shuffle_xor(above[n ^ 1], 1);
        if (rb + n < a.N && sum) dst[ulong(n)*a.M + row] += float(sum)*scales[row]*steps[n];
    }
}
#endif
"""


def spikes(src):
    src[MATMUL] += SPIKES
    return src


# The host side of museWide with other scratch areas and two more kernels. All scratch lies behind the output.
PLAN = r"""
struct mp_muse_plan { size_t inputs, steps, scales, starts, list, total; };
"""
AREAS = """    plan.steps = plan.inputs + GGML_PAD(size_t(ggml_nelements(x)), 256);
    plan.scales = plan.steps + GGML_PAD(size_t(x->ne[1])*sizeof(float), 256);
    plan.starts = plan.scales + GGML_PAD(size_t(w->ne[1])*sizeof(float), 256);
    const size_t tiles = (x->ne[1] + 127)/128;
    plan.list = plan.starts + GGML_PAD(tiles*(w->ne[0]/256 + 1)*sizeof(uint32_t), 256);
    // Not more than K/LIMIT^2 values of a token can be larger than LIMIT times its rms.
    plan.total = plan.list + tiles*128*(w->ne[0]/(@LIMIT@*@LIMIT@) + 1)*sizeof(int32_t);
"""
ENCODE = r"""static bool mp_muse_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    mp_muse_plan plan;
    if (!props->has_tensor || props->max_theadgroup_memory_size < 32768 || !mp_muse_plan_for(op, plan) || !mp_muse_uniform(op->src[0])) return false;
    auto inputs = mp_late_pipeline(ctx, "kernel_mp_spike_inputs"), rows = mp_late_pipeline(ctx, "kernel_mp_flat_rows_1"),
         list = mp_late_pipeline(ctx, "kernel_mp_spike_list"), matmul = mp_late_pipeline(ctx, "kernel_mp_spike_matmul");
    if (!inputs.pipeline || !rows.pipeline || !list.pipeline || !matmul.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(matmul) < 128) return false;
    int dims[4] = {int(op->src[0]->ne[0]), int(op->ne[0]), int(op->ne[1]), @LIMIT@};
    const auto dst = ggml_metal_get_buffer_id(op), w = ggml_metal_get_buffer_id(op->src[0]), x = ggml_metal_get_buffer_id(op->src[1]);
    auto at = [&](size_t offset) { auto b = dst; b.offs += offset; return b; };
    auto enc = ctx->enc;
    auto start = [&](auto & pipeline, std::initializer_list<ggml_metal_buffer_id> buffers) {
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
        int i = 1;
        for (const auto & b : buffers) ggml_metal_encoder_set_buffer(enc, b, i++);
    };
    const int tiles = (dims[2] + 127)/128;
    start(inputs, {x, at(plan.inputs), at(plan.steps)});
    ggml_metal_encoder_dispatch_threadgroups(enc, dims[2], 1, 1, 32, 1, 1);
    start(rows, {w, at(plan.scales)});
    ggml_metal_encoder_dispatch_threadgroups(enc, dims[1]/64, 1, 1, 64, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    start(list, {x, at(plan.inputs), at(plan.steps), at(plan.starts), at(plan.list)});
    ggml_metal_encoder_dispatch_threadgroups(enc, tiles, 1, 1, 32, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    start(matmul, {w, at(plan.inputs), at(plan.steps), dst, at(plan.scales), at(plan.starts), at(plan.list)});
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, tiles, dims[1]/64, 1, 128, 1, 1);
    @TRACE@
    return true;
}
"""


def host_code(limit, audit):
    code = muse.HOST_CODE
    code = replace_once(code, "struct mp_muse_plan { size_t inputs, steps, total; };\n", PLAN.lstrip())
    first, last = code.index("    plan.steps = "), code.index("    return true;\n}\nstatic size_t mp_muse_extra")
    code = code[:first] + AREAS + code[last:]
    code = code[:code.index("static bool mp_muse_encode(")] + ENCODE
    trace = r'std::fprintf(stderr, "MPTRACE MUSE %d %d %d\n", dims[0], dims[1], dims[2]);' if audit else ""
    return code.replace("@LIMIT@", str(limit)).replace("@TRACE@", trace)


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = spikes(flat(muse.repair(release.patch_sources(raw, "fastTileChain"))))
    host = replace_once(src[HOST], muse.EXTRA_HEAD, host_code(LIMIT[mode.removesuffix("Audit")], mode.endswith("Audit")) + muse.EXTRA_HEAD)
    host = replace_once(host, muse.EXTRA_BODY, muse.EXTRA_BODY.replace(" : 0;", " : mp_muse_extra(op);"))
    host = replace_once(host, muse.CALL, "    if (mp_muse_encode(ctx, op)) return 1;\n" + muse.CALL)
    src[HOST] = "#include <atomic>\n#include <initializer_list>\n#include <map>\n#include <mutex>\n#include <thread>\n#include <vector>\n" + host
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

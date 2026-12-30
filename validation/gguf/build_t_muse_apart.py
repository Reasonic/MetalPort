"""museApart: flat INT8 products for Muse, with the few very large input columns calculated on their own. NOT bit-exact, fast mode only.

One INT8 scale per token is fast, but a few inputs are 20 to 130 times larger than the rest and set that scale (see
docs/SPLASH_MUSE.md). build_t_muse_flat once kept a list of single large values. Normal GPU code multiplied them, which cost
more than it saved. Here whole columns are taken out, the same ones for all 128 tokens of a tile, so the matrix unit can do both parts:

  1. sizes    the size of each token, from every fourth group of 64 columns
  2. peaks    for each column of a tile: its largest value compared with the size of the token, as one of 512 classes
  3. pick     the highest classes that hold no more than COLUMNS columns together
  4. inputs   INT8 with one scale for a token, zero in the picked columns. The picked values go to a small 16-bit matrix
  5. matmul   the flat product plus the small one. Its weights are the INT8 values that the flat product has just unpacked

Any input gives a valid result: with the wrong columns, or none, it is that of plain flat.

  museApart      64 columns, 256 for rows of more than 8,192 columns (down), where the large values move from token to token
  museApartFew   64 columns, 128 for those long rows
  museApartAll   as Few, but rows of up to 8,192 columns take out the same columns for all tokens of a product. The large
                 values stay in the same columns there. Their weights are then collected once and not again for every tile
  museApartOnce  as All, but products of the same inputs (gate and up; query, key, value and the attention gate) prepare them
                 once. The kernels are the same, so every score must equal All's. Not run on a GPU yet

"Audit" at the end adds one MPTRACE MUSE line for each product that uses the new path, with "kept" if its inputs were ready.
Measured on the M5 on 30 December 2026, prompt of 2,048 tokens: 288, 292 and 299 tokens/s for museApart, Few and All.
Perplexity rises by 0.13 to 0.34% on two texts, see docs/SPLASH_MUSE.md.
"""
from . import build_t_decode_release as release
from . import build_t_muse as muse
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_t_muse_flat import flat

COLUMNS = {"museApart": (64, 256), "museApartFew": (64, 128), "museApartAll": (64, 128),
           "museApartOnce": (64, 128)}      # for rows of up to 8,192 columns, and for longer ones
MODES = tuple(name + end for end in ("", "Audit") for name in COLUMNS)
HASHES = muse.HASHES
CONTEXT = "ggml-metal-context.m"

KERNELS = r"""
#ifdef GGML_METAL_HAS_TENSOR
// a.unused is the most columns that are taken out, a multiple of 64. A list entry is the place of a column in the order of the
// packed codes: places 2*j and 2*j + 1 of a group of 64 hold columns j and j + 32. Unused entries are MP_APART_NONE.
#define MP_APART_NONE 0xffffffffu
#define MP_APART_COLUMN(p) ((p)/64*64 + (p)%2*32 + (p)%64/2)

// One threadgroup of 32 for each token.
kernel void kernel_mp_apart_sizes(constant mp_int8_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
        device float * sizes [[buffer(2)]], uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    x += ulong(n)*a.K;
    float total = 0;
    for (int g = 0; g < a.K/64; g += 4) total += x[64*g + lane]*x[64*g + lane] + x[64*g + 32 + lane]*x[64*g + 32 + lane];
    const float all = simd_sum(total);
    if (lane == 0) sizes[n] = all > 1e-30f ? 1/sqrt(all) : 0;
}

// One threadgroup of 32 for 256 columns of a tile of 128 tokens.
kernel void kernel_mp_apart_peaks(constant mp_int8_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
        device const float * sizes [[buffer(2)]], device ushort * classes [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int first = tg.y*128, tokens = min(128, a.N - first);
    x += ulong(first)*a.K + tg.x*256 + lane;
    classes += ulong(tg.y)*a.K + tg.x*256 + lane;
    float peak[8] = {};
    for (int n = 0; n < tokens; ++n, x += a.K) {
        const float size = sizes[first + n];
        FOR_UNROLL (short j = 0; j < 8; ++j) peak[j] = max(peak[j], abs(x[32*j])*size);
    }
    FOR_UNROLL (short j = 0; j < 8; ++j) classes[32*j] = ushort(clamp(floor(log2(max(peak[j], 1e-30f))*32) + 320, 0.f, 511.f));
}

// One threadgroup of 32 for each tile.
kernel void kernel_mp_apart_pick(constant mp_int8_args & a [[buffer(0)]], device const ushort * classes [[buffer(1)]],
        device uint * bits [[buffer(2)]], device uint * list [[buffer(3)]], threadgroup atomic_uint * counts [[threadgroup(0)]],
        uint tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int lines = a.K/32;
    const uint most = a.unused;
    classes += ulong(tile)*a.K;
    bits += ulong(tile)*lines;
    list += ulong(tile)*most;
    for (int i = lane; i < 512; i += 32) atomic_store_explicit(&counts[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < lines; ++i) atomic_fetch_add_explicit(&counts[classes[32*i + lane]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint limit = 512, total = 0;
    while (limit > 0) {
        const uint more = atomic_load_explicit(&counts[limit - 1], memory_order_relaxed);
        if (total + more > most) break;
        total += more;
        --limit;
    }
    uint at = 0;
    for (int i = 0; i < lines; ++i) {
        const uint mine = classes[32*i + lane] >= limit ? 1 : 0;
        const uint line = simd_or(mine << lane), to = at + simd_prefix_exclusive_sum(mine);
        if (lane == 0) bits[i] = line;
        if (mine) list[to] = i/2*64 + 2*lane + i%2;
        at += simd_sum(mine);
    }
    for (uint i = at + lane; i < most; i += 32) list[i] = MP_APART_NONE;
}

// One threadgroup of 32 for each token. steps: one step of the codes, and the largest picked value.
kernel void kernel_mp_apart_inputs(constant mp_int8_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
        device const uint * bits [[buffer(2)]], device const uint * list [[buffer(3)]],
        device char2 * out [[buffer(4)]], device half * large [[buffer(5)]], device float2 * steps [[buffer(6)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int groups = a.K/64;
    x += ulong(n)*a.K;
    bits += ulong(n/128)*(a.K/32);
    list += ulong(n/128)*a.unused;
    out += ulong(n)*(a.K/2);
    large += ulong(n)*a.unused;
    float top = 0, peak = 0;
    for (int g = 0; g < groups; ++g) {
        if (!(bits[2*g] >> lane & 1)) top = max(top, abs(x[64*g + lane]));
        if (!(bits[2*g + 1] >> lane & 1)) top = max(top, abs(x[64*g + 32 + lane]));
    }
    const float step = max(simd_max(top), 1e-30f)/127, scale = 1/step;
    for (int g = 0; g < groups; ++g) {
        const float2 v = float2(bits[2*g] >> lane & 1 ? 0.f : x[64*g + lane], bits[2*g + 1] >> lane & 1 ? 0.f : x[64*g + 32 + lane]);
        out[32*g + lane] = char2(clamp(rint(v*scale), -127.f, 127.f));
    }
    for (int i = lane; i < a.unused; i += 32) if (list[i] != MP_APART_NONE) peak = max(peak, abs(x[MP_APART_COLUMN(list[i])]));
    peak = max(simd_max(peak), 1e-30f);
    for (int i = lane; i < a.unused; i += 32) large[i] = list[i] == MP_APART_NONE ? half(0) : half(x[MP_APART_COLUMN(list[i])]/peak);
    if (lane == 0) steps[n] = float2(step, peak);
}

// As kernel_mp_flat_matmul with one scale for a row. apart holds the weights of the picked columns, a.unused for each row.
kernel void kernel_mp_apart_matmul(constant mp_int8_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]],
        device char * x [[buffer(2)]], device half * large [[buffer(3)]], device const float2 * steps [[buffer(4)]],
        device const uint * list [[buffer(5)]], device const float * scales [[buffer(6)]], device float * dst [[buffer(7)]],
        threadgroup char4 * codes [[threadgroup(0)]], threadgroup char * apart [[threadgroup(1)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr int ROWS = 64, TOKENS = 128;
    // Neighbouring threadgroups share the tokens, so they read the same inputs at about the same time.
    const uint across = (uint(a.N) + TOKENS - 1)/TOKENS, down = uint(a.M)/ROWS, slot = tg.y*across + tg.x;
    const int ra = slot%down*ROWS, rb = slot/down*TOKENS, blocks = a.K/256;
    const ushort row = t/2, lane = t%2;
    w += ulong(ra + row)*blocks;
    x += ulong(rb)*a.K;
    large += ulong(rb)*a.unused;
    list += ulong(rb/TOKENS)*a.unused;
    dst += ulong(rb)*a.M + ra;
    steps += rb;
    scales += ra;
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, 256, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto weights = tensor((threadgroup int8_t *) codes, dextents<int, 2>(256, ROWS));
    auto shape = tensor((device int8_t *) x, dextents<int, 2>(256, a.N - rb), array<int, 2>({1, a.K}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(weights), int>();
    for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;
    threadgroup const char * line = (threadgroup const char *) codes + row*256;
    const float to_codes = 256/scales[row];
    int next = lane;        // the two threads of a row take turns with the list, which is in the order of the blocks
    for (int b = 0; b < blocks; ++b) {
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
        for (; next < a.unused && list[next] < uint(b + 1)*256; next += 2) apart[row*a.unused + next] = line[list[next] & 255];
    }
    for (; next < a.unused; next += 2) apart[row*a.unused + next] = 0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (i >= 128 || !c.is_valid_element(i)) continue;
        auto at = c.get_multidimensional_index(i);
        if (rb + int(at[1]) < a.N) dst[ulong(at[1])*a.M + at[0]] = float(c[i])*scales[at[0]]*steps[at[1]].x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // The small product: 64 picked columns at a time, inputs in 16 bits.
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> few;
    auto part = tensor((threadgroup int8_t *) apart, dextents<int, 2>(64, ROWS), array<int, 2>({1, a.unused}));
    auto some = tensor(large, dextents<int, 2>(64, a.N - rb), array<int, 2>({1, a.unused}));
    auto s = few.template get_destination_cooperative_tensor<decltype(some), decltype(part), float>();
    for (ushort i = 0; i < s.get_capacity(); ++i) if (s.is_valid_element(i)) s[i] = 0;
    for (int k = 0; k < a.unused; k += 64) {
        auto inputs = tensor(large + k, dextents<int, 2>(64, a.N - rb), array<int, 2>({1, a.unused}));
        auto columns = tensor((threadgroup int8_t *) apart + k, dextents<int, 2>(64, ROWS), array<int, 2>({1, a.unused}));
        few.run(inputs, columns, s);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < s.get_capacity(); ++i) {
        if (i >= 128 || !s.is_valid_element(i)) continue;
        auto at = s.get_multidimensional_index(i);
        if (rb + int(at[1]) < a.N) dst[ulong(at[1])*a.M + at[0]] += s[i]*scales[at[0]]*steps[at[1]].y;
    }
}
#endif
"""


def shared(kernels):
    """The same with one set of columns for all tokens: their classes are joined, and their weights come from a pass of their own."""
    def part(name):
        first = kernels.index(f"kernel void kernel_mp_apart_{name}(")
        return kernels[first:kernels.index("\n}\n", first) + 3].replace(f"_{name}(", f"_{name}_all(", 1)

    inputs = replace_once(replace_once(part("inputs"), "    bits += ulong(n/128)*(a.K/32);\n", ""), "    list += ulong(n/128)*a.unused;\n", "")
    matmul = part("matmul")
    for old, new in (("device const uint * list [[buffer(5)]]", "device char * apart [[buffer(5)]]"),
                     (", threadgroup char * apart [[threadgroup(1)]]", ""),
                     ("    list += ulong(rb/TOKENS)*a.unused;\n", "    apart += ulong(ra)*a.unused;\n"),
                     ("    threadgroup const char * line = (threadgroup const char *) codes + row*256;\n", ""),
                     ("    int next = lane;        // the two threads of a row take turns with the list, which is in the order of the blocks\n", ""),
                     ("        for (; next < a.unused && list[next] < uint(b + 1)*256; next += 2) apart[row*a.unused + next] = line[list[next] & 255];\n", ""),
                     ("    for (; next < a.unused; next += 2) apart[row*a.unused + next] = 0;\n", ""),
                     ("tensor((threadgroup int8_t *) apart,", "tensor((device int8_t *) apart,"),
                     ("tensor((threadgroup int8_t *) apart + k,", "tensor((device int8_t *) apart + k,")):
        matmul = replace_once(matmul, old, new)
    return r"""
#ifdef GGML_METAL_HAS_TENSOR
// One threadgroup of 32 for 256 columns: the highest class of each column in any tile, in place of the first tile's.
kernel void kernel_mp_apart_join(constant mp_int8_args & a [[buffer(0)]], device ushort * classes [[buffer(1)]],
        uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    classes += tg*256 + lane;
    FOR_UNROLL (short j = 0; j < 8; ++j) {
        ushort top = 0;
        for (int tile = 0; tile < (a.N + 127)/128; ++tile) top = max(top, classes[ulong(tile)*a.K + 32*j]);
        classes[32*j] = top;
    }
}

// One threadgroup of 32 for each row of weights: the INT8 values of the picked columns, rounded as in the product.
kernel void kernel_mp_apart_weights(constant mp_int8_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]],
        device const uint * list [[buffer(2)]], device const float * scales [[buffer(3)]], device char * apart [[buffer(4)]],
        uint m [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    w += ulong(m)*(a.K/256);
    apart += ulong(m)*a.unused;
    const float to_codes = 256/scales[m];
    for (int i = lane; i < a.unused; i += 32) {
        const uint p = list[i];
        if (p == MP_APART_NONE) { apart[i] = 0; continue; }
        device const block_q4_K & from = w[p/256];
        const ushort step = ushort(rint(float(from.d)*(from.scales[0] & 63)*to_codes));
        const ushort zero = ushort(rint(128*256 + 128 - float(from.dmin)*(from.scales[4] & 63)*to_codes));
        const ushort code = from.qs[p%256/2] >> (p%2*4) & 15;
        apart[i] = char(int((code*step + zero) >> 8 & 255) - 128);
    }
}

""" + inputs + "\n" + matmul + "#endif\n"


KERNELS += shared(KERNELS)

# The areas lie behind the output. What depends on the inputs alone comes last: museApartOnce keeps that part in a buffer of its own.
PLAN = """struct mp_muse_plan { size_t scales, weights, inputs, large, steps, sizes, classes, bits, list, end, total; };
static int mp_muse_columns(const ggml_tensor * w) { return w->ne[0] > 8192 ? @LONG@ : @SHORT@; }
"""
AREAS = """    const size_t tokens = x->ne[1], tiles = (tokens + 127)/128, columns = mp_muse_columns(w);
    plan.scales = plan.inputs;
    plan.weights = plan.scales + GGML_PAD(size_t(w->ne[1])*sizeof(float), 256);
    plan.inputs = plan.weights + GGML_PAD(@ALL@ ? size_t(w->ne[1])*columns : 0, 256);
    plan.large = plan.inputs + GGML_PAD(size_t(ggml_nelements(x)), 256);
    plan.steps = plan.large + GGML_PAD(tokens*columns*2, 256);
    plan.sizes = plan.steps + GGML_PAD(tokens*2*sizeof(float), 256);
    plan.classes = plan.sizes + GGML_PAD(tokens*sizeof(float), 256);
    plan.bits = plan.classes + GGML_PAD(tiles*w->ne[0]*sizeof(uint16_t), 256);
    plan.list = plan.bits + GGML_PAD(tiles*w->ne[0]/32*sizeof(uint32_t), 256);
    plan.end = plan.list + tiles*columns*sizeof(uint32_t);
    plan.total = @ONCE@ ? plan.inputs : plan.end;
"""
# The inputs that this encoder prepared last. They stay valid until a node writes to the tensor they came from.
READY = """    struct mp_muse_ready { const ggml_tensor * x = nullptr; int from = 0; ggml_metal_buffer_id at = {nullptr, 0}; } mp_ready;
"""
LATE = "    std::vector<const ggml_tensor *> mp_late;     // skipped nodes\n"
KEEP = """    bool kept = false;
    if (once) {
        auto & ready = ctx->mp_ready;
        const auto * x = op->src[1];
        kept = ready.x == x;
        for (int i = ready.from + 1; kept && i < idx; ++i) kept = mp_apart(ctx->node(i), x);
        if (!kept) {
            // An earlier product may still read the buffer. Another encoder waits by itself, Metal tracks this buffer.
            if (ready.x) ggml_metal_op_concurrency_reset(ctx);
            ready = {};
            const ggml_metal_buffer_id own = {ggml_mp_muse_scratch(ggml_metal_device_get_obj(ctx->dev), plan.end - plan.inputs), 0};
            if (!own.metal) return false;
            ready.x = x; ready.from = idx; ready.at = own;
        }
    }
"""
SCRATCH = "void * ggml_mp_scratch(void * device, size_t bytes) {\n"
ENCODE = r"""static bool mp_muse_encode(ggml_metal_op_t ctx, const ggml_tensor * op, int idx) {
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    mp_muse_plan plan;
    if (!props->has_tensor || props->max_theadgroup_memory_size < 32768 || !mp_muse_plan_for(op, plan) || !mp_muse_uniform(op->src[0])) return false;
    const bool all = @ALLOP@;     // the same columns for all tokens
    const bool once = @ONCEOP@;    // and one preparation for all products of the same inputs
    auto sizes = mp_late_pipeline(ctx, "kernel_mp_apart_sizes"), peaks = mp_late_pipeline(ctx, "kernel_mp_apart_peaks"),
         pick = mp_late_pipeline(ctx, "kernel_mp_apart_pick"), inputs = mp_late_pipeline(ctx, all ? "kernel_mp_apart_inputs_all" : "kernel_mp_apart_inputs"),
         rows = mp_late_pipeline(ctx, "kernel_mp_flat_rows_1"), matmul = mp_late_pipeline(ctx, all ? "kernel_mp_apart_matmul_all" : "kernel_mp_apart_matmul"),
         join = mp_late_pipeline(ctx, "kernel_mp_apart_join"), weights = mp_late_pipeline(ctx, "kernel_mp_apart_weights");
    for (auto * p : {&sizes, &peaks, &pick, &inputs, &rows, &matmul, &join, &weights}) if (!p->pipeline) return false;
    if (ggml_metal_pipeline_max_theads_per_threadgroup(matmul) < 128) return false;
@KEEP@    int dims[4] = {int(op->src[0]->ne[0]), int(op->ne[0]), int(op->ne[1]), mp_muse_columns(op->src[0])};
    const auto dst = ggml_metal_get_buffer_id(op), w = ggml_metal_get_buffer_id(op->src[0]), x = ggml_metal_get_buffer_id(op->src[1]);
    auto at = [&](size_t offset) {
        const bool shared = once && offset >= plan.inputs;
        auto b = shared ? ctx->mp_ready.at : dst;
        b.offs += shared ? offset - plan.inputs : offset;
        return b;
    };
    auto enc = ctx->enc;
    auto start = [&](auto & pipeline, std::initializer_list<ggml_metal_buffer_id> buffers) {
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
        int i = 1;
        for (const auto & b : buffers) ggml_metal_encoder_set_buffer(enc, b, i++);
    };
    const int tiles = (dims[2] + 127)/128;
    if (!kept) {
        start(sizes, {x, at(plan.sizes)});
        ggml_metal_encoder_dispatch_threadgroups(enc, dims[2], 1, 1, 32, 1, 1);
    }
    start(rows, {w, at(plan.scales)});
    ggml_metal_encoder_dispatch_threadgroups(enc, dims[1]/64, 1, 1, 64, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    if (!kept) {
        start(peaks, {x, at(plan.sizes), at(plan.classes)});
        ggml_metal_encoder_dispatch_threadgroups(enc, dims[0]/256, tiles, 1, 32, 1, 1);
        ggml_metal_op_concurrency_reset(ctx);
        if (all) {
            start(join, {at(plan.classes)});
            ggml_metal_encoder_dispatch_threadgroups(enc, dims[0]/256, 1, 1, 32, 1, 1);
            ggml_metal_op_concurrency_reset(ctx);
        }
        start(pick, {at(plan.classes), at(plan.bits), at(plan.list)});
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 2048, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, all ? 1 : tiles, 1, 1, 32, 1, 1);
        ggml_metal_op_concurrency_reset(ctx);
        start(inputs, {x, at(plan.bits), at(plan.list), at(plan.inputs), at(plan.large), at(plan.steps)});
        ggml_metal_encoder_dispatch_threadgroups(enc, dims[2], 1, 1, 32, 1, 1);
    }
    if (all) {
        start(weights, {w, at(plan.list), at(plan.scales), at(plan.weights)});
        ggml_metal_encoder_dispatch_threadgroups(enc, dims[1], 1, 1, 32, 1, 1);
    }
    ggml_metal_op_concurrency_reset(ctx);
    start(matmul, {w, at(plan.inputs), at(plan.large), at(plan.steps), at(all ? plan.weights : plan.list), at(plan.scales), dst});
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
    if (!all) ggml_metal_encoder_set_threadgroup_memory_size(enc, 64*dims[3], 1);
    ggml_metal_encoder_dispatch_threadgroups(enc, tiles, dims[1]/64, 1, 128, 1, 1);
    @TRACE@
    return true;
}
"""


def host_code(columns, audit, all=False, once=False):
    """The host side of museWide with other scratch areas and kernels."""
    code = replace_once(muse.HOST_CODE, "struct mp_muse_plan { size_t inputs, steps, total; };\n", PLAN)
    first, last = code.index("    plan.steps = "), code.index("    return true;\n}\nstatic size_t mp_muse_extra")
    code = code[:first] + AREAS + code[last:code.index("static bool mp_muse_encode(")] + ENCODE
    trace = r'std::fprintf(stderr, "MPTRACE MUSE %d %d %d%s\n", dims[0], dims[1], dims[2], kept ? " kept" : "");' if audit else ""
    short = "->ne[0] <= 8192"
    for mark, text in (("KEEP", KEEP if once else "    const bool kept = false;\n"), ("SHORT", str(columns[0])), ("LONG", str(columns[1])), ("TRACE", trace),
                       ("ALL", "w" + short if all else "false"), ("ALLOP", "op->src[0]" + short if all else "false"),
                       ("ONCE", "w" + short if once else "false"), ("ONCEOP", "all" if once else "false")):
        code = code.replace(f"@{mark}@", text)
    return 'extern "C" void * ggml_mp_muse_scratch(void * device, size_t bytes);\n' + code if once else code


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    name = mode.removesuffix("Audit")
    once = name == "museApartOnce"
    src = flat(muse.repair(release.patch_sources(raw, "fastTileChain")))
    src[MATMUL] += KERNELS
    host = replace_once(src[HOST], muse.EXTRA_HEAD, host_code(COLUMNS[name], mode.endswith("Audit"), once or name == "museApartAll", once) + muse.EXTRA_HEAD)
    host = replace_once(host, muse.EXTRA_BODY, muse.EXTRA_BODY.replace(" : 0;", " : mp_muse_extra(op);"))
    host = replace_once(host, muse.CALL, "    if (mp_muse_encode(ctx, op, idx)) return 1;\n" + muse.CALL)
    if once:
        host = replace_once(host, LATE, READY + LATE)
        # A second buffer like the one other kernels use for a single operation: these inputs must outlive several.
        own = src[CONTEXT][src[CONTEXT].index(SCRATCH):]
        own = own[:own.index("\n}\n") + 3]
        src[CONTEXT] = replace_once(src[CONTEXT], own, own + own.replace("ggml_mp_scratch", "ggml_mp_muse_scratch"))
    src[HOST] = "#include <atomic>\n#include <initializer_list>\n#include <map>\n#include <mutex>\n#include <thread>\n#include <vector>\n" + host
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

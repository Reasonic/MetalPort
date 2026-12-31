"""m4Half: checks of up to 16 drafted tokens on Macs without a GPU matrix unit, with inputs in 16 bits. NOT bit-exact, fast mode only.

The kernels of build_t_m4_checks need the sum of the inputs of every 64 or 128 columns, and every SIMD group calculated it again, with three shuffles.
Here one pass over the inputs, before the product, writes them as FP16 with a factor for each token, like build_t_unit_rows does for the M5, and
their sums over 256 columns. Then the product reads half the bytes, never shuffles, and applies a scale once for a whole block. The weights stay exact.
The same pass can take the norms, sums and activations before the product, as on the M5. That made steps 0.6 to 0.8 ms longer here, so it is off.

M4 Max with 32 GPU cores, macOS 26, ms for a product alone, before and now, without the pass over the inputs:
  rows of tokens     16               8
  6656 x 19968   0.449  0.374    0.232  0.207
  19968 x 6656   0.489  0.378    0.240  0.210
  6656 x 4096    0.112  0.084    0.057  0.056
32 or 64 rows of weights for a SIMD group instead of 16 were slower. Only for weights in the order of build_t_compact.
In the engine, 31 December 2026: steps with checks of mostly 8 rows take 61 instead of 64 ms, and checks of 16 rows pay off more often. Twelve texts of
256 tokens after each other: 73.8 -> 78.2 tokens/s, one round, 11 of 12 answers the same.
Perplexity against stock, 4 pieces of 4,096 tokens, 8 / 16 rows at a time: documents +0.020% +- 0.018 / +0.020% +- 0.018, code -0.002% +- 0.003 /
-0.004% +- 0.003, the same best token in at least 99.94% of places.
MP_HALF_ROWS=0 turns it off, MP_HALF_ROWS=2 also takes the norms and activations.
"""
from . import build_t_unit_rows as unit
from .build_moe import replace_once
from .build_prefill import HOST
from .build_t_muse_rows import KERNELS as FEW

SPANS = 128             # at most 32,768 columns
ROOM = 2*32768*16       # bytes for the inputs of 16 tokens


def preparing():
    """The passes of build_t_unit_rows over the inputs, which also write the sums here."""
    text = unit.KERNELS
    text = text[text.index("// The inputs in 16 bits, one threadgroup"):text.index("// SG SIMD groups in a threadgroup, each with TILES")]
    text = text.replace("mp_unit_", "mp_half_")
    text = replace_once(text, "device float * steps [[buffer(3)]],", "device float * steps [[buffer(3)]], device float * sums [[buffer(8)]],")
    text = replace_once(text, "device float * steps [[buffer(7)]],", "device float * steps [[buffer(7)]], device float * sums [[buffer(8)]],")
    text = text.replace("{\n    x += ulong(n)*a.K;", "{\n    threadgroup float share[8*SPANS];\n    x += ulong(n)*a.K;")
    # Metal before macOS 26 has no lambda expressions, so the two become a function and a macro.
    first, end = text.index("    // The sum of squares of all threads"), text.index("    float norm = 1, top = 0;\n")
    body = text[first:end]
    text = text[:first] + text[end:]
    body = replace_once(replace_once(body, "    const auto all = [&](float squares, float top) {\n", "static float2 mp_half_all(float squares, float top, threadgroup float2 * parts, ushort lane, ushort sg) {\n"), "    };\n", "}\n")
    text = replace_once(text, "template<short FROM>\nkernel void kernel_mp_half_gather(", body + "template<short FROM>\nkernel void kernel_mp_half_gather(")
    text = text.replace(" all(squares, top)", " mp_half_all(squares, top, parts, lane, sg)").replace(" all(0, top)", " mp_half_all(0, top, parts, lane, sg)")
    first = text.index("    const auto value = [&](int i) { return ")
    end = text.index("; };\n", first)
    text = text[:first] + "#define MP_VALUE(i) (" + text[first + len("    const auto value = [&](int i) { return "):end] + ")\n" + text[end + 5:]
    text = text.replace("abs(value(i))", "abs(MP_VALUE(i))").replace("half(value(i)*scale)", "half(MP_VALUE(i)*scale)")
    text = replace_once(text, "template [[host_name(\"kernel_mp_half_gather_1\")]]", "#undef MP_VALUE\ntemplate [[host_name(\"kernel_mp_half_gather_1\")]]")
    last = "    if (id == 0) steps[n] = step;\n"
    for old in ("half(x[i]*scale)", "half(MP_VALUE(i)*scale)"):
        text = replace_once(text, f"    for (int i = id; i < a.K; i += 256) out[i] = {old};\n" + last,
                            f"    for (int i = id; i < a.K; i += 256) {{\n        const half v = {old};\n        out[i] = v;\n        const float s = simd_sum(float(v));\n        if (lane == 0) share[sg*SPANS + i/256] = s;\n    }}\n" + last +
                            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n    if (id < a.K/256) {\n        float s = 0;\n        FOR_UNROLL (ushort i = 0; i < 8; ++i) s += share[i*SPANS + id];\n        sums[n*(a.K/256) + id] = s;\n    }\n")
    assert text.count("threadgroup float share") == 2
    return "\nstruct mp_half_args { int K, M, N, add; };\n" + text.replace("SPANS", str(SPANS))


KERNELS = r"""
// 16 rows of weights and 8*RT of tokens. A SIMD group takes every groups-th block of 256 columns, the parts are added at the end.
// The FP16 numbers are 8 + code/2, see build_t_m4_checks.
template<short RT>
kernel void kernel_mp_half_rows(constant mp_half_args & a [[buffer(0)]], device const uchar * weights [[buffer(1)]], device const half * inputs [[buffer(2)]],
        device float * dst [[buffer(3)]], device const float * more [[buffer(4)]], device const float * steps [[buffer(5)]], device const float * sums [[buffer(6)]],
        threadgroup float * part [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
        ushort groups [[simdgroups_per_threadgroup]]) {
    constexpr short NT = 2;
    const short fm = mul_mv_mma_lane_fm(lane), fn = mul_mv_mma_lane_fn(lane);
    const int blocks = a.K/256;
    device const uchar * w[NT]; device const half4 * x[RT][2]; device const float * all[RT][2];
    FOR_UNROLL (short t = 0; t < NT; ++t) w[t] = weights + ulong(min(int(tg)*8*NT + 8*t + fm, a.M - 1))*(blocks*132);
    FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) {
        const int n = min(8*r + fn + e, a.N - 1);
        x[r][e] = (device const half4 *) (inputs + ulong(n)*a.K) + fm; all[r][e] = sums + n*blocks;
    }
    float acc[RT][NT][2] = {};
    for (int b = sg; b < blocks; b += groups) {
        simdgroup_float8x8 sum[NT][RT];
        FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short t = 0; t < NT; ++t) sum[t][r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short c = 0; c < 4; ++c) {
            const int at = 4*b + c;
            simdgroup_half8x8 in[RT][8];
            FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short h = 0; h < 2; ++h) FOR_UNROLL (short e = 0; e < 2; ++e) {
                const half4 v = x[r][e][16*at + 8*h];
                FOR_UNROLL (short s = 0; s < 4; ++s) in[r][4*h + s].thread_elements()[e] = v[s];
            }
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const ushort4 q = *(device const ushort4 *)(w[t] + 32*at + 4*fn);
                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    const uint two = as_type<uint>(s < 2 ? q.xz : q.yw);
                    const uint low = s%2 ? two >> 2 : two << 6, high = s%2 ? two >> 6 : two << 2;
                    simdgroup_half8x8 l, u;
                    const half2 p = as_type<half2>((low & 0x03c003c0u) | 0x48004800u), o = as_type<half2>((high & 0x03c003c0u) | 0x48004800u);
                    l.thread_elements()[0] = p.x; l.thread_elements()[1] = p.y; u.thread_elements()[0] = o.x; u.thread_elements()[1] = o.y;
                    FOR_UNROLL (short r = 0; r < RT; ++r) { simdgroup_multiply_accumulate(sum[t][r], l, in[r][s], sum[t][r]); simdgroup_multiply_accumulate(sum[t][r], u, in[r][4 + s], sum[t][r]); }
                }
            }
        }
        float2 of[RT];
        FOR_UNROLL (short r = 0; r < RT; ++r) of[r] = float2(all[r][0][b], all[r][1][b]);
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float2 scale = float2(((device const half2 *) (w[t] + blocks*128))[b]);
            const float rest = -16*scale.x - scale.y;
            FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) acc[r][t][e] = fma(2*scale.x, sum[t][r].thread_elements()[e], fma(rest, of[r][e], acc[r][t][e]));
        }
    }
    FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short t = 0; t < NT; ++t) FOR_UNROLL (short e = 0; e < 2; ++e) part[((sg*RT + r)*NT + t)*64 + 2*lane + e] = acc[r][t][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = sg*32 + lane; i < RT*NT*64; i += groups*32) {
        float s = 0;
        for (short g = 0; g < groups; ++g) s += part[g*(RT*NT*64) + i];
        const short l = i%64/2;
        const int m = int(tg)*8*NT + i/64%NT*8 + mul_mv_mma_lane_fm(l), n = i/(NT*64)*8 + mul_mv_mma_lane_fn(l) + i%2;
        if (m >= a.M || n >= a.N) continue;
        const ulong to = ulong(n)*a.M + m;
        dst[to] = a.add ? s*steps[n] + more[to] : s*steps[n];
    }
}
template [[host_name("kernel_mp_half_rows_1")]] kernel decltype(kernel_mp_half_rows<1>) kernel_mp_half_rows<1>;
template [[host_name("kernel_mp_half_rows_2")]] kernel decltype(kernel_mp_half_rows<2>) kernel_mp_half_rows<2>;
"""
TAKES = r"""// Products of build_t_m4_half. 0: off, 1: products only, 2: also what is before them.
static int mp_half_level(ggml_metal_op_t ctx) {
    static const char * set = std::getenv("MP_HALF_ROWS"), * unit = std::getenv("MP_M2_UNIT");
    if (ggml_metal_device_get_props(ctx->dev)->has_tensor || !unit || std::strcmp(unit, "1")) return 0;
    return set ? std::atoi(set) : 1;
}
extern "C" bool mp_compact_checks(ggml_metal_library_t lib, const ggml_tensor * op);
static bool mp_half_takes(ggml_metal_op_t ctx, const ggml_tensor * op) {
    if (!mp_half_level(ctx) || op->op != GGML_OP_MUL_MAT || op->src[1]->ne[1] < 2 || op->src[1]->ne[1] > 16 || !ggml_metal_op_mul_mat_use_mma(op) || !mp_compact_checks(ctx->lib, op) || ggml_get_src_scale(op, 0)) return false;
    const auto * w = op->src[0], * x = op->src[1];
    if (w->ne[0] < 1024 || w->ne[0] > 32768 || !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op)) return false;
    for (const char * name : {"kernel_mp_half_inputs", "kernel_mp_half_rows_1", "kernel_mp_half_rows_2"}) {
        auto p = mp_late_pipeline(ctx, name);
        if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 256) return false;
    }
    return true;
}
// Four places in turn: the inputs, a factor for each token, then the sums.
static bool mp_half_place(ggml_metal_op_t ctx, ggml_metal_buffer_id & half, ggml_metal_buffer_id & steps, ggml_metal_buffer_id & sums) {
    constexpr size_t place = ROOM + 256 + 16*SPANS*4;
    half = {ggml_mp_unit_scratch(ggml_metal_device_get_obj(ctx->dev), 4*place), ctx->mp_unit_own.size()%4*place};
    steps = sums = half;
    steps.offs += ROOM; sums.offs += ROOM + 256;
    return half.metal != nullptr;
}
"""
RUN = r"""// Returns the number of nodes done, or 0.
static int mp_half_encode(ggml_metal_op_t ctx, int idx) {
    const auto * op = ctx->node(idx);
    if (!mp_half_takes(ctx, op)) return 0;
    const auto * w = op->src[0], * x = op->src[1];
    struct { int K, M, N, add; } args = {int(w->ne[0]), int(w->ne[1]), int(x->ne[1]), 0};
    auto enc = ctx->enc;
    ggml_metal_buffer_id half, steps, sums;
    if (const auto * own = mp_unit_find(ctx, x)) { half = own->half; steps = own->steps; sums = steps; sums.offs += 256; }
    else {
        if (!mp_half_place(ctx, half, steps, sums)) return 0;
        ggml_metal_op_concurrency_reset(ctx);
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_half_inputs"));
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x), 1);
        ggml_metal_encoder_set_buffer(enc, half, 2);
        ggml_metal_encoder_set_buffer(enc, steps, 3);
        ggml_metal_encoder_set_buffer(enc, sums, 8);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 32, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, args.N, 1, 1, 32, 8, 1);
        ggml_metal_op_concurrency_reset(ctx);
        ctx->mp_unit_own.push_back({x, half, steps});
    }
    const int fused = ggml_metal_op_try_fusion(ctx, idx, GGML_METAL_FUSION_MUL_MAT_ADD), rt = args.N > 8 ? 2 : 1;
    const ggml_tensor * dst = op, * more = op;
    if (fused > 1) { dst = ctx->node(idx + fused - 1); more = dst->src[0] == op ? dst->src[1] : dst->src[0]; args.add = 1; }
    auto rows = mp_late_pipeline(ctx, rt == 2 ? "kernel_mp_half_rows_2" : "kernel_mp_half_rows_1");
    int groups = args.M <= 1024 ? 32 : args.M <= 6144 ? 16 : 8;
    while (groups*32 > ggml_metal_pipeline_max_theads_per_threadgroup(rows) || groups > args.K/256) groups /= 2;
    ggml_metal_encoder_set_pipeline(enc, rows);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, mp_compact_place(w), 1);
    ggml_metal_encoder_set_buffer(enc, half, 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(dst), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(more), 4);
    ggml_metal_encoder_set_buffer(enc, steps, 5);
    ggml_metal_encoder_set_buffer(enc, sums, 6);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, groups*rt*2*256, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, (args.M + 15)/16, 1, 1, 32, groups, 1);
    return fused;
}
"""


def apply(src):
    """After build_t_unit_rows, whose search for nodes before a product works here too."""
    src = {**src, FEW: src[FEW] + preparing() + KERNELS}
    text = src[HOST]
    mark = "// Whether mp_unit_encode takes this product."
    text = replace_once(text, mark, TAKES.replace("ROOM", str(ROOM)).replace("SPANS", str(SPANS)) + mark)
    old = "static bool mp_unit_takes(ggml_metal_op_t ctx, const ggml_tensor * op, bool & small) {\n"
    text = replace_once(text, old, old + "    if (mp_half_takes(ctx, op)) return true;\n")
    # The search: another chip, other kernels, another buffer.
    first = text.index("static int mp_unit_gather(ggml_metal_op_t ctx, int idx) {\n")
    last = text.index("\n}\n", first) + 3
    code = text[first:last]
    code = replace_once(code, "    if (!ctx->use_fusion() || !ggml_metal_device_get_props(ctx->dev)->has_tensor || ", "    const bool m4 = mp_half_level(ctx) > 1;\n    if (!ctx->use_fusion() || !(m4 || ggml_metal_device_get_props(ctx->dev)->has_tensor) || ")
    code = replace_once(code, '("kernel_mp_unit_gather_" + ', '((m4 ? "kernel_mp_half_gather_" : "kernel_mp_unit_gather_") + ')
    code = replace_once(code, "    if (!half.metal) return 0;\n    auto steps = half;\n    steps.offs += place - 256;\n",
                        "    auto steps = half, sums = half;\n    steps.offs += place - 256;\n    if (m4 ? !mp_half_place(ctx, half, steps, sums) : !half.metal) return 0;\n")
    code = replace_once(code, "    ggml_metal_encoder_set_buffer(enc, steps, 7);\n", "    ggml_metal_encoder_set_buffer(enc, steps, 7);\n    if (m4) ggml_metal_encoder_set_buffer(enc, sums, 8);\n")
    text = text[:first] + code + text[last:]
    mark = "int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {\n    ggml_tensor * op = ctx->node(idx);\n"
    src[HOST] = replace_once(text, mark, RUN + mark + "    if (const int done = mp_half_encode(ctx, idx)) return done;\n")
    return src

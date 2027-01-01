"""Cheaper experts for checks of 2 to 8 rows of Qwen4 in fast mode, measured on an M4 Max, and of 6 to 8 rows on an M5. MP_M2_NO=EXPERTS turns it off.

The older kernels go through an expert's weights once for every row of text that chose it. Here two rows share a pass, and so the unpacking.
The same weights are read, in the same order. Inputs, the values between gate/up and down, and products are FP16. FP32 adds them up after every 4
products in gate/up and every 16 in down. Error of a layer's result on real text, calculated with real weights: 6.7e-4 (median). It was 1.4e-3
with codes 0 to 15 in down, whose offset cancels most of a large sum, and sums of 16 in gate/up; the better order costs no time.
Everything in FP32 took 0.3 ms more at 8 rows, 1.2 ms with FP32 values in between.
What decided (M4 Max, kernels alone, experts chosen on real text, 8 rows: 9.9 -> 7.7 ms, reading alone 6.7):
- Prices in FP32 multiply-adds: looking up 32 bits 5.5, a byte to FP16 0.5, to FP32 3.9. So one look gives two values, and Q4_K needs no table.
- Three or four rows in a pass saved nothing more at the mix of real text. The loop over the rows of weights must not be unrolled.
FP16 ends at 65504. Largest measured on code, prose, Thai and JSON: inputs 19, values between gate/up and down 49,740 (JSON), which times a code of
15 is far too much. So inputs are divided by 16, which is safe up to 515 whatever the weights are, and the values in between by 256. Those are exact
up to 69,632 and stop there, so down cannot reach infinity. Dividing costs nothing: the error is 2.1e-4 of an expert's values, with 1 as with 256.
"""
from metalport.gguf.build_moe import replace_once
from .build_fusion_v5 import HEADER, TABLE
from .build_prefill import HOST

MATVEC = "kernels/mul_mv.metal"

SHADER = """
// Experts for a few rows of text, see build_t_qwen4_experts.py. A byte holds the codes of two columns, and one look into this table gives both values.
#define MP_ROW(b) half2(-127,b)/128,half2(-104,b)/128,half2(-83,b)/128,half2(-65,b)/128,half2(-49,b)/128,half2(-35,b)/128,half2(-22,b)/128,half2(-10,b)/128,half2(1,b)/128,half2(13,b)/128,half2(25,b)/128,half2(38,b)/128,half2(53,b)/128,half2(69,b)/128,half2(89,b)/128,half2(113,b)/128
constant half2 mp_few_iq4[256] = {MP_ROW(-127),MP_ROW(-104),MP_ROW(-83),MP_ROW(-65),MP_ROW(-49),MP_ROW(-35),MP_ROW(-22),MP_ROW(-10),MP_ROW(1),MP_ROW(13),MP_ROW(25),MP_ROW(38),MP_ROW(53),MP_ROW(69),MP_ROW(89),MP_ROW(113)};
#undef MP_ROW
#define MP_FEW_ROWS _Pragma("clang loop unroll(disable)") for (short r = 0; r < 4; ++r)      // unrolled, it is slower
// The values of four bytes: first those of the low halves, then those of the high halves.
struct mp_few_values { half4 low, high; };
inline mp_few_values mp_few_take(uint bytes) {
    const ushort2 even = as_type<ushort2>(bytes & 0x00ff00ffu), odd = as_type<ushort2>((bytes >> 8) & 0x00ff00ffu);
    const half2 a = mp_few_iq4[even.x], b = mp_few_iq4[odd.x], c = mp_few_iq4[even.y], d = mp_few_iq4[odd.y];
    return {half4(a.x, b.x, c.x, d.x), half4(a.y, b.y, c.y, d.y)};
}
// Places with the same expert work in pairs: the first of a pair does both, the second has nothing to do. n is 0, 1 or 2.
struct mp_few_users { uint at[2]; short n; int expert; };
inline mp_few_users mp_few_find(device const int * ids, constant uint2 & dims, uint place, ushort lane) {     // dims: places, and how far apart the rows of ids are
    mp_few_users m; m.n = 0; m.at[0] = m.at[1] = place; m.expert = ids[(place/8)*dims.y + place%8];
    const uint far = lane + 32u;
    const bool low = lane < dims.x && ids[(lane/8)*dims.y + lane%8] == m.expert, high = far < dims.x && ids[(far/8)*dims.y + far%8] == m.expert;
    const uint2 same = simd_sum(uint2(low, high) << uint(lane));
    const uint mine = (1u << (place & 31)) - 1;
    const uint2 before = place < 32 ? uint2(same.x & mine, 0) : uint2(same.x, same.y & mine);
    if (m.expert < 0 || ((popcount(before.x) + popcount(before.y)) & 1)) return m;
    uint2 after = same ^ before;
    if (place < 32) after.x &= after.x - 1; else after.y &= after.y - 1;          // without this place itself
    m.n = after.x || after.y ? 2 : 1;
    if (m.n == 2) m.at[1] = after.x ? ctz(after.x) : 32 + ctz(after.y);
    return m;
}
// Gate and up (IQ4_XS, 2048 -> 512) with SwiGLU: 4 rows of both for M rows of text. Each lane has 16 columns of every 512.
// A block of 256 columns is 17 pairs of 32 bits: the factor and the scales, then two pairs for every 32 columns.
template<short M> inline void mp_few_glu(device const uint2 * gate, device const uint2 * up, device const float4 * x, device half * out, thread const uint * at, uint row, ushort lane) {
    const short j = (lane%16)/2, side = lane%2; const ushort low = 4*j, high = 12 + 2*j;
    float2 sum[4*M]; FOR_UNROLL (short i = 0; i < 4*M; ++i) sum[i] = 0;
    uint from[M]; FOR_UNROLL (short m = 0; m < M; ++m) from[m] = (at[m]/8)*512 + (lane/16)*64 + j*8 + side*2;
    uint block = (row*8 + lane/16)*17;
    for (short b = 0; b < 4; ++b) {
        half4 y[M][4];
        FOR_UNROLL (short m = 0; m < M; ++m) {
            FOR_UNROLL (short i = 0; i < 4; ++i) y[m][i] = half4(x[from[m] + i%2 + i/2*4]*(1/16.0f));
            from[m] += 128;
        }
        MP_FEW_ROWS {
            const uint first = block + r*136;
            float2 scale, part[M];
            FOR_UNROLL (short g = 0; g < 2; ++g) {
                device const uint2 * w = g ? up : gate;
                const uint2 head = w[first], code = w[first + 1 + 2*j + side];
                scale[g] = float(as_type<half2>(head.x).x)*float(short(((head.y >> low) & 15) | ((head.x >> high) & 48)) - 32);
                const mp_few_values a = mp_few_take(code.x), c = mp_few_take(code.y);
                FOR_UNROLL (short m = 0; m < M; ++m) part[m][g] = float(dot(a.low, y[m][0])) + float(dot(c.low, y[m][1])) + float(dot(a.high, y[m][2])) + float(dot(c.high, y[m][3]));
            }
            FOR_UNROLL (short m = 0; m < M; ++m) sum[r*M + m] = fma(scale, part[m], sum[r*M + m]);
        }
        block += 34;
    }
    float2 v = 0;
    FOR_UNROLL (short i = 0; i < 4*M; ++i) { const float2 whole = simd_sum(sum[i]); v = select(v, whole, lane == i); }
    v *= 128*16.0f;
    if (lane < 4*M) out[at[lane%M]*512 + row + lane/M] = half(clamp(v.x/(1 + exp(-v.x))*v.y*(1/@KEEP@.0f), -272.0f, 272.0f));      // 16 times this times a code of 15 still fits
}
kernel void kernel_mp_few_glu(constant uint2 & dims [[buffer(0)]], device const char * gate [[buffer(1)]], device const char * up [[buffer(2)]],
        device const float4 * x [[buffer(3)]], device half * out [[buffer(4)]], device const int * ids [[buffer(5)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const mp_few_users m = mp_few_find(ids, dims, tg.y, lane); if (!m.n) return;
    const ulong skip = ulong(m.expert)*(512*1088);
    device const uint2 * g = (device const uint2 *) (gate + skip), * u = (device const uint2 *) (up + skip);
    if (m.n == 1) mp_few_glu<1>(g, u, x, out, m.at, tg.x*4, lane); else mp_few_glu<2>(g, u, x, out, m.at, tg.x*4, lane);
}
// Down (Q4_K, 512 -> 2048). 16 lanes share a row of weights, each has 32 columns. A block of 256 columns is 9 times 128 bits: factors and scales, then the codes.
template<short M> inline void mp_few_down(device const uint4 * w, device const half4 * x, device float * out, thread const uint * at, uint row, ushort lane) {
    const short l = lane%16, part = l/2, side = l%2, part4 = part%4; const ushort shift = 16*(part4%2); const bool high = part4 > 1;
    half4 y[M][8]; float2 total[M];
    FOR_UNROLL (short m = 0; m < M; ++m) {
        const uint from = at[m]*128 + part*16 + side*4; float4 a = 0, b = 0;
        FOR_UNROLL (short i = 0; i < 4; ++i) { y[m][i] = x[from + i]; y[m][4 + i] = x[from + 8 + i]; a += float4(y[m][i]); b += float4(y[m][4 + i]); }
        total[m] = float2(dot(a, float4(1)), dot(b, float4(1)));
    }
    float sum[4*M]; const uint first = (row*2 + part/4)*9;
    MP_FEW_ROWS {
        const uint4 head = w[first + r*18], code = w[first + r*18 + 1 + 2*part4 + side];
        half2 s[M]; FOR_UNROLL (short m = 0; m < M; ++m) s[m] = 0;
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            const uint2 c = uint2(code[i], code[i] >> 8);           // the code becomes the fraction of an FP16 number from 1024 on; then -8 to 7
            const half4 a = as_type<half4>((c & 0x000f000fu) | 0x64006400u) - 1032, b = (as_type<half4>((c & 0x00f000f0u) | 0x64006400u) - 1152)/16;
            FOR_UNROLL (short m = 0; m < M; ++m) { s[m].x += dot(a.xzyw, y[m][i]); s[m].y += dot(b.xzyw, y[m][4 + i]); }
        }
        const uint3 t = head.yzw >> shift;              // six bits each: the scale and the smallest value of both groups of 32 columns
        const uint scales = high ? (t.z & 0x0f0fu) | ((t.x >> 2) & 0x3030u) : t.x & 0x3f3fu, least = high ? ((t.z >> 4) & 0x0f0fu) | ((t.y >> 2) & 0x3030u) : t.y & 0x3f3fu;
        const float2 d = @KEEP@*float2(as_type<half2>(head.x)), by = d.x*float2(as_type<uchar4>(scales).xy), under = d.y*float2(as_type<uchar4>(least).xy) - 8*by;
        FOR_UNROLL (short m = 0; m < M; ++m) sum[r*M + m] = dot(by, float2(s[m])) - dot(under, total[m]);
    }
    FOR_UNROLL (short i = 0; i < 4*M; ++i) {
        float v = sum[i]; FOR_UNROLL (short k = 1; k < 16; k *= 2) v += simd_shuffle_xor(v, ushort(k));
        if (l == i) out[at[i%M]*2048 + row + i/M] = v;
    }
}
kernel void kernel_mp_few_down(constant uint2 & dims [[buffer(0)]], device const char * weights [[buffer(1)]], device const half4 * x [[buffer(2)]],
        device float * out [[buffer(3)]], device const int * ids [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const mp_few_users m = mp_few_find(ids, dims, tg.y, lane); if (!m.n) return;
    device const uint4 * w = (device const uint4 *) (weights + ulong(m.expert)*(2048*288)); const uint row = tg.x*8 + lane/16*4;
    if (m.n == 1) mp_few_down<1>(w, x, out, m.at, row, lane); else mp_few_down<2>(w, x, out, m.at, row, lane);
}
#undef MP_FEW_ROWS
"""
KEEP = 256          # the values between gate/up and down are kept divided by this


def shader():
    return SHADER.replace("@KEEP@", str(KEEP))


FITS = """
int mp_few_least = 0;      // rows from which this Mac uses kernel_mp_few_glu and _down, or 0 if it cannot or they are switched off. ggml-metal-ops.cpp sets it before a graph runs.
// Nodes are gate, up, SwiGLU and down of 2 to 8 rows. These kernels need no memory for a plan, which down's result leaves no room for in some layers.
bool mp_few_fits(const ggml_tensor * const * nodes) {
    const auto * gate = nodes[0]->src[0], * up = nodes[1]->src[0], * x = nodes[0]->src[1], * ids = nodes[0]->src[2], * glu = nodes[2], * down = nodes[3]->src[0];
    return mp_few_least && gate->type == GGML_TYPE_IQ4_XS && up->type == GGML_TYPE_IQ4_XS && down->type == GGML_TYPE_Q4_K &&
        gate->ne[0] == 2048 && gate->ne[1] == 512 && down->ne[0] == 512 && down->ne[1] == 2048 && ids->ne[0] == 8 && ids->ne[1] >= mp_few_least && ids->ne[1] <= 8 &&
        uintptr_t(gate->data)%8 == 0 && uintptr_t(up->data)%8 == 0 && uintptr_t(down->data)%16 == 0 && uintptr_t(x->data)%16 == 0 && uintptr_t(glu->data)%16 == 0;
}

"""

PLAN = """
// 2 rows on an M4 Max. Off on chips with a matrix unit until the joint accuracy run has passed, then from 6 rows (MP_M2_TRY=EXPERTS6):
// real checks on an M5 took 2.8 (code) and 1.3 ms (documents) less at 8 rows, 1.3 and 0.7 at 6, 1.1 and 0.2 at 5, and 0.5 more at 4 on documents.
static int mp_few_usable(ggml_metal_op_t ctx) {
    static const bool on = [] { const char * no = std::getenv("MP_M2_NO"); return !no || !std::strstr(no, "EXPERTS"); }();
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    if (!on || props->gpu_family < 9) return 0;            // not measured on older chips
    for (const char * name : {"kernel_mp_few_glu", "kernel_mp_few_down"}) {
        auto p = mp_late_pipeline(ctx, name);
        if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 32) return 0;
    }
    const char * yes = std::getenv("MP_M2_TRY");        // EXPERTS4, EXPERTS5: another number of rows, for measuring
    const char * rows = yes ? std::strstr(yes, "EXPERTS") : nullptr;
    return rows && rows[7] >= '2' && rows[7] <= '8' ? rows[7] - '0' : props->has_tensor ? 0 : 2;
}
// The experts of a check of 2 to 8 rows. The values between the two kernels are FP16 and nobody else reads them.
static void mp_few_experts(ggml_metal_op_t ctx, const ggml_tensor * const * nodes) {
    const auto * ids = nodes[0]->src[2], * glu = nodes[2];
    const uint32_t dims[2] = {uint32_t(ggml_nelements(ids)), uint32_t(ids->nb[1]/4)};
    auto run = [&](const char * name, std::initializer_list<const ggml_tensor *> buffers, int groups) {
        ggml_metal_encoder_set_pipeline(ctx->enc, mp_late_pipeline(ctx, name));
        ggml_metal_encoder_set_bytes(ctx->enc, (void *) dims, sizeof(dims), 0);
        int at = 1; for (const auto * t : buffers) ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(t), at++);
        ggml_metal_encoder_dispatch_threadgroups(ctx->enc, groups, dims[0], 1, 32, 1, 1);
    };
    run("kernel_mp_few_glu", {nodes[0]->src[0], nodes[1]->src[0], nodes[0]->src[1], glu, ids}, 512/4);
    ggml_metal_op_concurrency_reset(ctx);
    run("kernel_mp_few_down", {nodes[3]->src[0], glu, nodes[3], ids}, 2048/8);
}
"""


def apply(src):
    s = src[HOST]
    before = "static int ggml_metal_op_mul_mat_id_impl(ggml_metal_op_t ctx, int idx) {\n"
    s = replace_once(s, before, PLAN + before)
    s = replace_once(s, "struct ggml_metal_op {\n", "static int mp_few_usable(struct ggml_metal_op * ctx);\nstruct ggml_metal_op {\n")
    first = "        idxs.reserve(gf->n_nodes);\n"
    s = replace_once(s, first, "        static const int few = mp_few_usable(this);\n        mp_few_least = few;\n" + first)
    first = "                const ggml_tensor * nodes[] = {op, ctx->node(idx+1), ctx->node(idx+2), ctx->node(idx+3)};\n"
    second = "                const int scratch = mp_plan_buffer(nodes);\n"
    s = replace_once(s, first + second, first + "                if (mp_few_fits(nodes)) { mp_few_experts(ctx, nodes); ctx->count_fusions(fusion); return 4; }\n" + second)
    table = replace_once(src[TABLE], "int mp_plan_buffer(", FITS + "int mp_plan_buffer(")
    start = table.index("static bool mp_verify_check(")
    table = table[:start] + table[start:].replace("(mp_plan_buffer(nodes)<0 ||", "((!mp_few_fits(nodes) && mp_plan_buffer(nodes)<0) ||", 1)
    assert table.count("!mp_few_fits(nodes) && mp_plan_buffer") == 1
    declared = "int mp_plan_buffer(const struct ggml_tensor * const * nodes);\n"
    header = replace_once(src[HEADER], declared, declared + "extern int mp_few_least;\nbool mp_few_fits(const struct ggml_tensor * const * nodes);\n")
    return {**src, HOST: s, TABLE: table, HEADER: header, MATVEC: src[MATVEC] + shader()}

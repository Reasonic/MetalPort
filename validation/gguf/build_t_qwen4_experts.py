"""Cheaper experts for checks of 2 to 8 rows of Qwen4 in fast mode, measured on an M4 Max. MP_M2_NO=EXPERTS turns it off.

The older kernels go through an expert's weights once for every row of text that chose it. Here up to USERS rows share one pass. Inputs and
products are FP16, sums FP32, and the values between gate/up and down are FP16. The same weights are read, in the same order.
Prices on an M4 Max in FP32 multiply-adds: looking up 32 bits 5.5, 16 bits 3.0, a byte to FP16 0.5, to FP32 3.9. So a table gives two signed bytes
for IQ4_XS, and Q4_K needs no table. FP16 ends at 65504: the inputs are divided by 32 and the values in between by 16, which is safe for inputs up to
1,031 and values up to 4,367 whatever the weights are.
Rows a SIMD group keeps at once: with more, or with FP32 products, the time rises steeply (most likely the values leave the registers).
"""
from metalport.gguf.build_moe import replace_once
from .build_prefill import HOST

MATVEC = "kernels/mul_mv.metal"
USERS = 4
GLU_TILE, GLU_ROWS = 4, (4, 2, 2, 2)           # rows of weights per SIMD group, and how many at once for 1, 2, 3, 4 rows of text
DOWN_TILE, DOWN_ROWS = 4, (4, 2, 2, 2)         # the same for each of the two teams of 16 lanes

SHADER = """
// Experts for a few rows of text, see build_t_qwen4_experts.py. One byte holds the codes of two columns, and one look into this table gives both values.
#define MP_ROW(b) char2(-127,b),char2(-104,b),char2(-83,b),char2(-65,b),char2(-49,b),char2(-35,b),char2(-22,b),char2(-10,b),char2(1,b),char2(13,b),char2(25,b),char2(38,b),char2(53,b),char2(69,b),char2(89,b),char2(113,b)
constant char2 mp_few_iq4[256] = {MP_ROW(-127),MP_ROW(-104),MP_ROW(-83),MP_ROW(-65),MP_ROW(-49),MP_ROW(-35),MP_ROW(-22),MP_ROW(-10),MP_ROW(1),MP_ROW(13),MP_ROW(25),MP_ROW(38),MP_ROW(53),MP_ROW(69),MP_ROW(89),MP_ROW(113)};
#undef MP_ROW
// The values of four bytes: first those of the low halves, then those of the high halves.
struct mp_few_values { half4 low, high; };
inline mp_few_values mp_few_take(uint bytes) {
    const ushort2 even = as_type<ushort2>(bytes & 0x00ff00ffu), odd = as_type<ushort2>((bytes >> 8) & 0x00ff00ffu);
    const char2 a = mp_few_iq4[even.x], b = mp_few_iq4[odd.x], c = mp_few_iq4[even.y], d = mp_few_iq4[odd.y];
    return {half4(a.x, b.x, c.x, d.x), half4(a.y, b.y, c.y, d.y)};
}
// Places with the same expert share the work in portions of USERS. The first place of each portion does it, the others have none.
struct mp_few_users { uint at[USERS]; short n; int expert; };
inline mp_few_users mp_few_find(device const int * ids, constant uint2 & dims, uint place, ushort lane) {     // dims: places, and how far apart the rows of ids are
    mp_few_users m; m.n = 0; m.expert = ids[(place/8)*dims.y + place%8];
    const uint far = lane + 32u;
    const bool low = lane < dims.x && ids[(lane/8)*dims.y + lane%8] == m.expert, high = far < dims.x && ids[(far/8)*dims.y + far%8] == m.expert;
    const uint2 same = simd_sum(uint2(low, high) << uint(lane));
    const uint mine = (1u << (place & 31)) - 1;
    const uint2 before = place < 32 ? uint2(same.x & mine, 0) : uint2(same.x, same.y & mine);
    if (m.expert < 0 || (popcount(before.x) + popcount(before.y))%USERS) return m;
    uint2 left = same ^ before;
    FOR_UNROLL (short i = 0; i < USERS; ++i) {
        m.at[i] = place;
        if (left.x) { m.at[i] = ctz(left.x); left.x &= left.x - 1; ++m.n; }
        else if (left.y) { m.at[i] = 32 + ctz(left.y); left.y &= left.y - 1; ++m.n; }
    }
    return m;
}
// Gate and up (IQ4_XS, 2048 -> 512) with SwiGLU: R rows of both for M rows of text. Each lane has 16 columns of every 512.
// A block of 256 columns is 17 pairs of 32 bits: the factor and the scales, then two pairs for every 32 columns.
template<short M, short R> inline void mp_few_glu(device const uint2 * gate, device const uint2 * up, device const float4 * x, device half * out, thread const uint * at, uint row, ushort lane) {
    const short j = (lane%16)/2, side = lane%2; const ushort low = 4*j, high = 12 + 2*j;
    float2 sum[R*M]; FOR_UNROLL (short i = 0; i < R*M; ++i) sum[i] = 0;
    uint from[M]; FOR_UNROLL (short m = 0; m < M; ++m) from[m] = (at[m]/8)*512 + (lane/16)*64 + j*8 + side*2;
    uint block = (row*8 + lane/16)*17;
    for (short b = 0; b < 4; ++b) {
        half4 y[M][4];
        FOR_UNROLL (short m = 0; m < M; ++m) {
            y[m][0] = half4(x[from[m]]*(1/32.0f)); y[m][1] = half4(x[from[m] + 1]*(1/32.0f)); y[m][2] = half4(x[from[m] + 4]*(1/32.0f)); y[m][3] = half4(x[from[m] + 5]*(1/32.0f)); from[m] += 128;
        }
        FOR_UNROLL (short r = 0; r < R; ++r) {
            const uint first = block + r*136;
            float2 scale; half2 part[M];
            FOR_UNROLL (short g = 0; g < 2; ++g) {
                device const uint2 * w = g ? up : gate;
                const uint2 head = w[first], code = w[first + 1 + 2*j + side];
                scale[g] = float(as_type<half2>(head.x).x)*float(short(((head.y >> low) & 15) | ((head.x >> high) & 48)) - 32);
                const mp_few_values a = mp_few_take(code.x), c = mp_few_take(code.y);
                FOR_UNROLL (short m = 0; m < M; ++m) part[m][g] = dot(a.low, y[m][0]) + dot(c.low, y[m][1]) + dot(a.high, y[m][2]) + dot(c.high, y[m][3]);
            }
            FOR_UNROLL (short m = 0; m < M; ++m) sum[r*M + m] = fma(scale, float2(part[m]), sum[r*M + m]);
        }
        block += 34;
    }
    float2 v = 0;
    FOR_UNROLL (short i = 0; i < R*M; ++i) { const float2 whole = simd_sum(sum[i]); v = select(v, whole, lane == i); }
    v *= 32.0f;
    if (lane < R*M) out[at[lane%M]*512 + row + lane/M] = half(v.x/(1 + exp(-v.x))*v.y*(1/16.0f));
}
kernel void kernel_mp_few_glu(constant uint2 & dims [[buffer(0)]], device const char * gate [[buffer(1)]], device const char * up [[buffer(2)]],
        device const float4 * x [[buffer(3)]], device half * out [[buffer(4)]], device const int * ids [[buffer(5)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const mp_few_users m = mp_few_find(ids, dims, tg.y, lane); if (!m.n) return;
    const ulong skip = ulong(m.expert)*(512*1088); const uint row = tg.x*GLU_TILE;
    device const uint2 * g = (device const uint2 *) (gate + skip), * u = (device const uint2 *) (up + skip);
@GLU@}
// Down (Q4_K, 512 -> 2048). 16 lanes share a row of weights, each has 32 columns. A block of 256 columns is 9 times 128 bits: factors and scales, then the codes.
template<short M, short R> inline void mp_few_down(device const uint4 * w, device const half4 * x, device float * out, thread const uint * at, uint row, ushort lane) {
    const short l = lane%16, part = l/2, half_ = 4*(l%2), part4 = part%4; const ushort shift = 16*(part4%2); const bool high = part4 > 1;
    half4 y[M][8]; float2 total[M];
    FOR_UNROLL (short m = 0; m < M; ++m) {
        const uint from = at[m]*128 + part*16 + half_; half4 a = 0, b = 0;
        FOR_UNROLL (short i = 0; i < 4; ++i) { y[m][i] = x[from + i]; y[m][4 + i] = x[from + 8 + i]; a += y[m][i]; b += y[m][4 + i]; }
        total[m] = float2(dot(a, half4(1)), dot(b, half4(1)));
    }
    float sum[R*M]; const uint first = (row*2 + part/4)*9;
    FOR_UNROLL (short r = 0; r < R; ++r) {
        const uint4 head = w[first + r*18], code = w[first + r*18 + 1 + 2*part4 + half_/4];
        half2 s[M]; FOR_UNROLL (short m = 0; m < M; ++m) s[m] = 0;
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            const half4 c = half4(as_type<uchar4>(code[i] & 0x0f0f0f0fu)), e = half4(as_type<uchar4>((code[i] >> 4) & 0x0f0f0f0fu));
            FOR_UNROLL (short m = 0; m < M; ++m) { s[m].x += dot(c, y[m][i]); s[m].y += dot(e, y[m][4 + i]); }
        }
        const uint3 t = head.yzw >> shift;              // six bits each: the scale and the smallest value of both groups of 32 columns
        const uint scales = high ? (t.z & 0x0f0fu) | ((t.x >> 2) & 0x3030u) : t.x & 0x3f3fu, least = high ? ((t.z >> 4) & 0x0f0fu) | ((t.y >> 2) & 0x3030u) : t.y & 0x3f3fu;
        const float2 d = 16.0f*float2(as_type<half2>(head.x)), by = d.x*float2(as_type<uchar4>(scales).xy), under = d.y*float2(as_type<uchar4>(least).xy);
        FOR_UNROLL (short m = 0; m < M; ++m) sum[r*M + m] = dot(by, float2(s[m])) - dot(under, total[m]);
    }
    FOR_UNROLL (short i = 0; i < R*M; ++i) {
        float v = sum[i]; FOR_UNROLL (short k = 1; k < 16; k *= 2) v += simd_shuffle_xor(v, ushort(k));
        if (l == i) out[at[i%M]*2048 + row + i/M] = v;
    }
}
kernel void kernel_mp_few_down(constant uint2 & dims [[buffer(0)]], device const char * weights [[buffer(1)]], device const half4 * x [[buffer(2)]],
        device float * out [[buffer(3)]], device const int * ids [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const mp_few_users m = mp_few_find(ids, dims, tg.y, lane); if (!m.n) return;
    device const uint4 * w = (device const uint4 *) (weights + ulong(m.expert)*(2048*288)); const uint row = (tg.x*2 + lane/16)*DOWN_TILE;
@DOWN@}
"""


def calls(name, tile, rows, args):
    return "".join(f"    {'else ' if m else ''}if (m.n == {m + 1}) for (short i = 0; i < {tile}; i += {r}) {name}<{m + 1}, {r}>({args}, m.at, row + i, lane);\n" for m, r in enumerate(rows[:USERS]))


def shader():
    text = SHADER.replace("@GLU@", calls("mp_few_glu", GLU_TILE, GLU_ROWS, "g, u, x, out")).replace("@DOWN@", calls("mp_few_down", DOWN_TILE, DOWN_ROWS, "w, x, out"))
    for name, value in (("GLU_TILE", GLU_TILE), ("DOWN_TILE", DOWN_TILE), ("USERS", USERS)):
        text = text.replace(name, str(value))
    return text


PLAN = """
// The experts of a check of 2 to 8 rows: nodes are gate, up, SwiGLU and down. The values between the two kernels are FP16 and nobody else reads them.
static bool mp_few_experts(ggml_metal_op_t ctx, const ggml_tensor * const * nodes) {
    static const bool on = [] { const char * no = std::getenv("MP_M2_NO"); return !no || !std::strstr(no, "EXPERTS"); }();
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    const auto * gate = nodes[0]->src[0], * up = nodes[1]->src[0], * x = nodes[0]->src[1], * ids = nodes[0]->src[2], * glu = nodes[2], * down = nodes[3]->src[0];
    if (!on || props->has_tensor || props->gpu_family < 9 ||            // measured on an M4 Max only. The unit of an M5 has its own way.
        gate->type != GGML_TYPE_IQ4_XS || up->type != GGML_TYPE_IQ4_XS || down->type != GGML_TYPE_Q4_K || gate->ne[0] != 2048 || gate->ne[1] != 512 || down->ne[1] != 2048 ||
        ids->ne[0] != 8 || ids->ne[1] < 2 || ids->ne[1] > 8 || uintptr_t(gate->data)%8 || uintptr_t(up->data)%8 || uintptr_t(down->data)%16 || uintptr_t(x->data)%16 || uintptr_t(glu->data)%16) return false;
    for (const char * name : {"kernel_mp_few_glu", "kernel_mp_few_down"}) {
        auto p = mp_late_pipeline(ctx, name);
        if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 32) return false;
    }
    const uint32_t dims[2] = {uint32_t(ggml_nelements(ids)), uint32_t(ids->nb[1]/4)};
    auto run = [&](const char * name, std::initializer_list<const ggml_tensor *> buffers, int tiles) {
        ggml_metal_encoder_set_pipeline(ctx->enc, mp_late_pipeline(ctx, name));
        ggml_metal_encoder_set_bytes(ctx->enc, (void *) dims, sizeof(dims), 0);
        int at = 1; for (const auto * t : buffers) ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(t), at++);
        ggml_metal_encoder_dispatch_threadgroups(ctx->enc, tiles, dims[0], 1, 32, 1, 1);
    };
    run("kernel_mp_few_glu", {gate, up, x, glu, ids}, 512/GLU_TILE);
    ggml_metal_op_concurrency_reset(ctx);
    run("kernel_mp_few_down", {down, glu, nodes[3], ids}, 2048/(2*DOWN_TILE));
    return true;
}
"""


def apply(src):
    s = src[HOST]
    before = "static int ggml_metal_op_mul_mat_id_impl(ggml_metal_op_t ctx, int idx) {\n"
    s = replace_once(s, before, PLAN.replace("GLU_TILE", str(GLU_TILE)).replace("DOWN_TILE", str(DOWN_TILE)) + before)
    nodes = "                const ggml_tensor * nodes[] = {op, ctx->node(idx+1), ctx->node(idx+2), ctx->node(idx+3)};\n                const int scratch = mp_plan_buffer(nodes);\n"
    first, second = nodes.split("\n")[:2]
    s = replace_once(s, nodes, first + "\n                if (ne21 <= 8 && mp_few_experts(ctx, nodes)) { ctx->count_fusions(fusion); return 4; }\n" + second + "\n")
    return {**src, HOST: s, MATVEC: src[MATVEC] + shader()}

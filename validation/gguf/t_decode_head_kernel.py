"""Metal source of the two-step output head, shared by its build and its probe.

A copy keeps the two high bits of each Q6_K weight, its scales and nothing else: 82 of 210 bytes.
The first pass scores every row with the copy and notes the best score of each token. The second
reads the full weights, but only in blocks of 32 rows whose best cheap score is within a margin.
"""
from .t_decode_tile_kernel import DECODE, DENSE

COPY = r"""
struct mp_low2 { uchar high[64]; char scales[16]; half d; };
kernel void kernel_mp_head_copy(constant int4 & a [[buffer(0)]], device const block_q6_K * w [[buffer(1)]],
        device float * unused [[buffer(2)]], device mp_low2 * out [[buffer(3)]],
        uint r [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int n = a.x/256;
    for (int b = lane; b < n; b += 32) {
        device const block_q6_K & x = w[ulong(r)*n + b];
        device mp_low2 & y = out[ulong(r)*n + b];
        for (ushort i = 0; i < 64; ++i) y.high[i] = x.qh[i];
        for (ushort i = 0; i < 16; ++i) y.scales[i] = x.scales[i];
        y.d = x.d;
    }
}
// Floats in the order of unsigned integers, so that an atomic maximum works.
inline uint mp_up(float v) { const uint u = as_type<uint>(v); return u >> 31 ? ~u : u | 0x80000000u; }
inline float mp_down(uint u) { return as_type<float>(u >> 31 ? u & 0x7fffffffu : ~u); }
inline void mp_raise(device atomic_uint * top, float v) {
    const uint u = mp_up(v);
    if (atomic_load_explicit(top, memory_order_relaxed) < u) atomic_fetch_max_explicit(top, u, memory_order_relaxed);
}
kernel void kernel_mp_head_reset(device uint * top [[buffer(0)]], uint i [[thread_position_in_grid]]) { top[i] = 0; }
"""

# One token. A lane owns a row, 64 rows per threadgroup. Dropped bits count as their middle, 7.5.
ONE = r"""
struct mp_head_args { int K, M, tokens, limit; float margin; };
kernel void kernel_mp_head_one(constant mp_head_args & a [[buffer(0)]], device const mp_low2 * w [[buffer(1)]],
        device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device atomic_uint * top [[buffer(4)]],
        threadgroup float * sums [[threadgroup(0)]],
        uint tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]]) {
    const int row = tg*64 + id;
    if (row >= a.limit) { if (row < a.M) dst[row] = -INFINITY; return; }
    for (int i = id; i < a.K/16; i += 64) {
        device const float4 * y = (device const float4 *)(x + 16*i);
        const float4 s = y[0] + y[1] + y[2] + y[3];
        sums[i] = -24.5f*(s.x + s.y + s.z + s.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const mp_low2 * p = w + ulong(row)*(a.K/256);
    float sum = 0;
    for (short b = 0; b < a.K/256; ++b, x += 256, sums += 16) {
        float part = 0;
        FOR_UNROLL (short h = 0; h < 2; ++h) {
            device const packed_uchar4 * q = (device const packed_uchar4 *)(p[b].high + 32*h);
            uint u[8];
            FOR_UNROLL (short v = 0; v < 8; ++v) u[v] = as_type<uint>(uchar4(q[v]));
            FOR_UNROLL (short k = 0; k < 4; ++k) FOR_UNROLL (short e = 0; e < 2; ++e) {
                device const float4 * y = (device const float4 *)(x + 128*h + 32*k + 16*e);
                float s = 0;
                FOR_UNROLL (short v = 0; v < 4; ++v) s += dot(float4(as_type<uchar4>((u[4*e + v] >> (2*k)) & 0x03030303u)), y[v]);
                const short g = 8*h + 2*k + e;
                part += float(p[b].scales[g])*(16.f*s + sums[g]);
            }
        }
        sum += float(p[b].d)*part;
    }
    dst[row] = sum;
    const float best = simd_max(sum);
    if (simd_is_first()) mp_raise(top, best);
}
"""

UNIT = r"""
template<> struct mp_unit<mp_low2> {
    float4 even, odd; uint high[2];
    void load(device const mp_low2 * p, int unit, ushort j) {
        device const mp_low2 & x = p[unit/2];
        const ushort top = unit & 1;
        device const packed_char4 * s = (device const packed_char4 *)(x.scales + 8*top);
        const float d = x.d;
        const float4 s0 = d*float4(char4(s[0])), s1 = d*float4(char4(s[1]));
        even = float4(s0.xz, s1.xz); odd = float4(s0.yw, s1.yw);
        device const packed_uchar4 * h = (device const packed_uchar4 *)(x.high + 32*top + j);
        high[0] = as_type<uint>(uchar4(h[0])); high[1] = as_type<uint>(uchar4(h[4]));
    }
    void step(ushort g, thread half4 & a, thread half4 & b) const {
        a = half4(even[g]*(16.f*float4(as_type<uchar4>((high[0] >> (2*g)) & 0x03030303u)) - 24.5f));
        b = half4(odd[g]*(16.f*float4(as_type<uchar4>((high[1] >> (2*g)) & 0x03030303u)) - 24.5f));
    }
};
"""


def _tile():
    body = DENSE[:DENSE.index("typedef decltype(kernel_mp_check<")]
    def swap(a, b):
        nonlocal body
        if body.count(a) != 1:
            raise ValueError(a)
        body = body.replace(a, b)
    swap("kernel void kernel_mp_check(", "kernel void kernel_mp_head_tile(")
    swap("constant ggml_metal_kargs_mul_mv & a,\n        device const char * w, device const char * x, device float * dst,",
         "constant mp_head_args & a [[buffer(0)]], device const char * w [[buffer(1)]], device const char * x [[buffer(2)]],\n        device float * dst [[buffer(3)]], device atomic_uint * top [[buffer(4)]],")
    swap("const short T = a.ne11;", "const short T = a.tokens;\n    const ulong row_bytes = ulong(a.K/256)*sizeof(B);")
    swap("a.ne01 - 1))*a.nb01)", "a.M - 1))*row_bytes)")
    swap("a.nb11) + lj", "ulong(4*a.K)) + lj")
    swap("a.ne00/128", "a.K/128")
    swap("    for (ushort i = id; i < T*8; i += 32*SG) {", "    float best = -INFINITY; short mine = -1;\n    for (ushort i = id; i < T*8; i += 32*SG) {")
    swap("if (row + v < a.ne01) dst[ulong(i/8)*a.ne0 + row + v] = sum[v];",
         "if (row + v < a.M) { dst[ulong(i/8)*a.M + row + v] = sum[v]; best = max(best, sum[v]); }\n        mine = i/8;")
    end = body.rindex("}")
    # Two or more SIMD groups hold at most one run per thread, so `mine` names the only token of a lane.
    return body[:end] + """    for (short t = 0; t < T; ++t) {
        const float v = simd_max(mine == t ? best : -INFINITY);
        if (simd_is_first() && v > -INFINITY) mp_raise(top + t, v);
    }
}
typedef decltype(kernel_mp_head_tile<mp_low2, 4>) kernel_mp_head_tile_t;
""" + "".join(f'template [[host_name("kernel_mp_head_tile_{n}")]] kernel kernel_mp_head_tile_t kernel_mp_head_tile<mp_low2, {n}>;\n' for n in (2, 4, 8))


SECOND = r"""
inline float mp_head_row(device const block_q6_K * p, device const float * x, int blocks) {
    float sum = 0;
    for (short b = 0; b < blocks; ++b, x += 256) {
        float part = 0;
        FOR_UNROLL (short h = 0; h < 2; ++h) {
            device const packed_uchar4 * lo = (device const packed_uchar4 *)(p[b].ql + 64*h), * hi = (device const packed_uchar4 *)(p[b].qh + 32*h);
            FOR_UNROLL (short k = 0; k < 4; ++k) FOR_UNROLL (short e = 0; e < 2; ++e) {
                device const float4 * y = (device const float4 *)(x + 128*h + 32*k + 16*e);
                float s = 0;
                FOR_UNROLL (short v = 0; v < 4; ++v) {
                    const uint l = as_type<uint>(uchar4(lo[8*(k & 1) + 4*e + v])) >> (4*(k >> 1)), u = as_type<uint>(uchar4(hi[4*e + v])) >> (2*k);
                    s += dot(float4(as_type<uchar4>((l & 0x0f0f0f0fu) | ((u & 0x03030303u) << 4))) - 32.f, y[v]);
                }
                part += float(p[b].scales[8*h + 2*k + e])*s;
            }
        }
        sum += float(p[b].d)*part;
    }
    return sum;
}
kernel void kernel_mp_head_second(constant mp_head_args & a [[buffer(0)]], device const block_q6_K * w [[buffer(1)]],
        device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device const uint * top [[buffer(4)]],
        uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int row = tg*32 + lane;
    for (short t = 0; t < a.tokens; ++t) {
        device float * at = dst + ulong(t)*a.M + row;
        if (simd_max(row < a.limit ? *at : -INFINITY) < mp_down(top[t]) - a.margin) continue;
        if (row < a.limit) *at = mp_head_row(w + ulong(row)*(a.K/256), x + ulong(t)*a.K, a.K/256);
    }
}
"""

# DECODE is already present in builds that carry the tiles.
HEAD = COPY + ONE + SECOND
TILE = UNIT + _tile()
KERNEL = DECODE + HEAD + TILE

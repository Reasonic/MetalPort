"""Metal source shared by the matrix-unit verification build and its probe.

A SIMD group reads 128 inputs of four output rows per lane at a time, so scales, high bits
and shared low-bit bytes are loaded once. The unit takes 16 tokens by 32 outputs by 32
inputs from registers. Unused tokens stay zero.
"""

DECODE = r"""
// The unit cuts FP32 inputs to half toward zero, which shrinks every output by 0.036%.
// Rounding them to the nearest half first removes that.
inline float4 mp_near(float4 v) { return as_type<float4>((as_type<uint4>(v) + 0x1000u) & 0xffffe000u); }
// Weights of one row for a unit of 128 inputs. step(g) gives inputs 32*g + j .. +3 and the same 16 further on.
template<typename B> struct mp_unit;

template<> struct mp_unit<block_q5_K> {
    float4 gain, bias; uint low[4], high[2];
    static constexpr constant int INPUTS = 128;
    void load(device const block_q5_K * p, int unit, ushort j) {
        device const block_q5_K & x = p[unit/2];
        const ushort top = unit & 1;
        device const uint * u = (device const uint *)x.scales;
        const uint a = u[0], b = u[1], c = u[2];
        const uint s = top ? (c & 0x0f0f0f0fu) | ((a >> 2) & 0x30303030u) : a & 0x3f3f3f3fu;
        const uint m = top ? ((c >> 4) & 0x0f0f0f0fu) | ((b >> 2) & 0x30303030u) : b & 0x3f3f3f3fu;
        gain = float(x.d)*float4(as_type<uchar4>(s));
        bias = float(x.dmin)*float4(as_type<uchar4>(m));
        device const uint * q = (device const uint *)(x.qs + 64*top + j), * h = (device const uint *)(x.qh + j);
        low[0] = q[0]; low[1] = q[4]; low[2] = q[8]; low[3] = q[12];
        high[0] = h[0] >> (4*top); high[1] = h[4] >> (4*top);
    }
    void step(ushort g, thread half4 & a, thread half4 & b) const {
        const ushort n = 4*(g & 1), w = 2*(g >> 1);
        a = half4(gain[g]*float4(as_type<uchar4>(((low[w] >> n) & 0x0f0f0f0fu) | (((high[0] >> g) & 0x01010101u) << 4))) - bias[g]);
        b = half4(gain[g]*float4(as_type<uchar4>(((low[w+1] >> n) & 0x0f0f0f0fu) | (((high[1] >> g) & 0x01010101u) << 4))) - bias[g]);
    }
};
template<> struct mp_unit<block_q4_K> {
    float4 gain, bias; uint low[4];
    static constexpr constant int INPUTS = 128;
    void load(device const block_q4_K * p, int unit, ushort j) {
        device const block_q4_K & x = p[unit/2];
        const ushort top = unit & 1;
        device const uint * u = (device const uint *)x.scales;
        const uint a = u[0], b = u[1], c = u[2];
        const uint s = top ? (c & 0x0f0f0f0fu) | ((a >> 2) & 0x30303030u) : a & 0x3f3f3f3fu;
        const uint m = top ? ((c >> 4) & 0x0f0f0f0fu) | ((b >> 2) & 0x30303030u) : b & 0x3f3f3f3fu;
        gain = float(x.d)*float4(as_type<uchar4>(s));
        bias = float(x.dmin)*float4(as_type<uchar4>(m));
        device const uint * q = (device const uint *)(x.qs + 64*top + j);
        low[0] = q[0]; low[1] = q[4]; low[2] = q[8]; low[3] = q[12];
    }
    void step(ushort g, thread half4 & a, thread half4 & b) const {
        const ushort n = 4*(g & 1), w = 2*(g >> 1);
        a = half4(gain[g]*float4(as_type<uchar4>((low[w] >> n) & 0x0f0f0f0fu)) - bias[g]);
        b = half4(gain[g]*float4(as_type<uchar4>((low[w+1] >> n) & 0x0f0f0f0fu)) - bias[g]);
    }
};
template<> struct mp_unit<block_q6_K> {
    float4 even, odd; uint low[4], high[2];
    static constexpr constant int INPUTS = 128;
    void load(device const block_q6_K * p, int unit, ushort j) {
        device const block_q6_K & x = p[unit/2];
        const ushort top = unit & 1;
        // Rows start at any even byte, so read words through packed bytes.
        device const packed_char4 * s = (device const packed_char4 *)(x.scales + 8*top);
        const float d = x.d;
        const float4 s0 = d*float4(char4(s[0])), s1 = d*float4(char4(s[1]));
        even = float4(s0.xz, s1.xz); odd = float4(s0.yw, s1.yw);
        device const packed_uchar4 * q = (device const packed_uchar4 *)(x.ql + 64*top + j), * h = (device const packed_uchar4 *)(x.qh + 32*top + j);
        low[0] = as_type<uint>(uchar4(q[0])); low[1] = as_type<uint>(uchar4(q[4]));
        low[2] = as_type<uint>(uchar4(q[8])); low[3] = as_type<uint>(uchar4(q[12]));
        high[0] = as_type<uint>(uchar4(h[0])); high[1] = as_type<uint>(uchar4(h[4]));
    }
    void step(ushort g, thread half4 & a, thread half4 & b) const {
        const ushort n = 4*(g >> 1), w = 2*(g & 1), m = 2*g;
        a = half4(even[g]*(float4(as_type<uchar4>(((low[w] >> n) & 0x0f0f0f0fu) | (((high[0] >> m) & 0x03030303u) << 4))) - 32.f));
        b = half4(odd[g]*(float4(as_type<uchar4>(((low[w+1] >> n) & 0x0f0f0f0fu) | (((high[1] >> m) & 0x03030303u) << 4))) - 32.f));
    }
};
template<> struct mp_unit<block_q8_0> {
    device const block_q8_0 * x; ushort j;
    static constexpr constant int INPUTS = 128;
    void load(device const block_q8_0 * p, int unit, ushort j_) { x = p + 4*unit; j = j_; }
    void step(ushort g, thread half4 & a, thread half4 & b) const {
        device const packed_char4 * q = (device const packed_char4 *)(x[g].qs + j);
        const float d = x[g].d;
        a = half4(d*float4(char4(q[0]))); b = half4(d*float4(char4(q[4])));
    }
};
"""

DENSE = r"""
template<typename B, short SG>
kernel void kernel_mp_check(
        constant ggml_metal_kargs_mul_mv & a,
        device const char * w, device const char * x, device float * dst,
        threadgroup float4 * part [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto l = mm.template get_left_input_cooperative_tensor<float, half, float>();
    auto r = mm.template get_right_input_cooperative_tensor<float, half, float>();
    auto c = mm.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    FOR_UNROLL (ushort i = 0; i < 16; ++i) { c[i] = 0; l[i] = 0; }
    const int r0 = tg.x*32;
    const short T = a.ne11;
    // Each run of four slots holds four neighbours. Ask the unit where a run belongs.
    const ushort j = r.get_multidimensional_index(ushort(0))[0], lj = l.get_multidimensional_index(ushort(0))[0];
    device const B * rows[4];
    FOR_UNROLL (ushort i = 0; i < 4; ++i)
        rows[i] = (device const B *)(w + ulong(min(r0 + int(r.get_multidimensional_index(ushort(4*i))[1]), a.ne01 - 1))*a.nb01);
    // Up to eight tokens fill one run per lane, the second run stays zero.
    const short t = l.get_multidimensional_index(ushort(0))[1];
    device const float * in = (device const float *)(x + ulong(min(t, short(T - 1)))*a.nb11) + lj;
    const float live = t < T;
    for (int unit = sg; unit < a.ne00/128; unit += SG) {
        mp_unit<B> u[4];
        FOR_UNROLL (ushort i = 0; i < 4; ++i) u[i].load(rows[i], unit, j);
        FOR_UNROLL (ushort g = 0; g < 4; ++g) {
            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                half4 p, q;
                u[i].step(g, p, q);
                FOR_UNROLL (ushort v = 0; v < 4; ++v) { r[4*i + v] = p[v]; r[16 + 4*i + v] = q[v]; }
            }
            device const float4 * y = (device const float4 *)(in + unit*128 + g*32);
            const float4 p = mp_near(live*y[0]), q = mp_near(live*y[4]);
            FOR_UNROLL (ushort v = 0; v < 4; ++v) { l[v] = p[v]; l[8 + v] = q[v]; }
            mm.run(l, r, c);
        }
    }
    FOR_UNROLL (ushort i = 0; i < 4; ++i) {
        auto at = c.get_multidimensional_index(ushort(4*i));
        if (int(at[1]) < T) part[(sg*T + int(at[1]))*8 + int(at[0])/4] = float4(c[4*i], c[4*i+1], c[4*i+2], c[4*i+3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = id; i < T*8; i += 32*SG) {
        float4 sum = part[i];
        FOR_UNROLL (short s = 1; s < SG; ++s) sum += part[s*T*8 + i];
        const int row = r0 + 4*(i%8);
        FOR_UNROLL (short v = 0; v < 4; ++v) if (row + v < a.ne01) dst[ulong(i/8)*a.ne0 + row + v] = sum[v];
    }
}
typedef decltype(kernel_mp_check<block_q8_0, 4>) kernel_mp_check_t;
""" + "".join(f'template [[host_name("kernel_mp_check_{q}_{n}")]] kernel kernel_mp_check_t kernel_mp_check<block_{q}, {n}>;\n'
              for q in ("q5_K", "q6_K", "q8_0") for n in (1, 2, 4, 8))

EXPERTS = r"""
// Half of an IQ4_XS super block. Values come from a table in threadgroup memory.
struct mp_iq4_unit {
    float4 gain; uint q[4];
    void load(device const block_iq4_xs * p, int unit, ushort j) {
        device const block_iq4_xs & x = p[unit/2];
        const ushort top = unit & 1;
        const uint low = as_type<uint>(uchar4(*(device const packed_uchar4 *)x.scales_l)) >> (16*top), high = uint(x.scales_h) >> (8*top);
        const float d = x.d;
        FOR_UNROLL (ushort g = 0; g < 4; ++g) {
            gain[g] = d*float(int(((low >> (4*g)) & 15u) | (((high >> (2*g)) & 3u) << 4)) - 32);
            q[g] = *(device const uint *)(x.qs + 64*top + 16*g + j);
        }
    }
    void step(ushort g, thread half4 & a, thread half4 & b, threadgroup const float * table) const {
        const uchar4 m = as_type<uchar4>(q[g] & 0x0f0f0f0fu), n = as_type<uchar4>((q[g] >> 4) & 0x0f0f0f0fu);
        a = half4(gain[g]*float4(table[m.x], table[m.y], table[m.z], table[m.w]));
        b = half4(gain[g]*float4(table[n.x], table[n.y], table[n.z], table[n.w]));
    }
};

// Slots that hold the same expert, in order. Returns zero unless `slot` is the first of them.
inline ushort mp_expert_slots(device const char * ids, ulong stride, uint slots, uint slot, int expert, ushort lane, thread ushort * out) {
    const uint a = lane, b = a + 32u;
    const bool x = a < slots && ((device const int *)(ids + (a/8u)*stride))[a%8u] == expert;
    const bool y = b < slots && ((device const int *)(ids + (b/8u)*stride))[b%8u] == expert;
    uint2 mask = uint2(simd_or(x ? 1u << a : 0u), simd_or(y ? 1u << a : 0u));
    if ((mask.x ? ctz(mask.x) : 32u + ctz(mask.y)) != slot) return 0;
    ushort n = 0;
    for (; n < 8 && (mask.x | mask.y); ++n) {
        if (mask.x) { out[n] = ctz(mask.x); mask.x &= mask.x - 1; }
        else { out[n] = 32 + ctz(mask.y); mask.y &= mask.y - 1; }
    }
    return n;
}

// Every distinct expert is unpacked once for all tokens that chose it.
template<short SG>
kernel void kernel_mp_tile_glu(
        constant ggml_metal_kargs_mul_mv_id & a, device int4 * unused,
        device const char * gate, device const char * x, device float * out, device const char * ids, device const char * up,
        threadgroup float4 * part [[threadgroup(0)]], threadgroup float * table [[threadgroup(1)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const int expert = ((device const int *)(ids + (tg.z/8)*a.nbi1))[tg.z%8];
    ushort slot[8] = {};
    const short T = expert < 0 ? 0 : mp_expert_slots(ids, a.nbi1, uint(a.nei1)*8u, tg.z, expert, lane, slot);
    if (T == 0) return;
    if (id < 16) table[id] = kvalues_iq4nl_f[id];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto l = mm.template get_left_input_cooperative_tensor<float, half, float>();
    auto r = mm.template get_right_input_cooperative_tensor<float, half, float>();
    auto c = mm.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    auto e = mm.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    FOR_UNROLL (ushort i = 0; i < 16; ++i) { c[i] = 0; e[i] = 0; l[i] = 0; }
    const ushort j = r.get_multidimensional_index(ushort(0))[0], lj = l.get_multidimensional_index(ushort(0))[0];
    const int r0 = tg.x*32;
    device const block_iq4_xs * rows[8];
    FOR_UNROLL (ushort i = 0; i < 4; ++i) {
        const ulong at = ulong(expert)*a.nb02 + ulong(r0 + int(r.get_multidimensional_index(ushort(4*i))[1]))*a.nb01;
        rows[i] = (device const block_iq4_xs *)(gate + at);
        rows[4 + i] = (device const block_iq4_xs *)(up + at);
    }
    const short t = l.get_multidimensional_index(ushort(0))[1];
    device const float * in = (device const float *)(x + ulong(slot[min(t, short(T - 1))]/8)*a.nb12) + lj;
    const float live = t < T;
    for (int unit = sg; unit < a.ne00/128; unit += SG) {
        mp_iq4_unit u[8];
        FOR_UNROLL (ushort i = 0; i < 8; ++i) u[i].load(rows[i], unit, j);
        FOR_UNROLL (ushort g = 0; g < 4; ++g) {
            device const float4 * y = (device const float4 *)(in + unit*128 + g*32);
            const float4 p = mp_near(live*y[0]), q = mp_near(live*y[4]);
            FOR_UNROLL (ushort v = 0; v < 4; ++v) { l[v] = p[v]; l[8 + v] = q[v]; }
            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                half4 m, n;
                u[i].step(g, m, n, table);
                FOR_UNROLL (ushort v = 0; v < 4; ++v) { r[4*i + v] = m[v]; r[16 + 4*i + v] = n[v]; }
            }
            mm.run(l, r, c);
            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                half4 m, n;
                u[4 + i].step(g, m, n, table);
                FOR_UNROLL (ushort v = 0; v < 4; ++v) { r[4*i + v] = m[v]; r[16 + 4*i + v] = n[v]; }
            }
            mm.run(l, r, e);
        }
    }
    // part[sg][gate, up][token][8]
    FOR_UNROLL (ushort i = 0; i < 4; ++i) {
        auto at = c.get_multidimensional_index(ushort(4*i));
        if (int(at[1]) < T) {
            const ushort k = int(at[1])*8 + int(at[0])/4;
            part[sg*2*T*8 + k] = float4(c[4*i], c[4*i+1], c[4*i+2], c[4*i+3]);
            part[(sg*2 + 1)*T*8 + k] = float4(e[4*i], e[4*i+1], e[4*i+2], e[4*i+3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = id; i < T*8; i += 32*SG) {
        float4 g = part[i], u = part[T*8 + i];
        FOR_UNROLL (short s = 1; s < SG; ++s) { g += part[s*2*T*8 + i]; u += part[(s*2 + 1)*T*8 + i]; }
        *(device packed_float4 *)(out + ulong(slot[i/8])*a.ne01 + r0 + 4*(i%8)) = (g/(1.0f + exp(-g)))*u;
    }
}
typedef decltype(kernel_mp_tile_glu<4>) kernel_mp_tile_glu_t;
template [[host_name("kernel_mp_tile_glu_2")]] kernel kernel_mp_tile_glu_t kernel_mp_tile_glu<2>;
template [[host_name("kernel_mp_tile_glu_4")]] kernel kernel_mp_tile_glu_t kernel_mp_tile_glu<4>;
template [[host_name("kernel_mp_tile_glu_8")]] kernel kernel_mp_tile_glu_t kernel_mp_tile_glu<8>;

// Q4_K down projection of the same slots. Slots without an expert become zero.
template<short SG>
kernel void kernel_mp_tile_down(
        constant ggml_metal_kargs_mul_mv_id & a, device int4 * unused,
        device const char * w, device const float * x, device float * out, device const char * ids,
        threadgroup float4 * part [[threadgroup(0)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const int expert = ((device const int *)(ids + (tg.z/8)*a.nbi1))[tg.z%8];
    const int r0 = tg.x*32;
    if (expert < 0) {
        if (id < 32) out[ulong(tg.z)*a.ne0 + r0 + id] = 0;
        return;
    }
    ushort slot[8] = {};
    const short T = mp_expert_slots(ids, a.nbi1, uint(a.nei1)*8u, tg.z, expert, lane, slot);
    if (T == 0) return;
    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto l = mm.template get_left_input_cooperative_tensor<float, half, float>();
    auto r = mm.template get_right_input_cooperative_tensor<float, half, float>();
    auto c = mm.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    FOR_UNROLL (ushort i = 0; i < 16; ++i) { c[i] = 0; l[i] = 0; }
    const ushort j = r.get_multidimensional_index(ushort(0))[0], lj = l.get_multidimensional_index(ushort(0))[0];
    device const block_q4_K * rows[4];
    FOR_UNROLL (ushort i = 0; i < 4; ++i)
        rows[i] = (device const block_q4_K *)(w + ulong(expert)*a.nb02 + ulong(r0 + int(r.get_multidimensional_index(ushort(4*i))[1]))*a.nb01);
    const short t = l.get_multidimensional_index(ushort(0))[1];
    device const float * in = x + ulong(slot[min(t, short(T - 1))])*512 + lj;
    const float live = t < T;
    for (int unit = sg; unit < 4; unit += SG) {
        mp_unit<block_q4_K> u[4];
        FOR_UNROLL (ushort i = 0; i < 4; ++i) u[i].load(rows[i], unit, j);
        FOR_UNROLL (ushort g = 0; g < 4; ++g) {
            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                half4 p, q;
                u[i].step(g, p, q);
                FOR_UNROLL (ushort v = 0; v < 4; ++v) { r[4*i + v] = p[v]; r[16 + 4*i + v] = q[v]; }
            }
            device const float4 * y = (device const float4 *)(in + unit*128 + g*32);
            const float4 p = mp_near(live*y[0]), q = mp_near(live*y[4]);
            FOR_UNROLL (ushort v = 0; v < 4; ++v) { l[v] = p[v]; l[8 + v] = q[v]; }
            mm.run(l, r, c);
        }
    }
    if (SG == 1) {
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            auto at = c.get_multidimensional_index(ushort(4*i));
            if (int(at[1]) < T) *(device packed_float4 *)(out + ulong(slot[int(at[1])])*a.ne0 + r0 + int(at[0])) = float4(c[4*i], c[4*i+1], c[4*i+2], c[4*i+3]);
        }
        return;
    }
    FOR_UNROLL (ushort i = 0; i < 4; ++i) {
        auto at = c.get_multidimensional_index(ushort(4*i));
        if (int(at[1]) < T) part[(sg*T + int(at[1]))*8 + int(at[0])/4] = float4(c[4*i], c[4*i+1], c[4*i+2], c[4*i+3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = id; i < T*8; i += 32*SG) {
        float4 sum = part[i];
        FOR_UNROLL (short s = 1; s < SG; ++s) sum += part[s*T*8 + i];
        *(device packed_float4 *)(out + ulong(slot[i/8])*a.ne0 + r0 + 4*(i%8)) = sum;
    }
}
typedef decltype(kernel_mp_tile_down<2>) kernel_mp_tile_down_t;
template [[host_name("kernel_mp_tile_down_1")]] kernel kernel_mp_tile_down_t kernel_mp_tile_down<1>;
template [[host_name("kernel_mp_tile_down_2")]] kernel kernel_mp_tile_down_t kernel_mp_tile_down<2>;
template [[host_name("kernel_mp_tile_down_4")]] kernel kernel_mp_tile_down_t kernel_mp_tile_down<4>;
"""

GATE = r"""
// Q6_K gates of four residual streams and their mix. One SIMD group per stream, 32 features.
kernel void kernel_mp_tile_gate(
        constant uint & width, constant uint & tokens, constant float & scale,
        device const block_q6_K * w, device const float * x, device const float * hidden, device float * dst,
        threadgroup float4 * part [[threadgroup(0)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]],
        ushort h [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto l = mm.template get_left_input_cooperative_tensor<float, half, float>();
    auto r = mm.template get_right_input_cooperative_tensor<float, half, float>();
    auto c = mm.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    FOR_UNROLL (ushort i = 0; i < 16; ++i) { c[i] = 0; l[i] = 0; }
    const uint r0 = tg.x*32;
    const short T = tokens;
    const ushort j = r.get_multidimensional_index(ushort(0))[0], lj = l.get_multidimensional_index(ushort(0))[0];
    device const block_q6_K * rows[4];
    FOR_UNROLL (ushort i = 0; i < 4; ++i) rows[i] = w + h*width + r0 + uint(r.get_multidimensional_index(ushort(4*i))[1]);
    const short t = l.get_multidimensional_index(ushort(0))[1];
    device const float * in = x + min(t, short(T - 1))*256 + lj;
    const float live = t < T;
    FOR_UNROLL (ushort unit = 0; unit < 2; ++unit) {
        mp_unit<block_q6_K> u[4];
        FOR_UNROLL (ushort i = 0; i < 4; ++i) u[i].load(rows[i], unit, j);
        FOR_UNROLL (ushort g = 0; g < 4; ++g) {
            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                half4 p, q;
                u[i].step(g, p, q);
                FOR_UNROLL (ushort v = 0; v < 4; ++v) { r[4*i + v] = p[v]; r[16 + 4*i + v] = q[v]; }
            }
            device const float4 * y = (device const float4 *)(in + unit*128 + g*32);
            const float4 p = mp_near(live*y[0]), q = mp_near(live*y[4]);
            FOR_UNROLL (ushort v = 0; v < 4; ++v) { l[v] = p[v]; l[8 + v] = q[v]; }
            mm.run(l, r, c);
        }
    }
    FOR_UNROLL (ushort i = 0; i < 4; ++i) {
        auto at = c.get_multidimensional_index(ushort(4*i));
        if (int(at[1]) < T) part[(h*T + int(at[1]))*8 + int(at[0])/4] = 1.0f/(1.0f + exp(-float4(c[4*i], c[4*i+1], c[4*i+2], c[4*i+3])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id < T*8) {
        const uint token = id/8, first = r0 + 4*(id%8);
        float4 sum = 0;
        FOR_UNROLL (uint s = 0; s < 4; ++s)
            sum = fma(*(device const packed_float4 *)(hidden + (4*token + s)*width + first), part[s*T*8 + id], sum);
        *(device packed_float4 *)(dst + token*width + first) = scale*sum;
    }
}
"""

SLIM = r"""
// 16 outputs per threadgroup, for projections with few outputs and long inputs.
template<typename B, short SG>
kernel void kernel_mp_slim(
        constant ggml_metal_kargs_mul_mv & a,
        device const char * w, device const char * x, device float * dst,
        threadgroup float4 * part [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    matmul2d<matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto l = mm.template get_left_input_cooperative_tensor<float, half, float>();
    auto r = mm.template get_right_input_cooperative_tensor<float, half, float>();
    auto c = mm.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    FOR_UNROLL (ushort i = 0; i < 8; ++i) c[i] = 0;
    FOR_UNROLL (ushort i = 0; i < 16; ++i) l[i] = 0;
    const int r0 = tg.x*16;
    const short T = a.ne11;
    const ushort j = r.get_multidimensional_index(ushort(0))[0], lj = l.get_multidimensional_index(ushort(0))[0];
    device const B * rows[2];
    FOR_UNROLL (ushort i = 0; i < 2; ++i)
        rows[i] = (device const B *)(w + ulong(min(r0 + int(r.get_multidimensional_index(ushort(4*i))[1]), a.ne01 - 1))*a.nb01);
    const short t = l.get_multidimensional_index(ushort(0))[1];
    device const float * in = (device const float *)(x + ulong(min(t, short(T - 1)))*a.nb11) + lj;
    const float live = t < T;
    for (int unit = sg; unit < a.ne00/128; unit += SG) {
        mp_unit<B> u[2];
        FOR_UNROLL (ushort i = 0; i < 2; ++i) u[i].load(rows[i], unit, j);
        FOR_UNROLL (ushort g = 0; g < 4; ++g) {
            FOR_UNROLL (ushort i = 0; i < 2; ++i) {
                half4 p, q;
                u[i].step(g, p, q);
                FOR_UNROLL (ushort v = 0; v < 4; ++v) { r[4*i + v] = p[v]; r[8 + 4*i + v] = q[v]; }
            }
            device const float4 * y = (device const float4 *)(in + unit*128 + g*32);
            const float4 p = mp_near(live*y[0]), q = mp_near(live*y[4]);
            FOR_UNROLL (ushort v = 0; v < 4; ++v) { l[v] = p[v]; l[8 + v] = q[v]; }
            mm.run(l, r, c);
        }
    }
    FOR_UNROLL (ushort i = 0; i < 2; ++i) {
        auto at = c.get_multidimensional_index(ushort(4*i));
        if (int(at[1]) < T) part[(sg*T + int(at[1]))*4 + int(at[0])/4] = float4(c[4*i], c[4*i+1], c[4*i+2], c[4*i+3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id < T*4) {
        float4 sum = part[id];
        FOR_UNROLL (short s = 1; s < SG; ++s) sum += part[s*T*4 + id];
        const int row = r0 + 4*(id%4);
        FOR_UNROLL (short v = 0; v < 4; ++v) if (row + v < a.ne01) dst[ulong(id/4)*a.ne0 + row + v] = sum[v];
    }
}
typedef decltype(kernel_mp_slim<block_q8_0, 4>) kernel_mp_slim_t;
""" + "".join(f'template [[host_name("kernel_mp_slim_q8_0_{n}")]] kernel kernel_mp_slim_t kernel_mp_slim<block_q8_0, {n}>;\n' for n in (4, 8, 16))

ATTENTION = r"""
struct mp_attn_args {
    uint tokens, kvheads, list, parts;
    float scale; uint unused;
    ulong q_token, q_head, k_row, k_head, v_row, v_head, m_row;
};
// Selected keys of one token for the eight query heads that share a KV head. One SIMD
// group takes up to 32*B keys: first all scores, then their maximum, then the values.
template<ushort B>
kernel void kernel_mp_tile_attention(
        constant mp_attn_args & a, device const char * q, device const char * k, device const char * v,
        device const char * mask, device const int * list, device float * out,
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    const uint token = tg.x % a.tokens, group = tg.x/a.tokens, first = tg.y*32*B;
    device const int * entry = list + token*a.list + first;
    device const half * bias = (device const half *)(mask + token*a.m_row);
    device const char * keys = k + group*a.k_head, * values = v + group*a.v_head;
    device float * dst = out + ulong(token*a.kvheads + group)*8*a.parts*260;

    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> sm;
    auto l = sm.template get_left_input_cooperative_tensor<float, half, float>();
    auto r = sm.template get_right_input_cooperative_tensor<float, half, float>();
    auto c = sm.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    FOR_UNROLL (ushort i = 0; i < 16; ++i) l[i] = 0;
    // A lane holds inputs lk.. and lk+16.. of one head, and scores of keys cx.. and cx+16..
    const ushort h = l.get_multidimensional_index(ushort(0))[1], lk = l.get_multidimensional_index(ushort(0))[0];
    const ushort cx = c.get_multidimensional_index(ushort(0))[0];
    const ushort far = c.get_multidimensional_index(ushort(4))[1] == c.get_multidimensional_index(ushort(0))[1] ? 4 : 8;
    const ushort lfar = l.get_multidimensional_index(ushort(4))[1] == h ? 4 : 8;
    float4 query[8][2];
    {
        device const float4 * src = (device const float4 *)(q + token*a.q_token + (group*8 + h)*a.q_head) + lk/4;
        FOR_UNROLL (ushort s = 0; s < 8; ++s) { query[s][0] = float4(half4(src[8*s])); query[s][1] = float4(half4(src[8*s + 4])); }
    }
    ushort at[4];
    FOR_UNROLL (ushort i = 0; i < 4; ++i) at[i] = r.get_multidimensional_index(ushort(4*i))[1];
    const ushort rk = r.get_multidimensional_index(ushort(0))[0];

    float4 score[B][2];
    float top = -FLT_MAX/2;
    ushort blocks = 0;
    for (; blocks < B && first + blocks*32 < a.list && entry[blocks*32] >= 0; ++blocks) {
        device const int * e = entry + blocks*32;
        device const half4 * row[4]; bool live[4];
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            const int n = e[at[i]];
            live[i] = n >= 0;
            row[i] = (device const half4 *)(keys + ulong(max(n, 0))*a.k_row) + rk/4;
        }
        FOR_UNROLL (ushort i = 0; i < 16; ++i) c[i] = 0;
        FOR_UNROLL (ushort s = 0; s < 8; ++s) {
            FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                const half4 x = live[i] ? row[i][8*s] : half4(0), y = live[i] ? row[i][8*s + 4] : half4(0);
                FOR_UNROLL (ushort n = 0; n < 4; ++n) { r[4*i + n] = x[n]; r[16 + 4*i + n] = y[n]; }
            }
            FOR_UNROLL (ushort n = 0; n < 4; ++n) { l[n] = query[s][0][n]; l[lfar + n] = query[s][1][n]; }
            sm.run(l, r, c);
        }
        FOR_UNROLL (ushort n = 0; n < 4; ++n) {
            const int x = e[cx + n], y = e[cx + 16 + n];
            score[blocks][0][n] = c[n]*a.scale + (x < 0 ? -MAXHALF : float(bias[max(x, 0)]));
            score[blocks][1][n] = c[far + n]*a.scale + (y < 0 ? -MAXHALF : float(bias[max(y, 0)]));
        }
        top = max(top, max(max3(score[blocks][0].x, score[blocks][0].y, max(score[blocks][0].z, score[blocks][0].w)),
                           max3(score[blocks][1].x, score[blocks][1].y, max(score[blocks][1].z, score[blocks][1].w))));
    }
    // Lanes with the same head share its maximum and its sum.
    float4 lo = -FLT_MAX/2, hi = -FLT_MAX/2;
    if (h < 4) lo[h] = top; else if (h < 8) hi[h - 4] = top;
    lo = simd_max(lo); hi = simd_max(hi);
    top = h < 4 ? lo[h] : h < 8 ? hi[h - 4] : 0;
    const bool any = top > -MAXHALF/2;
    float sum = 0;
    for (ushort b = 0; b < blocks; ++b) {
        FOR_UNROLL (ushort n = 0; n < 2; ++n) {
            score[b][n] = any ? exp(score[b][n] - top) : float4(0);
            sum += dot(score[b][n], float4(1));
        }
    }
    float4 slo = 0, shi = 0;
    if (h < 4) slo[h] = sum; else if (h < 8) shi[h - 4] = sum;
    slo = simd_sum(slo); shi = simd_sum(shi);
    if (lane < 8) {
        dst[(lane*a.parts + tg.y)*260] = lane < 4 ? lo[lane] : hi[lane - 4];
        dst[(lane*a.parts + tg.y)*260 + 1] = lane < 4 ? slo[lane] : shi[lane - 4];
    }
    if (blocks == 0) return;

    matmul2d<matmul2d_descriptor(16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> vm;
    auto vl = vm.template get_left_input_cooperative_tensor<float, half, float>();
    auto vr = vm.template get_right_input_cooperative_tensor<float, half, float>();
    auto vc = vm.template get_destination_cooperative_tensor<decltype(vl), decltype(vr), float>();
    FOR_UNROLL (ushort i = 0; i < 16; ++i) vl[i] = 0;
    const ushort vfar = vl.get_multidimensional_index(ushort(4))[1] == vl.get_multidimensional_index(ushort(0))[1] ? 4 : 8;
    const ushort ofar = vc.get_multidimensional_index(ushort(4))[1] == vc.get_multidimensional_index(ushort(0))[1] ? 4 : 8;
    const ushort ox = vc.get_multidimensional_index(ushort(0))[0], oh = vc.get_multidimensional_index(ushort(0))[1];
    ushort dim[8], key[8];
    FOR_UNROLL (ushort i = 0; i < 8; ++i) { dim[i] = vr.get_multidimensional_index(ushort(4*i))[0]; key[i] = vr.get_multidimensional_index(ushort(4*i))[1]; }
    device const half4 * row[B][8];
    for (ushort b = 0; b < blocks; ++b) FOR_UNROLL (ushort i = 0; i < 8; ++i) {
        const int n = entry[b*32 + key[i]];
        // A padded key has zero weight, any row will do.
        row[b][i] = (device const half4 *)(values + ulong(max(n, 0))*a.v_row) + dim[i]/4;
    }
    for (ushort s = 0; s < 8; ++s) {
        FOR_UNROLL (ushort i = 0; i < 16; ++i) vc[i] = 0;
        for (ushort b = 0; b < blocks; ++b) {
            FOR_UNROLL (ushort i = 0; i < 8; ++i) {
                const half4 x = row[b][i][8*s];
                FOR_UNROLL (ushort n = 0; n < 4; ++n) vr[4*i + n] = x[n];
            }
            const float4 near = mp_near(1024.f*score[b][0]), far = mp_near(1024.f*score[b][1]); // small weights keep their bits
            FOR_UNROLL (ushort n = 0; n < 4; ++n) { vl[n] = near[n]; vl[vfar + n] = far[n]; }
            vm.run(vl, vr, vc);
        }
        if (oh < 8) {
            device float * to = dst + (oh*a.parts + tg.y)*260 + 4 + 32*s + ox;
            FOR_UNROLL (ushort n = 0; n < 4; ++n) { to[n] = vc[n]/1024.f; to[16 + n] = vc[ofar + n]/1024.f; }
        }
    }
}

typedef decltype(kernel_mp_tile_attention<8>) kernel_mp_tile_attention_t;
template [[host_name("kernel_mp_tile_attention_3")]] kernel kernel_mp_tile_attention_t kernel_mp_tile_attention<3>;
template [[host_name("kernel_mp_tile_attention_4")]] kernel kernel_mp_tile_attention_t kernel_mp_tile_attention<4>;
template [[host_name("kernel_mp_tile_attention_8")]] kernel kernel_mp_tile_attention_t kernel_mp_tile_attention<8>;

// Join the parts of one head and normalize.
kernel void kernel_mp_tile_attention_join(
        constant mp_attn_args & a, device const float * in, device float4 * dst,
        uint tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]]) {
    device const float * part = in + ulong(tg)*a.parts*260;
    float top = -FLT_MAX/2, sum = 0;
    for (uint p = 0; p < a.parts; ++p) if (part[p*260 + 1] > 0) top = max(top, part[p*260]);
    float4 x = 0;
    for (uint p = 0; p < a.parts; ++p) {
        const float s = part[p*260 + 1];
        if (!(s > 0)) continue;
        const float w = exp(part[p*260] - top);
        sum += s*w;
        x += w*((device const float4 *)(part + p*260 + 4))[id];
    }
    dst[ulong(tg)*64 + id] = sum > 0 ? x/sum : float4(0);
}
"""



def kernels(*parts):
    return "\n#ifdef GGML_METAL_HAS_TENSOR\n" + DECODE + "".join(parts) + "#endif\n"


KERNEL = kernels(DENSE, EXPERTS, GATE, SLIM, ATTENTION)   # everything, for the probes

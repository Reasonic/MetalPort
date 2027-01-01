// Qwen4's mix in 3 steps with dot products, weights in the file's order, FP32. What it calculates is in qwen4_plain.metal. The best one of a chip without a matrix unit
// for up to 4 rows; mix_tiles.metal takes more.
//
// Inputs are loaded from device memory into registers, once for 2 outputs or for all 4 streams. Measured on an M4 Max: the second product with its inputs in thread-group memory,
// loaded for every output, took 50 us more for each row after the first. Why is not proven.
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
// Rows that one pass takes: 1, 2, 3 or 4. More rows are passes of 4 side by side, the last one may calculate rows nobody asked for.
constant int W = rows < 4 ? rows : 4;
struct Q8 { half d; char q[32]; };
struct Q6 { uchar low[128]; uchar high[64]; char scales[16]; half d; };

// Step 1: the streams take what the last block owes, and each is normed over its 2,048 values. A thread group has one stream of one row.
kernel void mix_norm(device const float4 * old [[buffer(1)]], device const float4 * owed [[buffer(2)]], device const float * amount [[buffer(3)]], device const float4 * gamma [[buffer(4)]],
        device float4 * added [[buffer(5)]], device float4 * normed [[buffer(6)]],
        uint g [[threadgroup_position_in_grid]], uint id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float squares[16];
    const uint at = g*512 + id;
    const float4 v = fma(owed[g/4*512 + id], 2/(1 + exp(-amount[g])), old[at]);
    added[at] = v;
    const float part = simd_sum(dot(v, v));
    if (lane == 0) squares[sg] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(lane < 16 ? squares[lane] : 0.0f);
    normed[at] = v*(1/sqrt(total/2048 + 1e-6f))*gamma[g%4*512 + id];
}

// Step 2: 8,192 -> 260. 256 values get SiLU, 4 are the weights of the coming block's output. A thread group has 2 outputs, its 4 SIMD groups share the inputs.
kernel void mix_down(device const Q8 * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * low [[buffer(3)]], device float * next [[buffer(4)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[8][4];
    const int from = int(g.y)*4, row = int(g.x)*2;
    device const Q8 * a = w + row*256, * b = a + 256;
    const short eight = lane%4*8;
    float s0[4], s1[4];
    EVERY (short t = 0; t < W; ++t) { s0[t] = 0; s1[t] = 0; }
    x += from*8192 + eight;
    for (short k = sg*8 + lane/4; k < 256; k += 32) {
        device const packed_char4 * p = (device const packed_char4 *) (a[k].q + eight), * q = (device const packed_char4 *) (b[k].q + eight);
        const float4 p0 = float4(char4(p[0])), p1 = float4(char4(p[1])), q0 = float4(char4(q[0])), q1 = float4(char4(q[1]));
        const float d = a[k].d, e = b[k].d;
        EVERY (short t = 0; t < W; ++t) {
            device const float4 * y = (device const float4 *) (x + t*8192 + k*32);
            const float4 y0 = y[0], y1 = y[1];
            s0[t] += d*(dot(p0, y0) + dot(p1, y1));
            s1[t] += e*(dot(q0, y0) + dot(q1, y1));
        }
    }
    EVERY (short t = 0; t < W; ++t) { const float u = simd_sum(s0[t]), v = simd_sum(s1[t]); if (lane == 0) { parts[t][sg] = u; parts[t + 4][sg] = v; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg || lane >= 8 || lane%4 >= W) return;
    const int t = from + lane%4, r = row + lane/4;
    const float v = 0.25f*(parts[lane][0] + parts[lane][1] + parts[lane][2] + parts[lane][3]);
    if (r < 256) low[t*256 + r] = v/(1 + exp(-v)); else next[t*4 + r - 256] = v;
}

// Step 3: 256 -> 4 x 2,048 gates, and the mean of the gated streams. A SIMD group has one output of all four streams, a lane 8 of the 256 inputs.
template<bool HALF> inline void mix_up_run(device const Q6 * w, device const float * low, device const float * x, device float * out, device half * out16, uint2 g, ushort lane) {
    const int from = int(g.y)*4, o = g.x;
    const short part = lane/16, l = 2*(lane%16);
    float4 y0[4], y1[4]; float mixed[4];
    EVERY (short t = 0; t < W; ++t) {
        device const float * p = low + (from + t)*256 + 128*part + l;
        const float2 a = *(device const packed_float2 *) p, b = *(device const packed_float2 *) (p + 32), c = *(device const packed_float2 *) (p + 64), d = *(device const packed_float2 *) (p + 96);
        y0[t] = float4(a.x, b.x, c.x, d.x); y1[t] = float4(a.y, b.y, c.y, d.y); mixed[t] = 0;
    }
    EVERY (short h = 0; h < 4; ++h) {
        device const Q6 & k = w[h*2048 + o];
        device const uchar * q1 = k.low + 64*part + l, * q2 = q1 + 32, * q3 = k.high + 32*part + l;
        device const char * s = k.scales + 8*part + l/16;
        const float4 f = float4(s[0], s[2], s[4], s[6]);
        const float4 w0 = f*float4(int4(q1[0] & 15, q2[0] & 15, q1[0] >> 4, q2[0] >> 4) + int4((q3[0] & 3) << 4, (q3[0] & 12) << 2, q3[0] & 48, (q3[0] & 192) >> 2) - 32);
        const float4 w1 = f*float4(int4(q1[1] & 15, q2[1] & 15, q1[1] >> 4, q2[1] >> 4) + int4((q3[1] & 3) << 4, (q3[1] & 12) << 2, q3[1] & 48, (q3[1] & 192) >> 2) - 32);
        const float d = k.d;
        EVERY (short t = 0; t < W; ++t) mixed[t] = fma(x[(4*(from + t) + h)*2048 + o], 1/(1 + exp(-simd_sum(d*(dot(w0, y0[t]) + dot(w1, y1[t]))))), mixed[t]);
    }
    if (lane == 0) EVERY (short t = 0; t < W; ++t) { const float v = 0.25f*mixed[t]; out[(from + t)*2048 + o] = v; if (HALF) out16[(from + t)*2048 + o] = half(v); }
}
kernel void mix_up(device const Q6 * w [[buffer(1)]], device const float * low [[buffer(2)]], device const float * x [[buffer(3)]], device float * out [[buffer(4)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) { mix_up_run<false>(w, low, x, out, (device half *) out, g, lane); }
kernel void mix_up_half(device const Q6 * w [[buffer(1)]], device const float * low [[buffer(2)]], device const float * x [[buffer(3)]], device float * out [[buffer(4)]], device half * out16 [[buffer(5)]],
        uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) { mix_up_run<true>(w, low, x, out, out16, g, lane); }

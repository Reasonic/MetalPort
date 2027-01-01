// Qwen4's mix in 2 steps, weights in the file's order. What it calculates is in qwen4_plain.metal.
//
// The norm of a stream needs the squares of all its 2,048 values, and the first product needs the norm. But a product doesn't care when it is scaled. So the
// first step makes everything from the values without the norm, in slabs of 512 columns of one stream: the new streams, a share of the squares, and a share of each output.
// The second step puts the 16 shares together, and a thread group of it has 32 columns of all 4 streams.
constant int WIDTH = 2048, STREAMS = 4, LOW = 256, OUTPUTS = 260, SLABS = 16, COLUMNS = 512;
constant float EPS = 1e-6f;
constant int W = rows < 8 ? rows : 8;               // rows that a thread group takes. With more than 8, rows that nobody asked for may be calculated, there is room for them
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)

// One block of 32 weights of Q8_0 times its columns. x: [4 columns][row]
template<short MOST> inline void block8(device const uchar * w, threadgroup const float4 (* x)[MOST], thread float * total) {
    const float d = *(device const half *) w;
    device const packed_ushort4 * q = (device const packed_ushort4 *) (w + 2);
    float sum[MOST];
    EVERY (short t = 0; t < W; ++t) sum[t] = 0;
    EVERY (short i = 0; i < 4; ++i) {
        const ushort4 v = q[i];
        const float4 a = float4(as_type<char4>(v.xy)), b = float4(as_type<char4>(v.zw));
        EVERY (short t = 0; t < W; ++t) sum[t] += dot(a, x[2*i][t]) + dot(b, x[2*i + 1][t]);
    }
    EVERY (short t = 0; t < W; ++t) total[t] = fma(d, sum[t], total[t]);
}

// Groups: parts of the first 256 outputs (a lane has one) x slabs x sets of 8 rows. The first part also has the 4 amounts, a lane one block of them, and writes the streams.
template<short THREADS, short MOST> kernel void mix_slab(device const float * streams [[buffer(1)]], device const float * owed [[buffer(2)]], device const float * amount [[buffer(3)]], device const float * gamma [[buffer(4)]],
        device const uchar * down [[buffer(5)]], device float * added [[buffer(6)]], device float * parts [[buffer(7)]], device float * squares [[buffer(8)]], constant uint & amounts [[buffer(30)]],
        uint3 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 x[COLUMNS/4][MOST];
    threadgroup float share[MOST][THREADS/32], few[MOST][64];
    const int first = at.z*8, stream = at.y/4, from = at.y%4*COLUMNS, line = STREAMS*WIDTH/32*34;
    device const float4 * g = (device const float4 *) (gamma + stream*WIDTH + from);
    EVERY (short t = 0; t < W; ++t) {
        const int place = ((first + t)*STREAMS + stream)*WIDTH + from;
        const float f = 2/(1 + exp(-amount[(first + t)*STREAMS + stream]));
        device const float4 * old = (device const float4 *) (streams + place), * more = (device const float4 *) (owed + (first + t)*WIDTH + from);
        float sum = 0;
        EVERY (short i = 0; i < COLUMNS/4/THREADS; ++i) {
            const short n = id + i*THREADS;
            const float4 v = old[n] + f*more[n];
            if (at.x == 0) ((device float4 *) (added + place))[n] = v;
            sum += dot(v, v);
            x[n][t] = v*g[n];
        }
        sum = simd_sum(sum);
        if (lane == 0) share[t][sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (at.x == 0 && id < W) { float sum = 0; EVERY (short i = 0; i < THREADS/32; ++i) sum += share[id][i]; squares[(first + id)*SLABS + at.y] = sum; }

    const int output = at.x*THREADS + id;
    device const uchar * w = down + at.y*(COLUMNS/32*34);
    float total[MOST];
    EVERY (short t = 0; t < W; ++t) total[t] = 0;
    for (short b = 0; b < COLUMNS/32; ++b) block8<MOST>(w + output*line + b*34, x + 8*b, total);
    EVERY (short t = 0; t < W; ++t) parts[((first + t)*OUTPUTS + output)*SLABS + at.y] = total[t];
    if (!amounts || at.x) return;
    if (id < 64) {
        EVERY (short t = 0; t < W; ++t) total[t] = 0;
        block8<MOST>(w + (LOW + id/16)*line + id%16*34, x + 8*(id%16), total);
        EVERY (short t = 0; t < W; ++t) few[t][id] = total[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id < STREAMS*W) { float sum = 0; EVERY (short i = 0; i < 16; ++i) sum += few[id/STREAMS][id%STREAMS*16 + i]; parts[((first + id/STREAMS)*OUTPUTS + LOW + id%STREAMS)*SLABS + at.y] = sum; }
}
#define MIX_SLAB(T, M) template [[host_name("mix_slab_" #T "_" #M)]] kernel decltype(mix_slab<T, M>) mix_slab<T, M>;
MIX_SLAB(64, 4) MIX_SLAB(64, 8) MIX_SLAB(128, 4) MIX_SLAB(128, 8)

// Groups: 64 times 32 columns x sets of 8 rows. Four neighbours are the four streams of a column.
struct Join { uint amounts, half_too; };
// An output of the first product, from its 16 shares
inline float whole(device const float4 * parts, int row, int output, float4 scale) {
    device const float4 * q = parts + (row*OUTPUTS + output)*4;
    return dot(scale, float4(dot(q[0], 1), dot(q[1], 1), dot(q[2], 1), dot(q[3], 1)))/STREAMS;
}
template<short MOST> kernel void mix_join(device const float4 * parts [[buffer(1)]], device const float4 * squares [[buffer(2)]], device const float * gamma [[buffer(3)]], device const uchar * up [[buffer(4)]], device const float * added [[buffer(5)]],
        device float * next [[buffer(6)]], device float * input [[buffer(7)]], device half * input16 [[buffer(8)]], constant Join & p [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 low[LOW/4][MOST];
    const int first = at.y*8;
    float4 scale[MOST];                             // of each stream
    EVERY (short t = 0; t < W; ++t) {
        device const float4 * q = squares + (first + t)*4;
        scale[t] = 1/sqrt(float4(dot(q[0], 1), dot(q[1], 1), dot(q[2], 1), dot(q[3], 1))/WIDTH + EPS);
    }
    for (short n = id; n < LOW/4*W; n += 128) {
        const short t = n/(LOW/4), i = n%(LOW/4);
        float4 v;
        EVERY (short e = 0; e < 4; ++e) v[e] = whole(parts, first + t, 4*i + e, scale[t]);
        low[i][t] = v/(1 + exp(-v));
    }
    if (p.amounts && at.x == 0 && id < STREAMS*W) next[(first + id/STREAMS)*STREAMS + id%STREAMS] = whole(parts, first + id/STREAMS, LOW + id%STREAMS, scale[id/STREAMS]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One line of Q6_K, 256 weights: 128 bytes of low bits, 64 of high bits, 16 scales, and a scale of all
    const short stream = lane%4;
    const int column = at.x*32 + sg*8 + lane/4, place = stream*WIDTH + column;
    device const uchar * w = up + place*210;
    device const char * s = (device const char *) (w + 192);
    float sum[MOST];
    EVERY (short t = 0; t < W; ++t) sum[t] = 0;
    EVERY (short half_ = 0; half_ < 2; ++half_) EVERY (short j = 0; j < 8; j += 2) {
        device const uchar * l = w + 64*half_ + 4*j;
        const uint2 a = as_type<uint2>(ushort4(*(device const packed_ushort4 *) l)), b = as_type<uint2>(ushort4(*(device const packed_ushort4 *) (l + 32))), h = as_type<uint2>(ushort4(*(device const packed_ushort4 *) (w + 128 + 32*half_ + 4*j)));
        const uint2 codes[4] = {(a & 0x0f0f0f0fu) | (h << 4 & 0x30303030u), (b & 0x0f0f0f0fu) | (h << 2 & 0x30303030u), (a >> 4 & 0x0f0f0f0fu) | (h & 0x30303030u), (b >> 4 & 0x0f0f0f0fu) | (h >> 2 & 0x30303030u)};
        EVERY (short m = 0; m < 4; ++m) {
            const float f = s[8*half_ + 2*m + j/4];
            const float4 u = f*(float4(as_type<uchar4>(codes[m].x)) - 32), v = f*(float4(as_type<uchar4>(codes[m].y)) - 32);
            threadgroup const float4 (* y)[MOST] = low + 32*half_ + 8*m + j;
            EVERY (short t = 0; t < W; ++t) sum[t] += dot(u, y[0][t]) + dot(v, y[1][t]);
        }
    }
    const float d = *(device const half *) (w + 208), g = gamma[place];
    EVERY (short t = 0; t < W; ++t) {
        const float v = quad_sum(added[(first + t)*STREAMS*WIDTH + place]*scale[t][stream]*g/(1 + exp(-d*sum[t])))/STREAMS;
        if (stream == 0) { input[(first + t)*WIDTH + column] = v; if (p.half_too) input16[(first + t)*WIDTH + column] = half(v); }
    }
}
template [[host_name("mix_join_4")]] kernel decltype(mix_join<4>) mix_join<4>;
template [[host_name("mix_join_8")]] kernel decltype(mix_join<8>) mix_join<8>;

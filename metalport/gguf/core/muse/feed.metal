// Muse's feed-forward on chips without a matrix unit: owed = down(silu(gate(x))*up(x)), in two steps. For checks, and for short prompts: a thread
// group makes 8, 16, 24 or 32 rows, and its y says which of the prompt's tiles of so many rows.
//
// The weights are in the order q4.tiles16: a tile of 16 outputs x 256 inputs is what one SIMD group multiplies, in the order in which its lanes
// load it. The 4-bit codes become the FP16 numbers 8 + code/2 by moving bits. A tile's scales are applied once, at its end:
//     sum(x*(scale*code - minimum)) = 2*scale*sum(x*(8 + code/2)) - (16*scale + minimum)*sum(x)
// In memory 7.5*scale - minimum stands for the minimum.
// The products are of FP16 numbers, the sums are FP32.
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
constant int WIDTH = 6656, INNER = 19968, TILE = 2048;
constant ushort GROUPS = 8;         // SIMD groups of a thread group

// What a lane has of an 8x8 matrix: row fm, columns fn and fn + 1. And the lane that has a place.
inline short fm_of(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
inline short fn_of(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }
inline ushort lane_of(ushort m, ushort n) { return ((m & 3) << 1) | ((m & 4) << 2) | ((n >> 1) & 1) | ((n & 4) << 1); }

// 8*RT rows of inputs as a lane sees them: two rows of each 8.
template<short RT> struct Rows { device const half4 * x[RT][2]; };
template<short RT> inline Rows<RT> rows_of(device const half * inputs, int K, ushort lane) {
    Rows<RT> in;
    FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) in.x[r][e] = (device const half4 *) (inputs + (8*r + fn_of(lane) + e)*K) + fm_of(lane);
    return in;
}

// Tile u times block b of all rows, added to acc. `of`: the sums of the 256 inputs for the lane's rows.
template<short RT> inline void tile(thread float (& acc)[RT][2][2], device const uchar * weights, int tiles, uint u, thread const Rows<RT> & in, int b, thread const float (& of)[RT][2], ushort lane) {
    device const uint4 * codes = (device const uint4 *) (weights + ulong(u)*TILE) + lane;
    device const half2 * scales = (device const half2 *) (weights + ulong(tiles)*TILE) + u*16 + fm_of(lane);
    simdgroup_float8x8 sum[2][RT];
    FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short t = 0; t < 2; ++t) sum[t][r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    FOR_UNROLL (short c = 0; c < 4; ++c) {
        const uint4 q = codes[32*c];
        simdgroup_half8x8 x[RT][8];
        FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short h = 0; h < 2; ++h) FOR_UNROLL (short e = 0; e < 2; ++e) {
            const half4 v = in.x[r][e][16*(4*b + c) + 8*h];
            FOR_UNROLL (short s = 0; s < 4; ++s) x[r][4*h + s].thread_elements()[e] = v[s];
        }
        FOR_UNROLL (short t = 0; t < 2; ++t) FOR_UNROLL (short s = 0; s < 8; ++s) {
            const uint two = q[2*t + s/4], bits = s%4 == 0 ? two << 6 : s%4 == 1 ? two << 2 : s%4 == 2 ? two >> 2 : two >> 6;
            const half2 p = as_type<half2>((bits & 0x03c003c0u) | 0x48004800u);
            simdgroup_half8x8 w;
            w.thread_elements()[0] = p.x; w.thread_elements()[1] = p.y;
            FOR_UNROLL (short r = 0; r < RT; ++r) simdgroup_multiply_accumulate(sum[t][r], w, x[r][s], sum[t][r]);
        }
    }
    FOR_UNROLL (short t = 0; t < 2; ++t) {
        const float2 scale = float2(scales[8*t]);
        const float rest = scale.y - 23.5f*scale.x;
        FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) acc[r][t][e] = fma(2*scale.x, sum[t][r].thread_elements()[e], fma(rest, of[r][e], acc[r][t][e]));
    }
}

// gate, up and silu(gate)*up: a thread group makes 16 values of each row, and leaves their sum for down. The values are written in FP16 as
// they are. feed.mm says why they fit, so nobody has to look for a row's largest value first.
template<short RT>
kernel void muse_feed_open(device const uchar * gate [[buffer(1)]], device const uchar * up [[buffer(2)]], device const half * inputs [[buffer(3)]], device const float * factor [[buffer(4)]],
        device const float * sums [[buffer(5)]], device half * out [[buffer(6)]], device float * shares [[buffer(7)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int blocks = WIDTH/256, tiles = blocks*INNER/16;
    const uint tg = at.x, row = at.y*8*RT;
    inputs += row*WIDTH; factor += row; sums += row*blocks; out += row*INNER; shares += row*(INNER/16);
    threadgroup float part[GROUPS][2][RT*128];
    const Rows<RT> in = rows_of<RT>(inputs, WIDTH, lane);
    float acc[2][RT][2][2] = {};
    for (int i = sg; i < 2*blocks; i += GROUPS) {          // gate's tiles, then up's
        const short k = i >= blocks;
        const int b = i - k*blocks;
        float of[RT][2], now[RT][2][2] = {};
        FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) of[r][e] = sums[(8*r + fn_of(lane) + e)*blocks + b];
        tile<RT>(now, k ? up : gate, tiles, tg*blocks + b, in, b, of, lane);
        FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short t = 0; t < 2; ++t) FOR_UNROLL (short e = 0; e < 2; ++e) acc[k][r][t][e] += now[r][t][e];
    }
    FOR_UNROLL (short k = 0; k < 2; ++k) FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short t = 0; t < 2; ++t) FOR_UNROLL (short e = 0; e < 2; ++e) part[sg][k][(r*2 + t)*64 + 2*lane + e] = acc[k][r][t][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int n = 2*sg + lane/16; n < 8*RT; n += 2*GROUPS) {         // a SIMD group: 16 values of two rows
        const int m = lane%16, place = ((n/8)*2 + m/8)*64 + 2*lane_of(m%8, n%8) + n%2;
        float2 v = 0;
        FOR_UNROLL (ushort g = 0; g < GROUPS; ++g) v += float2(part[g][0][place], part[g][1][place]);
        v *= factor[n];
        const half h = half(clamp(v.x/(1 + exp(-v.x))*v.y, -65504.0f, 65504.0f));
        out[n*INNER + tg*16 + m] = h;
        const float first = simd_sum(lane < 16 ? float(h) : 0.0f), second = simd_sum(lane < 16 ? 0.0f : float(h));
        if (m == 0) shares[n*(INNER/16) + tg] = lane ? second : first;
    }
}
template [[host_name("muse_feed_open_8")]] kernel decltype(muse_feed_open<1>) muse_feed_open<1>;
template [[host_name("muse_feed_open_16")]] kernel decltype(muse_feed_open<2>) muse_feed_open<2>;
template [[host_name("muse_feed_open_24")]] kernel decltype(muse_feed_open<3>) muse_feed_open<3>;
template [[host_name("muse_feed_open_32")]] kernel decltype(muse_feed_open<4>) muse_feed_open<4>;

// down. shares: the sum of each 16 of its inputs.
template<short RT>
kernel void muse_feed_down(device const uchar * weights [[buffer(1)]], device const half * inputs [[buffer(2)]], device const float * shares [[buffer(3)]], device float * owed [[buffer(4)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int blocks = INNER/256, tiles = blocks*WIDTH/16;
    const uint tg = at.x, row = at.y*8*RT;
    inputs += row*INNER; shares += row*(INNER/16); owed += row*WIDTH;
    threadgroup float part[GROUPS][RT*128];
    const Rows<RT> in = rows_of<RT>(inputs, INNER, lane);
    float acc[RT][2][2] = {};
    for (int b = sg; b < blocks; b += GROUPS) {
        float of[RT][2];
        FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) {
            device const float4 * s = (device const float4 *) (shares + (8*r + fn_of(lane) + e)*(INNER/16)) + 4*b;
            of[r][e] = dot(s[0] + s[1] + s[2] + s[3], float4(1));
        }
        tile<RT>(acc, weights, tiles, tg*blocks + b, in, b, of, lane);
    }
    FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short t = 0; t < 2; ++t) FOR_UNROLL (short e = 0; e < 2; ++e) part[sg][(r*2 + t)*64 + 2*lane + e] = acc[r][t][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int n = 2*sg + lane/16; n < 8*RT; n += 2*GROUPS) {
        const int m = lane%16, place = ((n/8)*2 + m/8)*64 + 2*lane_of(m%8, n%8) + n%2;
        float s = 0;
        FOR_UNROLL (ushort g = 0; g < GROUPS; ++g) s += part[g][place];
        owed[n*WIDTH + tg*16 + m] = s;
    }
}
template [[host_name("muse_feed_down_8")]] kernel decltype(muse_feed_down<1>) muse_feed_down<1>;
template [[host_name("muse_feed_down_16")]] kernel decltype(muse_feed_down<2>) muse_feed_down<2>;
template [[host_name("muse_feed_down_24")]] kernel decltype(muse_feed_down<3>) muse_feed_down<3>;
template [[host_name("muse_feed_down_32")]] kernel decltype(muse_feed_down<4>) muse_feed_down<4>;

// Only for t_muse_feed: today's steps of the same part (weights in the order of build_t_compact), and pure reading of the new order.
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
struct Sizes { int K, M; };
inline short fm_of(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
inline short fn_of(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }
// A row to FP16 with a power of two as factor, and the sum of each 256.
kernel void then_inputs(device const float * x [[buffer(1)]], device half * out [[buffer(2)]], device float * factor [[buffer(3)]], device float * sums [[buffer(4)]], constant Sizes & a [[buffer(30)]],
        uint n [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float top[8], share[8][128];
    float most = 0;
    for (int i = id; i < a.K; i += 256) most = max(most, abs(x[n*a.K + i]));
    most = simd_max(most);
    if (lane == 0) top[sg] = most;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    most = 0;
    FOR_UNROLL (short i = 0; i < 8; ++i) most = max(most, top[i]);
    const float step = exp2(ceil(log2(max(most, 1e-20f)))), scale = 1/step;
    for (int i = id; i < a.K; i += 256) {
        const half v = half(x[n*a.K + i]*scale);
        out[n*a.K + i] = v;
        const float s = simd_sum(float(v));
        if (lane == 0) share[sg][i/256] = s;
    }
    if (id == 0) factor[n] = step;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id < a.K/256) { float s = 0; FOR_UNROLL (short i = 0; i < 8; ++i) s += share[i][id]; sums[n*(a.K/256) + id] = s; }
}
kernel void then_swiglu(device const float * gate [[buffer(1)]], device const float * up [[buffer(2)]], device float * out [[buffer(3)]], uint i [[thread_position_in_grid]]) { out[i] = gate[i]/(1 + exp(-gate[i]))*up[i]; }
template<short RT>
kernel void then_product(device const uchar * weights [[buffer(1)]], device const half * inputs [[buffer(2)]], device float * dst [[buffer(3)]], device const float * steps [[buffer(4)]], device const float * sums [[buffer(5)]], constant Sizes & a [[buffer(30)]],
        uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8*RT*128];
    const short fm = fm_of(lane), fn = fn_of(lane); const int blocks = a.K/256;
    device const half4 * x[RT][2]; device const float * all[RT][2]; device const uchar * w[2];
    FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) { const int n = 8*r + fn + e; x[r][e] = (device const half4 *) (inputs + n*a.K) + fm; all[r][e] = sums + n*blocks; }
    FOR_UNROLL (short t = 0; t < 2; ++t) w[t] = weights + ulong(tg*16 + 8*t + fm)*(blocks*132);
    float acc[RT][2][2] = {};
    for (int b = sg; b < blocks; b += 8) {
        simdgroup_float8x8 sum[2][RT];
        FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short t = 0; t < 2; ++t) sum[t][r] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short c = 0; c < 4; ++c) {
            simdgroup_half8x8 in[RT][8];
            FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short h = 0; h < 2; ++h) FOR_UNROLL (short e = 0; e < 2; ++e) { const half4 v = x[r][e][16*(4*b + c) + 8*h]; FOR_UNROLL (short s = 0; s < 4; ++s) in[r][4*h + s].thread_elements()[e] = v[s]; }
            FOR_UNROLL (short t = 0; t < 2; ++t) {
                const ushort4 v = *(device const ushort4 *) (w[t] + 32*(4*b + c) + 4*fn); const uint2 q = uint2(as_type<uint>(v.xz), as_type<uint>(v.yw));
                FOR_UNROLL (short s = 0; s < 8; ++s) {
                    const uint two = q[s%4/2], bits = s < 4 ? (s%2 ? two >> 2 : two << 6) : (s%2 ? two >> 6 : two << 2); const half2 p = as_type<half2>((bits & 0x03c003c0u) | 0x48004800u);
                    simdgroup_half8x8 m; m.thread_elements()[0] = p.x; m.thread_elements()[1] = p.y;
                    FOR_UNROLL (short r = 0; r < RT; ++r) simdgroup_multiply_accumulate(sum[t][r], m, in[r][s], sum[t][r]);
                }
            }
        }
        FOR_UNROLL (short t = 0; t < 2; ++t) { const float2 scale = float2(((device const half2 *) (w[t] + blocks*128))[b]); FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short e = 0; e < 2; ++e) acc[r][t][e] = fma(2*scale.x, sum[t][r].thread_elements()[e], fma(-16*scale.x - scale.y, all[r][e][b], acc[r][t][e])); }
    }
    FOR_UNROLL (short r = 0; r < RT; ++r) FOR_UNROLL (short t = 0; t < 2; ++t) FOR_UNROLL (short e = 0; e < 2; ++e) part[((sg*RT + r)*2 + t)*64 + 2*lane + e] = acc[r][t][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = sg*32 + lane; i < RT*128; i += 256) { float s = 0; for (short g = 0; g < 8; ++g) s += part[g*RT*128 + i]; const short l = i%64/2; dst[(i/128*8 + fn_of(l) + i%2)*a.M + tg*16 + i/64%2*8 + fm_of(l)] = s*steps[i/128*8 + fn_of(l) + i%2]; }
}
template [[host_name("then_product_8")]] kernel decltype(then_product<1>) then_product<1>;
template [[host_name("then_product_16")]] kernel decltype(then_product<2>) then_product<2>;
// The new order's tiles and scales, read with the same thread groups and nothing else.
kernel void only_read(device const uchar * weights [[buffer(1)]], device float * out [[buffer(2)]], constant Sizes & a [[buffer(30)]], uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int blocks = a.K/256; uint4 seen = 0; float2 some = 0;
    for (int b = sg; b < blocks; b += 8) {
        const uint u = tg*blocks + b; device const uint4 * q = (device const uint4 *) (weights + ulong(u)*2048) + lane; device const half2 * s = (device const half2 *) (weights + ulong(a.M/16*blocks)*2048) + u*16 + fm_of(lane);
        FOR_UNROLL (short c = 0; c < 4; ++c) seen |= q[32*c];
        some += float2(s[0] + s[8]);
    }
    if (seen.x == 0x12345u && seen.y == seen.z + seen.w && some.x == 7) out[0] = some.y;       // never, but the compiler can't know
}

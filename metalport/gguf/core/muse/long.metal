// Muse's prompts from about 65 tokens on: kernels for many rows, written for the GPU of an M1 to M4 (matrix tiles of 8 x 8). Fast mode only.
// How they follow each other is in long.mm. Every weight is in the order "row": the 4-bit codes of a row, 128 bytes for 256 columns, then
// a half2 (scale, minimum) for each 256 columns. Inputs of a product lie in tiles: [64 tokens][columns/8][token][8 columns], in FP16.
struct Long { int K, M, N, row, pitch, first, window; float pre, post; };
#define UNROLL _Pragma("clang loop unroll(full)") for

static inline float code(device const uchar * row, int blocks, int c) {
    const uchar b = row[c/64*32 + c%32];
    const float2 pair = float2(((device const half2 *) (row + blocks*128))[c/256]);
    return pair.x*(c & 32 ? b >> 4 : b & 15) - pair.y;
}
static inline device half4 * tile(device half * to, int K, uint token, int column) {
    return (device half4 *) (to + ulong(token/64)*64*K + column/8*512 + token%64*8 + column%8);
}

// The stream of a prompt: each token's row of the table, normed. One SIMD group for a token.
kernel void long_embed(constant Long & a [[buffer(30)]], device const uint * ids [[buffer(1)]], device const uchar * table [[buffer(2)]], device float * stream [[buffer(3)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int blocks = a.K/256;
    table += ulong(ids[n])*(blocks*132);
    float sum = 0;
    for (int c = lane; c < a.K; c += 32) { const float v = code(table, blocks, c); sum += v*v; }
    const float scale = 1/sqrt(simd_sum(sum)/a.K + a.pre);
    for (int c = lane; c < a.K; c += 32) stream[ulong(n)*a.K + c] = code(table, blocks, c)*scale;
}

// Adds what the last part owes, and norms the sum for the next one. One SIMD group for a token. The first join of a prompt has nothing to add.
template<bool FIRST>
kernel void long_join(constant Long & a [[buffer(30)]], device const float4 * stream [[buffer(1)]], device const float4 * owed [[buffer(2)]], device const float4 * post [[buffer(3)]],
        device const float4 * norm [[buffer(4)]], device float4 * added [[buffer(5)]], device half * tiles [[buffer(6)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int fours = a.K/4;
    stream += ulong(n)*fours; owed += ulong(n)*fours; added += ulong(n)*fours;
    float scale = 0, sum = 0;
    if (!FIRST) {
        for (int i = lane; i < fours; i += 32) sum += length_squared(owed[i]);
        scale = 1/sqrt(simd_sum(sum)/a.K + a.post);
    }
    sum = 0;
    for (int i = lane; i < fours; i += 32) {
        float4 v = stream[i];
        if (!FIRST) v += owed[i]*scale*post[i];
        added[i] = v;
        sum += length_squared(v);
    }
    scale = 1/sqrt(simd_sum(sum)/a.K + a.pre);
    for (int i = lane; i < fours; i += 32) *tile(tiles, a.K, n, 4*i) = half4(added[i]*scale*norm[i]);
}
template [[host_name("long_join")]] kernel decltype(long_join<false>) long_join<false>;
template [[host_name("long_join_first")]] kernel decltype(long_join<true>) long_join<true>;

// Weights as FP16 in tiles: [32 rows][columns/8][row/8][8 columns][8 rows]. A thread has eight rows and 16 columns, so each write is 16 bytes in a run.
static inline void sixteen(device const uchar * row, int blocks, int k, thread half4x4 & to) {
    const short g = k/16%16;
    device const uchar * q = row + k/256*128 + g/4*32 + (g & 1)*16;
    const float2 pair = float2(((device const half2 *) (row + blocks*128))[k/256]);
    const float step = g & 2 ? pair.x/16 : pair.x;
    const uchar mask = g & 2 ? 0xF0 : 0x0F;
    UNROLL (short i = 0; i < 16; ++i) to[i/4][i%4] = half(step*(q[i] & mask) - pair.y);
}
kernel void long_unpack(constant Long & a [[buffer(30)]], device const uchar * w [[buffer(1)]], device half4 * out [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    const uint i = at.x, eight = at.y;
    const int blocks = a.K/256;
    half4x4 v[8];
    UNROLL (short r = 0; r < 8; ++r) sixteen(w + ulong(a.row + eight*8 + r)*(blocks*132), blocks, i*16, v[r]);
    device half4 * to = out + ulong(eight/4)*(8*a.K) + i*128 + eight%4*16;
    UNROLL (short k = 0; k < 16; ++k) {
        device half4 * line = to + k/8*64 + k%8*2;
        line[0] = half4(v[0][k/4][k%4], v[1][k/4][k%4], v[2][k/4][k%4], v[3][k/4][k%4]);
        line[1] = half4(v[4][k/4][k%4], v[5][k/4][k%4], v[6][k/4][k%4], v[7][k/4][k%4]);
    }
}

// 64 tokens x 32 rows for a SIMD group: [tokens][pitch].
kernel void long_product(constant Long & a [[buffer(30)]], device const half * w [[buffer(1)]], device const half * x [[buffer(2)]], device float * out [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 sum[32];
    UNROLL (short i = 0; i < 32; ++i) sum[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    w += ulong(tg.y)*32*a.K; x += ulong(tg.x)*64*a.K;
    for (int k = 0; k < a.K; k += 8, w += 256, x += 512) {
        simdgroup_half8x8 ws[4], xs[8];
        UNROLL (short i = 0; i < 4; ++i) simdgroup_load(ws[i], w + 64*i, 8, 0, false);
        UNROLL (short i = 0; i < 8; ++i) simdgroup_load(xs[i], x + 64*i, 8, 0, false);
        UNROLL (short i = 0; i < 32; ++i) simdgroup_multiply_accumulate(sum[i], xs[i/4], ws[i%4], sum[i]);
    }
    out += ulong(tg.x)*64*a.pitch + tg.y*32;
    UNROLL (short i = 0; i < 32; ++i) simdgroup_store(sum[i], out + 8*(i%4) + ulong(8)*a.pitch*(i/4), a.pitch, 0, false);
}

// Queries and keys: normed and turned by their position. Keys and values go to their place in the store: [keys of 2 heads, values of 2 heads][M tokens][128].
static inline half4 turned(float4 x, float2 c, float2 s) { return half4(x.x*c.x - x.y*s.x, x.x*s.x + x.y*c.x, x.z*c.y - x.w*s.y, x.z*s.y + x.w*c.y); }
kernel void long_heads(constant Long & a [[buffer(30)]], device const float4 * q [[buffer(1)]], device const float4 * k [[buffer(2)]], device const float4 * v [[buffer(3)]],
        device const float4 * q_norm [[buffer(4)]], device const float4 * k_norm [[buffer(5)]], device half4 * queries [[buffer(6)]], device half4 * store [[buffer(7)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint position = a.first + n;
    const float2 angle = float(position)*exp2(-log2(500000.f)/64*float2(2*lane, 2*lane + 1)), c = cos(angle), s = sin(angle);
    for (ushort h = 0; h < 32; ++h) {
        const float4 x = q[(ulong(n)*32 + h)*32 + lane];
        queries[(ulong(n)*32 + h)*32 + lane] = turned(x/sqrt(simd_sum(length_squared(x))/128 + a.pre)*q_norm[lane], c, s);
    }
    for (ushort h = 0; h < 2; ++h) {
        const float4 x = k[(ulong(n)*2 + h)*32 + lane];
        store[(ulong(h)*a.M + position)*32 + lane] = turned(x/sqrt(simd_sum(length_squared(x))/128 + a.pre)*k_norm[lane], c, s);
        store[(ulong(2 + h)*a.M + position)*32 + lane] = half4(v[(ulong(n)*2 + h)*32 + lane]);
    }
}

// A plain attention until the better one is there: 8 queries of one head for a SIMD group, 32 keys at a time. Query and key are normed, and the norm's weight is
// 3.87, so a score stays within 44 on both sides. exp of that fits into FP32, and no score has to be taken off first.
kernel void long_attention(constant Long & a [[buffer(30)]], device const half * queries [[buffer(1)]], device const half * store [[buffer(2)]], device float * out [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]) {
    constexpr short D = 128, T = D/8;
    threadgroup float shared[4*256];
    threadgroup float * s = shared + group*256;
    const int row = tg.x*32 + group*8, head = tg.y, here = a.first + row, last = a.first + min(a.N, row + 8);
    if (row >= a.N) return;
    device const half * keys = store + ulong(head/16)*a.M*D, * values = store + ulong(2 + head/16)*a.M*D;
    queries += (ulong(row)*32 + head)*D;
    simdgroup_half8x8 q[T];
    simdgroup_float8x8 o[T];
    UNROLL (short i = 0; i < T; ++i) { simdgroup_load(q[i], queries + 8*i, 32*D, 0, false); o[i] = make_filled_simdgroup_matrix<float, 8>(0.f); }
    float sum[8] = {};
    for (int c = a.window ? max(0, here - a.window + 1)/32*32 : 0; c < last; c += 32) {
        UNROLL (short j = 0; j < 4; ++j) {
            simdgroup_float8x8 m = make_filled_simdgroup_matrix<float, 8>(0.f);
            UNROLL (short i = 0; i < T; ++i) { simdgroup_half8x8 k; simdgroup_load(k, keys + ulong(c + 8*j)*D + 8*i, D, 0, true); simdgroup_multiply_accumulate(m, q[i], k, m); }
            simdgroup_store(m, s + 8*j, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL (short r = 0; r < 8; ++r) {
            const int age = here + r - (c + lane);
            const float p = age >= 0 && (!a.window || age < a.window) ? exp(s[32*r + lane]*0.08838834764831845f) : 0;       // 1/sqrt(128)
            sum[r] += simd_sum(p);
            s[32*r + lane] = p;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL (short j = 0; j < 4; ++j) {
            simdgroup_float8x8 p;
            simdgroup_load(p, s + 8*j, 32, 0, false);
            UNROLL (short i = 0; i < T; ++i) { simdgroup_half8x8 v; simdgroup_load(v, values + ulong(c + 8*j)*D + 8*i, D, 0, false); simdgroup_multiply_accumulate(o[i], p, v, o[i]); }
        }
    }
    for (short i = lane; i < 64; i += 32) s[i] = i%9 ? 0 : 1/sum[i/9];      // each row by its sum
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 share;
    simdgroup_load(share, s, 8, 0, false);
    out += (ulong(row)*32 + head)*D;
    UNROLL (short i = 0; i < T; ++i) { simdgroup_float8x8 y; simdgroup_multiply(y, share, o[i]); simdgroup_store(y, out + 8*i, 32*D, 0, false); }
}

// The attention's gate, and the input of its output product. One SIMD group for a token.
kernel void long_gate(constant Long & a [[buffer(30)]], device const float4 * x [[buffer(1)]], device const float4 * gate [[buffer(2)]], device half * tiles [[buffer(3)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    x += ulong(n)*(a.K/4); gate += ulong(n)*(a.K/4);
    for (int i = lane; i < a.K/4; i += 32) *tile(tiles, a.K, n, 4*i) = half4(x[i]/(1 + exp(-gate[i])));
}

// SwiGLU, and the input of the last product.
kernel void long_glu(constant Long & a [[buffer(30)]], device const float4 * up [[buffer(1)]], device const float4 * gate [[buffer(2)]], device half * tiles [[buffer(3)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    up += ulong(n)*(a.K/4); gate += ulong(n)*(a.K/4);
    for (int i = lane; i < a.K/4; i += 32) *tile(tiles, a.K, n, 4*i) = half4(clamp(gate[i]/(1 + exp(-gate[i]))*up[i], -65000.f, 65000.f));
}

// The output table for a few tokens: a.N inputs, one SIMD group for a row of the table. Inputs in tiles, a.row is the first token.
kernel void long_table(constant Long & a [[buffer(30)]], device const uchar * table [[buffer(1)]], device const half * tiles [[buffer(2)]], device float * scores [[buffer(3)]],
        uint m [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int blocks = a.K/256;
    table += ulong(m)*(blocks*132);
    float sum[16] = {};
    for (int c = lane; c < a.K; c += 32) {
        const float w = code(table, blocks, c);
        for (int n = 0; n < a.N; ++n) { const uint t = a.row + n; sum[n] += w*float(tiles[ulong(t/64)*64*a.K + c/8*512 + t%64*8 + c%8]); }
    }
    for (int n = 0; n < a.N; ++n) { const float y = simd_sum(sum[n]); if (lane == 0) scores[ulong(n)*a.M + m] = 20*tanh(y*(0.1961161345243454f/20)); }
}

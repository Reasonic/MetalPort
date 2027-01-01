// The plain way of every part of Muse: straight from the formula, one SIMD group for each result. It runs on every chip with SIMD groups of 32,
// and the faster ways are compared with it. The products are in plain.metal.
#include "unpack.metalh"

constant int WIDTH = 6656, INNER = 19968, HEADS = 32, SHARED = 2, HEAD = 128, TOKENS = 202048, WINDOW = 2048, BLOCK = 256;
constant float PRE = 1e-5f, POST = 1e-8f, ROPE = 500000, SCALE = 0.1961161345243454f, CAP = 20;

// The embedding of the rows' tokens, normed: where the stream starts. Nothing is owed yet. Groups: rows
kernel void muse_plain_embed(device const uchar * w [[buffer(1)]], device const Line * lines [[buffer(2)]], device float * stream [[buffer(3)]], device float * owed [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    w += ulong(lines[row].token)*Q4_K::bytes(WIDTH);
    float v[7][32], sum = 0;
    for (int n = lane, k = 0; n < WIDTH/32; n += 32, ++k) { Q4_K::get(w, n, v[k]); for (int i = 0; i < 32; ++i) sum += v[k][i]*v[k][i]; }
    const float f = 1/sqrt(simd_sum(sum)/WIDTH + PRE);
    for (int n = lane, k = 0; n < WIDTH/32; n += 32, ++k) for (int i = 0; i < 32; ++i) { stream[row*WIDTH + n*32 + i] = v[k][i]*f; owed[row*WIDTH + n*32 + i] = 0; }
}

// Norm of what is owed, sum, norm for the coming part. Groups: rows
kernel void muse_plain_join(device const float * stream [[buffer(1)]], device const float * owed [[buffer(2)]], device const float * post [[buffer(3)]], device const float * norm [[buffer(4)]],
        device float * added [[buffer(5)]], device float * input [[buffer(6)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int from = row*WIDTH;
    float v[WIDTH/32], sum = 0;
    for (int n = 0; n < WIDTH/32; ++n) { v[n] = owed[from + n*32 + lane]; sum += v[n]*v[n]; }
    float f = 1/sqrt(simd_sum(sum)/WIDTH + POST);
    sum = 0;
    for (int n = 0; n < WIDTH/32; ++n) {
        const int i = n*32 + lane;
        v[n] = stream[from + i] + v[n]*f*post[i];
        added[from + i] = v[n];
        sum += v[n]*v[n];
    }
    f = 1/sqrt(simd_sum(sum)/WIDTH + PRE);
    for (int n = 0; n < WIDTH/32; ++n) input[from + n*32 + lane] = v[n]*f*norm[n*32 + lane];
}
// The same input in FP16, with the sum of each 256 values. Groups: rows x 256 values
kernel void muse_plain_half(device const float * input [[buffer(1)]], device half * input16 [[buffer(2)]], device float * factor [[buffer(3)]], device float * sums [[buffer(4)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int from = at.x*WIDTH + at.y*256 + lane;
    float sum = 0;
    for (int i = 0; i < 256; i += 32) { const half v = half(input[from + i]); input16[from + i] = v; sum += float(v); }
    sum = simd_sum(sum);
    if (lane == 0) { sums[at.x*(WIDTH/256) + at.y] = sum; factor[at.x] = 1; }
}

// SiLU(gate)*up. Groups: rows
kernel void muse_plain_glu(device const float * gate [[buffer(1)]], device const float * up [[buffer(2)]], device float * out [[buffer(3)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    for (int i = row*INNER + lane, n = 0; n < INNER/32; ++n, i += 32) out[i] = gate[i]/(1 + exp(-gate[i]))*up[i];
}

// Attention. Blocks of 256 tokens: keys of both heads, then values of both heads, in FP16
struct Block { device half * at; };
struct Share { uint at, window; };
static device half * place(device const Block * table, uint at, uint token, uint part) { return table[token/BLOCK].at + at/2 + (part*BLOCK + token%BLOCK)*HEAD; }

// A head's norm, and its rotation in layers with a window: neighbours are a pair
static void ready(device const float * in, device const float * gamma, bool turned, uint position, ushort lane, thread float * v) {
    float sum = 0;
    for (int n = 0; n < 4; ++n) { v[n] = in[n*32 + lane]; sum += v[n]*v[n]; }
    const float f = 1/sqrt(simd_sum(sum)/HEAD + PRE);
    for (int n = 0; n < 4; ++n) {
        const int i = n*32 + lane;
        v[n] *= f*gamma[i];
        if (!turned) continue;
        const float other = simd_shuffle_xor(v[n], 1), a = float(position)*pow(ROPE, -float(i/2*2)/HEAD), c = cos(a), s = sin(a);
        v[n] = i%2 ? other*s + v[n]*c : v[n]*c - other*s;
    }
}
// Groups: heads x rows
kernel void muse_plain_query(constant Check & c [[buffer(0)]], device const float * in [[buffer(1)]], device const float * gamma [[buffer(2)]], device const Line * lines [[buffer(3)]], device float * out [[buffer(4)]], constant Share & p [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int from = (at.y*HEADS + at.x)*HEAD;
    float v[4];
    ready(in + from, gamma, p.window, c.first + lines[at.y].depth, lane, v);
    for (int n = 0; n < 4; ++n) out[from + n*32 + lane] = v[n];
}
kernel void muse_plain_store(constant Check & c [[buffer(0)]], device const float * k [[buffer(1)]], device const float * v [[buffer(2)]], device const float * gamma [[buffer(3)]], device const Line * lines [[buffer(4)]],
        device const Block * table [[buffer(5)]], constant Share & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int from = (at.y*SHARED + at.x)*HEAD;
    device half * keys = place(table, p.at, c.stored + at.y, at.x), * values = place(table, p.at, c.stored + at.y, SHARED + at.x);
    float x[4];
    ready(k + from, gamma, p.window, c.first + lines[at.y].depth, lane, x);
    for (int n = 0; n < 4; ++n) { keys[n*32 + lane] = half(x[n]); values[n*32 + lane] = half(v[from + n*32 + lane]); }
}
// A lane has every 32nd token. First the largest score, then the shares. Groups: heads x rows
kernel void muse_plain_attention(constant Check & c [[buffer(0)]], device const float * queries [[buffer(1)]], device const Block * table [[buffer(2)]], device const float * gate [[buffer(3)]], device const Line * lines [[buffer(4)]],
        device float * out [[buffer(5)]], constant Share & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = at.y, head = at.x/(HEADS/SHARED), position = c.first + lines[row].depth, sees = lines[row].sees;
    const int from = (row*HEADS + at.x)*HEAD;
    const uint first = p.window && position >= uint(WINDOW) ? position - WINDOW + 1 : 0;        // stored tokens lie at their position
    float q[HEAD], sum = 0, top = -INFINITY, res[HEAD];
    for (int i = 0; i < HEAD; ++i) { q[i] = queries[from + i]; res[i] = 0; }
    for (int pass = 0; pass < 2; ++pass) {
        for (uint t = first + lane; t < c.stored + uint(rows); t += 32) {
            if (t >= c.stored && !(sees >> (t - c.stored) & 1)) continue;
            device const half * k = place(table, p.at, t, head), * v = place(table, p.at, t, SHARED + head);
            float s = 0;
            for (int i = 0; i < HEAD; ++i) s += q[i]*float(k[i]);
            s *= 1/sqrt(float(HEAD));
            if (!pass) { top = max(top, s); continue; }
            const float w = exp(s - top);
            sum += w;
            for (int i = 0; i < HEAD; ++i) res[i] += w*float(v[i]);
        }
        if (!pass) top = simd_max(top);
    }
    sum = simd_sum(sum);
    for (int i = 0; i < HEAD; ++i) {
        const float v = simd_sum(res[i])/sum;
        if (lane == 0) out[from + i] = v/(1 + exp(-gate[from + i]));
    }
}

// The soft limit of the scores. Groups: TOKENS/256 x rows
kernel void muse_plain_limit(device float * scores [[buffer(1)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    for (int i = at.y*TOKENS + at.x*256 + lane, n = 0; n < 8 && i < int(at.y + 1)*TOKENS; ++n, i += 32) scores[i] = CAP*precise::tanh(scores[i]*(SCALE/CAP));
}

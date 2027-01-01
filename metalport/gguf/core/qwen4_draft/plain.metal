// The plain way of the parts of Qwen4's draft whose sizes differ from Muse's (muse_draft/plain.metal, where the formulas are explained). Compiled with core.metal in front.
constant int WIDTH = 2048, GROUPS = 128, HEAD = 128, HEADS = 16, SHARED = 2, BLOCK = 256, WINDOW = 2048;
constant float EPS = 1e-6f, ROPE = 1e7f;
constant uint MASK = 248077;
#include "unpack.metalh"

static float2 angle(uint position, int i) { const float a = position*pow(ROPE, -i/64.0f); return float2(cos(a), sin(a)); }

// Groups: rows, 128 threads of 16 columns each
static float root(float sum, threadgroup float * parts, ushort lane, ushort sg) {
    sum = simd_sum(sum);
    if (lane == 0) parts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return 1/sqrt(simd_sum(lane < 4 ? parts[lane] : 0)/WIDTH + EPS);
}
kernel void qdraft_norm(device const float4 * x [[buffer(1)]], device const float4 * weight [[buffer(2)]], device float4 * out [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]], uint g [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[4];
    float sum = 0;
    for (short i = 0; i < 4; ++i) { const float4 v = x[row*WIDTH/4 + g*4 + i]; sum += dot(v, v); }
    const float s = root(sum, parts, lane, sg);
    for (short i = 0; i < 4; ++i) out[row*WIDTH/4 + g*4 + i] = x[row*WIDTH/4 + g*4 + i]*s*weight[g*4 + i];
}
// Groups: 4 heads (2 of k, 2 of v) x rows
struct Fresh { uint layer; };
kernel void qdraft_fresh(constant Check & c [[buffer(0)]], device const float * products [[buffer(1)]], device const float * gamma [[buffer(2)]], device const Line * lines [[buffer(3)]], device half * fresh [[buffer(4)]],
        constant Fresh & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device const float * x = products + (at.y*2*SHARED + at.x)*HEAD;
    device half * to = fresh + ((p.layer*2*SHARED + at.x)*16 + at.y)*HEAD;
    if (int(at.x) >= SHARED) { for (int i = lane; i < HEAD; i += 32) to[i] = half(x[i]); return; }
    float sum = 0;
    for (int i = lane; i < HEAD; i += 32) sum += x[i]*x[i];
    const float s = 1/sqrt(simd_sum(sum)/HEAD + EPS);
    for (int i = lane; i < 64; i += 32) {
        const float a = x[i]*s*gamma[i], b = x[i + 64]*s*gamma[i + 64];
        const float2 t = angle(c.first + lines[at.y].depth, i);
        to[i] = half(a*t.x - b*t.y); to[i + 64] = half(a*t.y + b*t.x);
    }
}
// Accepted rows of a chain are its first ones. Groups: 20 heads x rows
struct Take { uint text, from, count; };
struct Block { device half * at; };
kernel void qdraft_take(constant Check & c [[buffer(0)]], device const half * fresh [[buffer(1)]], device const Block * table [[buffer(2)]], constant Take & a [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (at.y >= (a.text ? a.count : c.kept)) return;
    const uint t = (a.text ? c.stored + a.from : c.stored - c.kept) + at.y;
    ((device half4 *) (table[t/BLOCK].at + (at.x*BLOCK + t%BLOCK)*HEAD))[lane] = ((device const half4 *) (fresh + (at.x*16 + at.y)*HEAD))[lane];
}
template<class T> kernel void qdraft_start(device const uchar * table [[buffer(1)]], device const Line & next [[buffer(2)]], device float * stream [[buffer(3)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    table += ulong(row ? MASK : next.token)*T::bytes(WIDTH);
    for (int n = lane; n < WIDTH/32; n += 32) { float v[32]; T::get(table, n, v); for (short i = 0; i < 32; ++i) stream[row*WIDTH + n*32 + i] = v[i]; }
}
typedef decltype(qdraft_start<Q5_K>) qdraft_start_t;
template [[host_name("qdraft_start_Q5_K")]] kernel qdraft_start_t qdraft_start<Q5_K>;
template [[host_name("qdraft_start_Q4_K")]] kernel qdraft_start_t qdraft_start<Q4_K>;

static float4 conv(device const float4 * x, device const float * mix, device const float4 * base, uint row, uint g, short i, short side) {
    const uint at = g*4 + i;
    float4 v = (mix[(row*4 + 2*side)*GROUPS + g] + base[2*side*WIDTH/4 + at])*x[row*WIDTH/4 + at];
    if (row) v += (mix[(row*4 + 2*side + 1)*GROUPS + g] + base[(2*side + 1)*WIDTH/4 + at])*x[(row - 1)*WIDTH/4 + at];
    return v;
}
kernel void qdraft_half(device const float * x [[buffer(1)]], device half * out [[buffer(2)]], uint i [[thread_position_in_grid]]) { out[i] = half(x[i]); }
struct Join { uint owes; };
kernel void qdraft_join(device const float4 * stream [[buffer(1)]], device const float4 * owed [[buffer(2)]], device const float * mix [[buffer(3)]], device const float4 * base [[buffer(4)]], device const float4 * weight [[buffer(5)]],
        device float4 * added [[buffer(6)]], device float4 * out [[buffer(7)]], constant Join & p [[buffer(30)]],
        uint row [[threadgroup_position_in_grid]], uint g [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[4];
    float4 v[4];
    float sum = 0;
    for (short i = 0; i < 4; ++i) {
        v[i] = stream[row*WIDTH/4 + g*4 + i];
        if (p.owes) v[i] += conv(owed, mix, base, row, g, i, 1);
        added[row*WIDTH/4 + g*4 + i] = v[i];
        sum += dot(v[i], v[i]);
    }
    const float s = root(sum, parts, lane, sg);
    for (short i = 0; i < 4; ++i) out[row*WIDTH/4 + g*4 + i] = v[i]*s*weight[g*4 + i];
}
kernel void qdraft_conv(device const float4 * x [[buffer(1)]], device const float * mix [[buffer(2)]], device const float4 * base [[buffer(3)]], device float4 * out [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]], uint g [[thread_index_in_threadgroup]]) {
    for (short i = 0; i < 4; ++i) out[row*WIDTH/4 + g*4 + i] = conv(x, mix, base, row, g, i, 0);
}

// One head and place: the window's stored tokens, the places before it, and itself. Groups: 16 heads x rows
struct Attention { uint layer; };
static void turned(device const float * x, device const float * gamma, uint position, thread float * v) {
    float sum = 0;
    for (int i = 0; i < HEAD; ++i) sum += x[i]*x[i];
    const float s = 1/sqrt(sum/HEAD + EPS);
    for (int i = 0; i < 64; ++i) { const float a = x[i]*s*gamma[i], b = x[i + 64]*s*gamma[i + 64]; const float2 t = angle(position, i); v[i] = a*t.x - b*t.y; v[i + 64] = a*t.y + b*t.x; }
}
kernel void qdraft_attention(constant Check & c [[buffer(0)]], device const float * queries [[buffer(1)]], device const float * keys [[buffer(2)]], device const float * values [[buffer(3)]], device const float * q_gamma [[buffer(4)]], device const float * k_gamma [[buffer(5)]],
        device const Block * table [[buffer(6)]], device float * out [[buffer(7)]], constant Attention & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float score[WINDOW + 32];
    const int head = at.x, row = at.y, shared = head/(HEADS/SHARED), mine = int(c.first) + row, low = max(0, mine - WINDOW + 1), stored = c.stored, count = max(0, stored - low) + row + 1;
    float q[128];
    turned(queries + (row*HEADS + head)*HEAD, q_gamma, mine, q);
    float top = -FLT_MAX;
    for (int n = lane; n < count; n += 32) {
        const int t = low + n;
        float s = 0;
        if (t < stored) { device const half * k = table[t/BLOCK].at + ((p.layer*2*SHARED + shared)*BLOCK + t%BLOCK)*HEAD; for (int i = 0; i < HEAD; ++i) s += q[i]*float(k[i]); }
        else { float k[128]; turned(keys + ((t - stored)*SHARED + shared)*HEAD, k_gamma, c.first + (t - stored), k); for (int i = 0; i < HEAD; ++i) s += q[i]*k[i]; }
        s /= sqrt(float(HEAD));
        score[n] = s;
        top = max(top, s);
    }
    top = simd_max(top);
    float sum = 0, res[128];
    for (int i = 0; i < HEAD; ++i) res[i] = 0;
    for (int n = lane; n < count; n += 32) {
        const int t = low + n;
        const float w = exp(score[n] - top);
        sum += w;
        if (t < stored) { device const half * v = table[t/BLOCK].at + ((p.layer*2*SHARED + SHARED + shared)*BLOCK + t%BLOCK)*HEAD; for (int i = 0; i < HEAD; ++i) res[i] += w*float(v[i]); }
        else { device const float * v = values + ((t - stored)*SHARED + shared)*HEAD; for (int i = 0; i < HEAD; ++i) res[i] += w*v[i]; }
    }
    sum = simd_sum(sum);
    for (int i = 0; i < HEAD; ++i) { const float v = simd_sum(res[i])/sum; if (lane == 0) out[(row*HEADS + head)*HEAD + i] = v; }
}

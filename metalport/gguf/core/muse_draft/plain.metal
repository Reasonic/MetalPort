// The plain way of every part of Muse's draft. The large products calculate all rows at once, one output for each SIMD group. Compiled with core.metal in front.
constant int WIDTH = 6656, GROUPS = 416, HEAD = 128, HEADS = 32, SHARED = 8, BLOCK = 256, WINDOW = 2048, RANK = 256, BEST = 16;
constant float EPS = 1e-5f, ROPE = 500000;

// 32 neighbours of a row of weights, number n
struct Q4_K {
    static uint bytes(uint n) { return n/256*144; }
    static void get(device const uchar * w, uint n, thread float4 * v) {
        w += n/8*144;
        const short k = n%8;
        device const uchar * s = w + 4;
        float scale, least;
        if (k < 4) { scale = s[k] & 63; least = s[k + 4] & 63; }
        else { scale = (s[k + 4] & 15) | (s[k - 4] >> 6) << 4; least = (s[k + 4] >> 4) | (s[k] >> 6) << 4; }
        scale *= float(((device const half *) w)[0]); least *= float(((device const half *) w)[1]);
        for (short i = 0; i < 8; ++i) v[i] = scale*float4((uchar4(*(device const packed_uchar4 *) (w + 16 + k/2*32 + 4*i)) >> uchar(4*(k & 1))) & uchar4(15)) - least;
    }
};
struct Q8_0 {
    static uint bytes(uint n) { return n/32*34; }
    static void get(device const uchar * w, uint n, thread float4 * v) {
        w += n*34;
        const float d = *(device const half *) w;
        for (short i = 0; i < 8; ++i) v[i] = d*float4(*(device const packed_char4 *) (w + 2 + 4*i));
    }
};
struct BF16 {
    static uint bytes(uint n) { return n*2; }
    static void get(device const uchar * w, uint n, thread float4 * v) { for (short i = 0; i < 8; ++i) v[i] = as_type<float4>(uint4(((device const ushort4 *) w)[n*8 + i]) << 16); }
};

// out[row][output] of a matrix, groups: outputs. `step` bytes from one row of weights to the next, `from` and `to`: distance of two rows of x and out
struct Product { uint inputs, step, from, to, add; };
template<class T> kernel void draft_product(device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]], constant Product & p [[buffer(30)]],
        uint o [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    float sum[16];
    for (short r = 0; r < rows; ++r) sum[r] = 0;
    w += ulong(o)*p.step;
    for (uint n = lane; n < p.inputs/32; n += 32) {
        float4 v[8];
        T::get(w, n, v);
        for (short r = 0; r < rows; ++r) {
            device const float4 * y = (device const float4 *) (x + r*p.from + n*32);
            sum[r] += dot(v[0], y[0]) + dot(v[1], y[1]) + dot(v[2], y[2]) + dot(v[3], y[3]) + dot(v[4], y[4]) + dot(v[5], y[5]) + dot(v[6], y[6]) + dot(v[7], y[7]);
        }
    }
    for (short r = 0; r < rows; ++r) { const float s = simd_sum(sum[r]); if (lane == 0) out[r*p.to + o] = s + (p.add ? out[r*p.to + o] : 0); }
}
typedef decltype(draft_product<BF16>) draft_product_t;
template [[host_name("draft_product_Q4_K")]] kernel draft_product_t draft_product<Q4_K>;
template [[host_name("draft_product_BF16")]] kernel draft_product_t draft_product<BF16>;
template [[host_name("draft_product_Q8_0")]] kernel draft_product_t draft_product<Q8_0>;        // for Qwen4's draft

static float2 angle(uint position, int i) { const float a = position*pow(ROPE, -i/64.0f); return float2(cos(a), sin(a)); }
// RMS norm with weights. Groups: rows, 416 threads of 16 columns each
kernel void draft_norm(device const float4 * x [[buffer(1)]], device const float4 * weight [[buffer(2)]], device float4 * out [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]], uint g [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[32];
    float sum = 0;
    for (short i = 0; i < 4; ++i) { const float4 v = x[row*WIDTH/4 + g*4 + i]; sum += dot(v, v); }
    sum = simd_sum(sum);
    if (lane == 0) parts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = 1/sqrt(simd_sum(lane < 13 ? parts[lane] : 0)/WIDTH + EPS);
    for (short i = 0; i < 4; ++i) out[row*WIDTH/4 + g*4 + i] = x[row*WIDTH/4 + g*4 + i]*s*weight[g*4 + i];
}
// Keys are normed and turned, values only stored. A chat's own rows and lines. Groups: 16 heads (8 of k, 8 of v) x rows
struct Fresh { uint layer; };
kernel void draft_fresh(constant Check & c [[buffer(0)]], device const float * products [[buffer(1)]], device const float * gamma [[buffer(2)]], device const Line * lines [[buffer(3)]], device half * fresh [[buffer(4)]],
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
// Accepted rows to the chat's blocks. Behind a round Check is the next one: `stored` counts them already, `kept` is their number, and `path` says which rows
// they are. Text that nobody guessed (a prompt) is taken whole, `from` is the chat's first row among these, and Check is its own. Groups: 80 heads x ROWS
struct Take { uint text, from, count; };
struct Block { device half * at; };
kernel void draft_take(constant Check & c [[buffer(0)]], device const half * fresh [[buffer(1)]], device const uint * path [[buffer(2)]], device const Block * table [[buffer(3)]],
        constant Take & a [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (at.y >= (a.text ? a.count : c.kept)) return;
    const uint t = a.text ? c.stored + a.from + at.y : c.stored - c.kept + at.y, row = a.text ? at.y : path[at.y];
    device const half4 * from = (device const half4 *) (fresh + (at.x*16 + row)*HEAD);
    device half4 * to = (device half4 *) (table[t/BLOCK].at + (at.x*BLOCK + t%BLOCK)*HEAD);
    to[lane] = from[lane];
}
// Embeddings of the places: the next token, then masks. Groups: rows
constant uint MASK = 201818;
kernel void draft_start(device const uchar * table [[buffer(1)]], device const Line & next [[buffer(2)]], device float * stream [[buffer(3)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    for (int n = lane; n < WIDTH/32; n += 32) {
        float4 v[8];
        Q4_K::get(table + ulong(row ? MASK : next.token)*Q4_K::bytes(WIDTH), n, v);
        for (short i = 0; i < 8; ++i) ((device float4 *) stream)[(row*WIDTH + n*32)/4 + i] = v[i];
    }
}

// A convolution: each place takes itself and the place before it, with factors of its own. A thread has 16 columns, which share them.
static float4 conv(device const float4 * x, device const float * mix, device const float4 * base, uint row, uint g, short i, short side) {
    const uint at = g*4 + i;
    float4 v = (mix[(row*4 + 2*side)*GROUPS + g] + base[2*side*WIDTH/4 + at])*x[row*WIDTH/4 + at];
    if (row) v += (mix[(row*4 + 2*side + 1)*GROUPS + g] + base[(2*side + 1)*WIDTH/4 + at])*x[(row - 1)*WIDTH/4 + at];
    return v;
}
// What is owed through the second convolution, the sum, and its norm. Groups: rows, 416 threads
struct Join { uint owes; };
kernel void draft_join(device const float4 * stream [[buffer(1)]], device const float4 * owed [[buffer(2)]], device const float * mix [[buffer(3)]], device const float4 * base [[buffer(4)]], device const float4 * weight [[buffer(5)]],
        device float4 * added [[buffer(6)]], device float4 * out [[buffer(7)]], constant Join & p [[buffer(30)]],
        uint row [[threadgroup_position_in_grid]], uint g [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[32];
    float4 v[4];
    float sum = 0;
    for (short i = 0; i < 4; ++i) {
        v[i] = stream[row*WIDTH/4 + g*4 + i];
        if (p.owes) v[i] += conv(owed, mix, base, row, g, i, 1);
        added[row*WIDTH/4 + g*4 + i] = v[i];
        sum += dot(v[i], v[i]);
    }
    sum = simd_sum(sum);
    if (lane == 0) parts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = 1/sqrt(simd_sum(lane < 13 ? parts[lane] : 0)/WIDTH + EPS);
    for (short i = 0; i < 4; ++i) out[row*WIDTH/4 + g*4 + i] = v[i]*s*weight[g*4 + i];
}
kernel void draft_conv(device const float4 * x [[buffer(1)]], device const float * mix [[buffer(2)]], device const float4 * base [[buffer(3)]], device float4 * out [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]], uint g [[thread_index_in_threadgroup]]) {
    for (short i = 0; i < 4; ++i) out[row*WIDTH/4 + g*4 + i] = conv(x, mix, base, row, g, i, 0);
}

// Attention of one head and place: the window's stored tokens and all places. Groups: 32 heads x rows
struct Attention { uint layer; };
static void turned(device const float * x, device const float * gamma, uint position, thread float * v) {       // all 128 values for every lane
    float sum = 0;
    for (int i = 0; i < HEAD; ++i) sum += x[i]*x[i];
    const float s = 1/sqrt(sum/HEAD + EPS);
    for (int i = 0; i < 64; ++i) { const float a = x[i]*s*gamma[i], b = x[i + 64]*s*gamma[i + 64]; const float2 t = angle(position, i); v[i] = a*t.x - b*t.y; v[i + 64] = a*t.y + b*t.x; }
}
kernel void draft_attention(constant Check & c [[buffer(0)]], device const float * queries [[buffer(1)]], device const float * keys [[buffer(2)]], device const float * values [[buffer(3)]], device const float * q_gamma [[buffer(4)]], device const float * k_gamma [[buffer(5)]],
        device const Block * table [[buffer(6)]], device float * out [[buffer(7)]], constant Attention & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float score[WINDOW + 32];
    const int head = at.x, row = at.y, shared = head/4, mine = int(c.first) + row, low = max(0, mine - WINDOW + 1), stored = c.stored, count = max(0, stored - low) + rows;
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

// SiLU(gate)*up. A thread has 64 values
kernel void draft_glu(device const float4 * gate [[buffer(1)]], device const float4 * up [[buffer(2)]], device float4 * out [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    for (uint n = i*16; n < i*16 + 16; ++n) { const float4 g = gate[n]; out[n] = g/(1 + exp(-g))*up[n]; }
}

// The 16 best of a row of scores, the best first, the lower token before an equal one. Each SIMD group finds the best of its part. The 16th best of these is a
// floor that at least 16 scores reach. The second reading collects those, and they are ranked among themselves. If too many reach it, the floor rises and it reads again.
struct Best { uint columns, apart; };     // the first `columns` scores of each row count. apart: from row to row
constant int ROOM = 512;
static uint key(float x) { const uint y = as_type<uint>(x); return y & 0x80000000u ? ~y : y | 0x80000000u; }      // rising with the score
static bool before(uint2 a, uint2 b) { return a.x > b.x || (a.x == b.x && a.y < b.y); }
// Opens the next steps if the chat's next check has one row: then nobody has guessed yet, and the answer goes on. Otherwise they get no groups. One thread for a step
kernel void draft_gate(constant Check & next [[buffer(0)]], device const packed_uint3 * wanted [[buffer(1)]], device packed_uint3 * real [[buffer(2)]], uint i [[thread_position_in_grid]]) { real[i] = next.rows == 1 ? uint3(wanted[i]) : uint3(0); }
kernel void draft_best(device const float * scores [[buffer(1)]], device int * ids [[buffer(2)]], device float * unary [[buffer(3)]], constant Best & a [[buffer(30)]],
        uint row [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint part [[simdgroup_index_in_threadgroup]], uint parts [[simdgroups_per_threadgroup]]) {
    threadgroup uint2 found[ROOM], best[64], low;
    threadgroup atomic_uint count;
    device const float * x = scores + ulong(row)*a.apart;
    const uint size = (a.columns + parts - 1)/parts, from = part*size, to = min(from + size, a.columns);
    uint2 mine = uint2(0, UINT_MAX);
    for (uint i = from + lane; i < to; i += 32) { const uint2 v = uint2(key(x[i]), i); if (before(v, mine)) mine = v; }
    const uint top = simd_max(mine.x), at = simd_min(mine.x == top ? mine.y : UINT_MAX);
    if (lane == 0) best[part] = uint2(top, at);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me < parts) { uint rank = 0; for (uint j = 0; j < parts; ++j) rank += before(best[j], best[me]); if (rank == uint(BEST) - 1) low = best[me]; }
    while (true) {
        if (me == 0) atomic_store_explicit(&count, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint2 floor = low;
        for (uint i = from + lane; i < to; i += 32) {
            const uint2 v = uint2(key(x[i]), i);
            if (before(floor, v)) continue;
            const uint slot = atomic_fetch_add_explicit(&count, 1, memory_order_relaxed);
            if (slot < uint(ROOM)) found[slot] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n = atomic_load_explicit(&count, memory_order_relaxed);
        const bool full = n > uint(ROOM);
        n = min(n, uint(ROOM));
        uint rank = 0;
        if (me < n) for (uint j = 0; j < n; ++j) rank += before(found[j], found[me]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (me < n && !full && rank < uint(BEST)) { ids[row*BEST + rank] = int(found[me].y); unary[row*BEST + rank] = x[found[me].y]; }
        if (!full) return;
        if (me < n && rank == uint(BEST) - 1) low = found[me];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// Scores of all pairs of a place and the one before it. Groups: rows, 16 SIMD groups, one for each candidate before
kernel void draft_pairs(device const int * ids [[buffer(1)]], device const float * unary [[buffer(2)]], device const float * gate [[buffer(3)]], device const ushort * predecessor [[buffer(4)]], device const ushort * successor [[buffer(5)]],
        device const Line & next [[buffer(6)]], device float * pairs [[buffer(7)]], uint place [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (place == 0) return;
    const int one = place == 1 ? int(next.token) : ids[(place - 1)*BEST + sg];
    float part[16];
    for (short b = 0; b < BEST; ++b) part[b] = 0;
    for (int r = lane; r < RANK; r += 32) {
        const float f = as_type<float>(uint(predecessor[ulong(one)*RANK + r]) << 16)*gate[place*RANK + r];
        for (short b = 0; b < BEST; ++b) part[b] += f*as_type<float>(uint(successor[ulong(ids[place*BEST + b])*RANK + r]) << 16);
    }
    for (short b = 0; b < BEST; ++b) { const float s = simd_sum(part[b]); if (lane == 0) pairs[(place*BEST + sg)*BEST + b] = unary[place*BEST + b] + s; }
}

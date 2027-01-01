// The plain way of every part of Qwen4: one result at a time, straight from the formula. It runs on every chip with SIMD groups of 32, and the
// faster ways are compared with it. Thread groups are one SIMD group, except for the delta net's state.
constant float EPS = 1e-6f;
constant int WIDTH = 2048, STREAMS = 4, LOW = 256, HEAD = 128, KEYS = 16, VALUES = 32, CHANNELS = 8192, WINDOW = 3, WIDE = 256, QUERIES = 16, EXPERTS = 256, CHOSEN = 8, INNER = 512;

// Weights: 32 neighbours of a row, number n. A row starts at w.
struct Q8_0 {
    static uint bytes(uint n) { return n/32*34; }
    static void get(device const uchar * w, uint n, thread float * v) {
        w += n*34;
        const float d = *(device const half *) w;
        for (short i = 0; i < 32; ++i) v[i] = d*float(((device const char *) w)[2 + i]);
    }
};
struct Q6_K {
    static uint bytes(uint n) { return n/256*210; }
    static void get(device const uchar * w, uint n, thread float * v) {
        w += n/8*210;
        const short k = n%8, part = k%4;
        device const uchar * low = w + k/4*64 + part%2*32, * high = w + 128 + k/4*32;
        device const char * s = (device const char *) w + 192 + 2*k;
        const float d = *(device const half *) (w + 208);
        for (short i = 0; i < 32; ++i) v[i] = d*float(s[i/16])*float(int((low[i] >> 4*(part/2)) & 15) + int((high[i] >> 2*part) & 3)*16 - 32);
    }
};
static void scales(device const uchar * s, short k, thread float & scale, thread float & least) {      // 6 bits each, for Q4_K and Q5_K
    if (k < 4) { scale = s[k] & 63; least = s[k + 4] & 63; }
    else { scale = (s[k + 4] & 15) | (s[k - 4] >> 6) << 4; least = (s[k + 4] >> 4) | (s[k] >> 6) << 4; }
}
struct Q5_K {
    static uint bytes(uint n) { return n/256*176; }
    static void get(device const uchar * w, uint n, thread float * v) {
        w += n/8*176;
        const short k = n%8;
        float scale, least; scales(w + 4, k, scale, least);
        scale *= float(((device const half *) w)[0]); least *= float(((device const half *) w)[1]);
        for (short i = 0; i < 32; ++i) v[i] = scale*float(((w[48 + k/2*32 + i] >> 4*(k & 1)) & 15) + ((w[16 + i] >> k) & 1)*16) - least;
    }
};
struct Q4_K {
    static uint bytes(uint n) { return n/256*144; }
    static void get(device const uchar * w, uint n, thread float * v) {
        w += n/8*144;
        const short k = n%8;
        float scale, least; scales(w + 4, k, scale, least);
        scale *= float(((device const half *) w)[0]); least *= float(((device const half *) w)[1]);
        for (short i = 0; i < 32; ++i) v[i] = scale*float((w[16 + k/2*32 + i] >> 4*(k & 1)) & 15) - least;
    }
};
constant float levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
struct IQ4_XS {
    static uint bytes(uint n) { return n/256*136; }
    static void get(device const uchar * w, uint n, thread float * v) {
        w += n/8*136;
        const short k = n%8;
        const int s = ((w[4 + k/2] >> 4*(k & 1)) & 15) | ((*(device const ushort *) (w + 2) >> 2*k) & 3) << 4;
        const float d = float(*(device const half *) w)*float(s - 32);
        for (short i = 0; i < 32; ++i) v[i] = d*levels[(w[8 + k*16 + i%16] >> 4*(i/16)) & 15];
    }
};
struct BF16 {
    static uint bytes(uint n) { return n*2; }
    static void get(device const uchar * w, uint n, thread float * v) { for (short i = 0; i < 32; ++i) v[i] = as_type<float>(uint(((device const ushort *) w)[n*32 + i]) << 16); }
};
struct F32 {
    static uint bytes(uint n) { return n*4; }
    static void get(device const uchar * w, uint n, thread float * v) { for (short i = 0; i < 32; ++i) v[i] = ((device const float *) w)[n*32 + i]; }
};
template<class T> static float product(device const uchar * w, device const float * x, uint inputs, ushort lane) {
    float sum = 0;
    for (uint n = lane; n < inputs/32; n += 32) {
        float v[32];
        T::get(w, n, v);
        for (short i = 0; i < 32; ++i) sum += v[i]*x[n*32 + i];
    }
    return simd_sum(sum);
}

// out[row][output] of a matrix. Groups: outputs x rows
struct Product { uint inputs, from, to; };          // from, to: distance of two rows in x and out
template<class T> kernel void plain_product(device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]], constant Product & p [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const float v = product<T>(w + at.x*T::bytes(p.inputs), x + at.y*p.from, p.inputs, lane);
    if (lane == 0) out[at.y*p.to + at.x] = v;
}
typedef decltype(plain_product<F32>) plain_product_t;
template [[host_name("plain_product_Q8_0")]] kernel plain_product_t plain_product<Q8_0>;
template [[host_name("plain_product_Q6_K")]] kernel plain_product_t plain_product<Q6_K>;
template [[host_name("plain_product_Q5_K")]] kernel plain_product_t plain_product<Q5_K>;
template [[host_name("plain_product_BF16")]] kernel plain_product_t plain_product<BF16>;
template [[host_name("plain_product_F32")]] kernel plain_product_t plain_product<F32>;

// Mix. Groups: streams x rows
kernel void plain_mix_norm(device const float * streams [[buffer(1)]], device const float * owed [[buffer(2)]], device const float * amount [[buffer(3)]], device const float * gamma [[buffer(4)]],
        device float * added [[buffer(5)]], device float * normed [[buffer(6)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int from = (at.y*STREAMS + at.x)*WIDTH;
    const float f = 2/(1 + exp(-amount[at.y*STREAMS + at.x]));
    float sum = 0;
    for (int i = lane; i < WIDTH; i += 32) { const float v = streams[from + i] + f*owed[at.y*WIDTH + i]; added[from + i] = v; sum += v*v; }
    const float s = 1/sqrt(simd_sum(sum)/WIDTH + EPS);
    for (int i = lane; i < WIDTH; i += 32) normed[from + i] = (streams[from + i] + f*owed[at.y*WIDTH + i])*s*gamma[at.x*WIDTH + i];
}
struct Low { uint from; };                          // distance of two rows
kernel void plain_mix_low(device const float * in [[buffer(1)]], device float * low [[buffer(2)]], device float * next [[buffer(3)]], constant Low & p [[buffer(30)]],
        uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    for (int i = lane; i < LOW; i += 32) { const float v = in[row*p.from + i]/STREAMS; low[row*LOW + i] = v/(1 + exp(-v)); }
    if (p.from > uint(LOW) && lane < STREAMS) next[row*STREAMS + lane] = in[row*p.from + LOW + lane]/STREAMS;
}
struct Gate { uint half_too; };
kernel void plain_mix_gate(device const float * normed [[buffer(1)]], device const float * gate [[buffer(2)]], device float * input [[buffer(3)]], device half * input16 [[buffer(4)]], constant Gate & p [[buffer(30)]],
        uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    for (int i = lane; i < WIDTH; i += 32) {
        float v = 0;
        for (int s = 0; s < STREAMS; ++s) v += normed[(row*STREAMS + s)*WIDTH + i]/(1 + exp(-gate[(row*STREAMS + s)*WIDTH + i]));
        input[row*WIDTH + i] = v/STREAMS;
        if (p.half_too) input16[row*WIDTH + i] = half(v/STREAMS);
    }
}

// Delta net. First the rows of the convolution: 3 older ones, then this check's. Groups: 256 channels each x (WINDOW + rows)
kernel void plain_delta_window(constant Check & c [[buffer(0)]], device const float * products [[buffer(1)]], device const float * old [[buffer(2)]], device float * window [[buffer(3)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    for (int i = at.x*256 + lane, n = 0; n < 8; ++n, i += 32)
        window[at.y*CHANNELS + i] = int(at.y) < WINDOW ? old[(c.kept + at.y)*CHANNELS + i] : products[(at.y - WINDOW)*(CHANNELS + VALUES*HEAD) + i];
}
// q, k and v of a head and row: convolution, SiLU, and length 1 for q and k. Groups: 64 heads x rows
kernel void plain_delta_heads(device const float * window [[buffer(1)]], device const float * filter [[buffer(2)]], device float * queries [[buffer(3)]], device float * keys [[buffer(4)]], device float * values [[buffer(5)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    float v[4], sum = 0;
    for (int n = 0; n < 4; ++n) {
        const int c = at.x*HEAD + n*32 + lane;
        float s = 0;
        for (int i = 0; i <= WINDOW; ++i) s += window[(at.y + i)*CHANNELS + c]*filter[c*(WINDOW + 1) + i];
        v[n] = s/(1 + exp(-s));
        sum += v[n]*v[n];
    }
    const int head = at.x;
    const float all = simd_sum(sum), f = head < 2*KEYS ? 1/sqrt(all + EPS) : 1;
    device float * to = head < KEYS ? queries + (at.y*KEYS + head)*HEAD : head < 2*KEYS ? keys + (at.y*KEYS + head - KEYS)*HEAD : values + (at.y*VALUES + head - 2*KEYS)*HEAD;
    for (int n = 0; n < 4; ++n) to[n*32 + lane] = v[n]*f;
}
// Decay (as it multiplies the state) and beta. Groups: rows
kernel void plain_delta_gates(device const float * ba [[buffer(1)]], device const float * bias [[buffer(2)]], device const float * factor [[buffer(3)]], device float * gates [[buffer(4)]], constant Low & room [[buffer(30)]],
        uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const float a = ba[row*2*VALUES + VALUES + lane] + bias[lane];
    gates[row*VALUES + lane] = exp(log(1 + exp(a))*factor[lane]);
    gates[(room.from + row)*VALUES + lane] = 1/(1 + exp(-ba[row*2*VALUES + lane]));
}
// The state of a head: adds the open rows that count, stores it, then runs this check's rows. A thread has one of the 128 rows of the state. Groups: 32 heads, 128 threads
kernel void plain_delta_state(constant Check & c [[buffer(0)]], device const float * before [[buffer(1)]], device const float * old_keys [[buffer(2)]], device const float * old_values [[buffer(3)]],
        device const float * old_gates [[buffer(4)]], device const float * queries [[buffer(5)]], device const float * keys [[buffer(6)]], device const float * values [[buffer(7)]], device const float * gates [[buffer(8)]],
        device float * after [[buffer(9)]], device float * out [[buffer(10)]], constant Low & room [[buffer(30)]], uint h [[threadgroup_position_in_grid]], ushort j [[thread_index_in_threadgroup]]) {
    float s[128];
    const int at = (h*HEAD + j)*HEAD, k = h%KEYS*HEAD;
    for (int i = 0; i < HEAD; ++i) s[i] = before[at + i];
    for (uint t = 0; t < c.kept + c.rows; ++t) {
        const bool old = t < c.kept;
        const uint row = old ? t : t - c.kept;
        device const float * key = (old ? old_keys : keys) + row*KEYS*HEAD + k, * g = old ? old_gates : gates, * v = old ? old_values : values;
        if (t == c.kept && c.open) for (int i = 0; i < HEAD; ++i) after[at + i] = s[i];
        const float decay = g[row*VALUES + h], beta = g[(room.from + row)*VALUES + h];
        float sum = 0;
        for (int i = 0; i < HEAD; ++i) { s[i] *= decay; sum += s[i]*key[i]; }
        const float d = (v[(row*VALUES + h)*HEAD + j] - sum)*beta;
        for (int i = 0; i < HEAD; ++i) s[i] += key[i]*d;
        if (old) continue;
        device const float * q = queries + row*KEYS*HEAD + k;
        float o = 0;
        for (int i = 0; i < HEAD; ++i) o += s[i]*q[i];
        out[(row*VALUES + h)*HEAD + j] = o/sqrt(float(HEAD));
    }
    if (!c.open) for (int i = 0; i < HEAD; ++i) after[at + i] = s[i];
}
// Norm of a head, and its gate. Groups: 32 heads x rows
kernel void plain_delta_gate(device const float * in [[buffer(1)]], device const float * gamma [[buffer(2)]], device const float * products [[buffer(3)]], device float * out [[buffer(4)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int from = (at.y*VALUES + at.x)*HEAD;
    float sum = 0;
    for (int i = lane; i < HEAD; i += 32) sum += in[from + i]*in[from + i];
    const float f = 1/sqrt(simd_sum(sum)/HEAD + EPS);
    for (int i = lane; i < HEAD; i += 32) out[from + i] = in[from + i]*f*gamma[i]/(1 + exp(-products[at.y*(CHANNELS + VALUES*HEAD) + CHANNELS + at.x*HEAD + i]));
}
// After a prompt: its last 3 rows are the next check's older ones. Groups: 256 channels each
kernel void plain_delta_front(constant Check & c [[buffer(0)]], device float * window [[buffer(1)]], uint at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (c.open) return;
    for (int i = at*256 + lane, n = 0; n < 8; ++n, i += 32) for (int r = 0; r < WINDOW; ++r) window[r*CHANNELS + i] = window[(c.rows + r)*CHANNELS + i];
}

// Attention. Norm, rotation of the first 64 values (two neighbours are 32 apart), store. Groups: heads x rows
static float turned(thread const float * v, int i, uint position) {
    if (i >= 64) return v[i];
    const int pair = i%32;
    const float a = position*pow(1e7f, -pair/32.0f), c = cos(a), s = sin(a);
    return i < 32 ? v[i]*c - v[i + 32]*s : v[i - 32]*s + v[i]*c;
}
static void normed(device const float * in, device const float * gamma, thread float * v) {
    float sum = 0;
    for (int i = 0; i < WIDE; ++i) { v[i] = in[i]; sum += v[i]*v[i]; }
    sum = 1/sqrt(sum/WIDE + EPS);
    for (int i = 0; i < WIDE; ++i) v[i] *= sum*gamma[i];
}
kernel void plain_attention_query(constant Check & c [[buffer(0)]], device const float * in [[buffer(1)]], device const float * gamma [[buffer(2)]], device float * out [[buffer(3)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    float v[256];
    normed(in + (at.y*QUERIES + at.x)*2*WIDE, gamma, v);
    for (int i = lane; i < WIDE; i += 32) out[(at.y*QUERIES + at.x)*WIDE + i] = turned(v, i, c.first + at.y);
}
kernel void plain_attention_store(constant Check & c [[buffer(0)]], device const float * k [[buffer(1)]], device const float * v [[buffer(2)]], device const float * index [[buffer(3)]], device const float * gamma [[buffer(4)]],
        device half * keys [[buffer(5)]], device half * values [[buffer(6)]], device half * raw [[buffer(7)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int from = (at.y*2 + at.x)*WIDE, to = ((c.stored + at.y)*2 + at.x)*WIDE;
    float x[256];
    normed(k + from, gamma, x);
    for (int i = lane; i < WIDE; i += 32) { keys[to + i] = half(turned(x, i, c.first + at.y)); values[to + i] = half(v[from + i]); }
    if (at.x == 0) for (int i = lane; i < HEAD; i += 32) raw[(c.stored + at.y)*HEAD + i] = half(index[at.y*HEAD + i]);
}
// A lane has every 32nd token. Groups: 16 heads x rows
kernel void plain_attention(constant Check & c [[buffer(0)]], device const float * queries [[buffer(1)]], device const half * keys [[buffer(2)]], device const half * values [[buffer(3)]], device const float * products [[buffer(4)]],
        device float * out [[buffer(5)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int row = at.y, head = at.x, shared = head/8*WIDE, total = c.stored + row + 1;
    device const float * q = queries + (row*QUERIES + head)*WIDE;
    float top = -FLT_MAX;
    for (int t = lane; t < total; t += 32) { float s = 0; for (int i = 0; i < WIDE; ++i) s += q[i]*float(keys[t*2*WIDE + shared + i]); top = max(top, s/16); }
    top = simd_max(top);
    float sum = 0, res[256];
    for (int i = 0; i < WIDE; ++i) res[i] = 0;
    for (int t = lane; t < total; t += 32) {
        float s = 0;
        for (int i = 0; i < WIDE; ++i) s += q[i]*float(keys[t*2*WIDE + shared + i]);
        const float w = exp(s/16 - top);
        sum += w;
        for (int i = 0; i < WIDE; ++i) res[i] += w*float(values[t*2*WIDE + shared + i]);
    }
    sum = simd_sum(sum);
    for (int i = 0; i < WIDE; ++i) {
        const float v = simd_sum(res[i])/sum;
        if (lane == 0) out[(row*QUERIES + head)*WIDE + i] = v/(1 + exp(-products[((row*QUERIES + head)*2 + 1)*WIDE + i]));
    }
}

// Experts. The 8 best of 256 by the router, and their shares. Groups: rows
kernel void plain_expert_choice(device const float * router [[buffer(1)]], device uint * chosen [[buffer(2)]], device float * share [[buffer(3)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    float v[8], part[8], first = 0, sum = 0;
    uint who[8];
    for (int n = 0; n < 8; ++n) v[n] = router[row*EXPERTS + n*32 + lane];
    for (int e = 0; e < CHOSEN; ++e) {
        float mine = -FLT_MAX;
        int place = 0;
        for (int n = 0; n < 8; ++n) if (v[n] > mine) { mine = v[n]; place = n; }
        const float top = simd_max(mine);
        who[e] = simd_min(mine == top ? uint(place*32 + lane) : 1000u);
        if (who[e]%32 == lane) v[who[e]/32] = -FLT_MAX;
        if (e == 0) first = top;
        part[e] = exp(top - first);
        sum += part[e];
    }
    if (lane < CHOSEN) { chosen[row*CHOSEN + lane] = who[lane]; share[row*CHOSEN + lane] = part[lane]/sum; }
}
// Gate and up of the chosen experts: SiLU(gate)*up. Groups: 512 outputs x (8*rows)
kernel void plain_expert_up(device const uchar * gate [[buffer(1)]], device const uchar * up [[buffer(2)]], device const uint * chosen [[buffer(3)]], device const float * x [[buffer(4)]], device float * out [[buffer(5)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint from = (chosen[at.y]*INNER + at.x)*IQ4_XS::bytes(WIDTH);
    const float g = product<IQ4_XS>(gate + from, x + at.y/CHOSEN*WIDTH, WIDTH, lane), u = product<IQ4_XS>(up + from, x + at.y/CHOSEN*WIDTH, WIDTH, lane);
    if (lane == 0) out[at.y*INNER + at.x] = g/(1 + exp(-g))*u;
}
// Down of the chosen experts and their sum by share, plus the shared expert times its gate. Groups: 2048 outputs x rows
kernel void plain_expert_down(device const uchar * down [[buffer(1)]], device const uint * chosen [[buffer(2)]], device const float * share [[buffer(3)]], device const float * x [[buffer(4)]],
        device const uchar * shared_down [[buffer(5)]], device const float * shared_x [[buffer(6)]], device const float * shared_gate [[buffer(7)]], device float * owed [[buffer(8)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    float sum = 0;
    for (int e = 0; e < CHOSEN; ++e) {
        const int k = at.y*CHOSEN + e;
        sum += share[k]*product<Q4_K>(down + (chosen[k]*WIDTH + at.x)*Q4_K::bytes(INNER), x + k*INNER, INNER, lane);
    }
    sum += product<Q8_0>(shared_down + at.x*Q8_0::bytes(INNER), shared_x + at.y*INNER, INNER, lane)/(1 + exp(-shared_gate[at.y]));
    if (lane == 0) owed[at.y*WIDTH + at.x] = sum;
}
// SiLU(gate)*up of the shared expert. Groups: rows
kernel void plain_expert_shared(device const float * gate [[buffer(1)]], device const float * up [[buffer(2)]], device float * out [[buffer(3)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    for (int i = lane; i < INNER; i += 32) { const float g = gate[row*INNER + i]; out[row*INNER + i] = g/(1 + exp(-g))*up[row*INNER + i]; }
}

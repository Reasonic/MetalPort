// The plain way of every part of Qwen4: one result at a time, straight from the formula. It runs on every chip with SIMD groups of 32, and the
// faster ways are compared with it. Thread groups are one SIMD group, except for the delta net's state.
constant float EPS = 1e-6f;
constant int WIDTH = 2048, STREAMS = 4, LOW = 256, HEAD = 128, KEYS = 16, VALUES = 32, CHANNELS = 8192, WINDOW = 3, WIDE = 256, QUERIES = 16, SHARED = 2, EXPERTS = 256, CHOSEN = 8, INNER = 512;
constant int SCOUTS = 4, FOUR = 4, TOP = 512, GRAMS = 9, BLOCK = 256;

#include "unpack.metalh"
#include "qwen4_path.metalh"

// The embedding of the rows' tokens is what is owed first. Groups: rows
template<class T> kernel void plain_embed(device const uchar * w [[buffer(1)]], device const Line * lines [[buffer(2)]], device float * owed [[buffer(3)]], device float * streams [[buffer(4)]], device float * amount [[buffer(5)]],
        uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    w += ulong(lines[row].token)*T::bytes(WIDTH);
    for (int n = lane; n < WIDTH/32; n += 32) { float v[32]; T::get(w, n, v); for (int i = 0; i < 32; ++i) owed[row*WIDTH + n*32 + i] = v[i]; }
    for (int i = lane; i < STREAMS*WIDTH; i += 32) streams[row*STREAMS*WIDTH + i] = 0;
    if (lane < STREAMS) amount[row*STREAMS + lane] = 0;
}
typedef decltype(plain_embed<Q5_K>) plain_embed_t;
template [[host_name("plain_embed_Q5_K")]] kernel plain_embed_t plain_embed<Q5_K>;
template [[host_name("plain_embed_Q4_K")]] kernel plain_embed_t plain_embed<Q4_K>;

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
// q, k and v of a head and row: convolution along the row's path, SiLU, and length 1 for q and k. Groups: 64 heads x rows
kernel void plain_delta_heads(device const float * window [[buffer(1)]], device const float * filter [[buffer(2)]], device const Line * lines [[buffer(3)]], device float * queries [[buffer(4)]], device float * keys [[buffer(5)]],
        device float * values [[buffer(6)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    int from[WINDOW + 1];
    for (int i = 0; i <= WINDOW; ++i) from[i] = older(lines, at.y, WINDOW - i, WINDOW)*CHANNELS;
    float v[4], sum = 0;
    for (int n = 0; n < 4; ++n) {
        const int c = at.x*HEAD + n*32 + lane;
        float s = 0;
        for (int i = 0; i <= WINDOW; ++i) s += window[from[i] + c]*filter[c*(WINDOW + 1) + i];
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
// The state of a head: adds the open rows that count, stores it, then runs each row's path. A thread has one of the 128 rows of the state. Groups: 32 heads, 128 threads
struct Rows { device const float * keys, * values, * gates; };
static void step_of(thread float * s, Rows from, int row, int room, int h, int j) {         // one token: decay, and beta*(value - S*key) times the key
    device const float * key = from.keys + (row*KEYS + h%KEYS)*HEAD;
    const float decay = from.gates[row*VALUES + h], beta = from.gates[(room + row)*VALUES + h];
    float sum = 0;
    for (int i = 0; i < HEAD; ++i) { s[i] *= decay; sum += s[i]*key[i]; }
    const float d = (from.values[(row*VALUES + h)*HEAD + j] - sum)*beta;
    for (int i = 0; i < HEAD; ++i) s[i] += key[i]*d;
}
kernel void plain_delta_state(constant Check & c [[buffer(0)]], device const float * before [[buffer(1)]], device const float * old_keys [[buffer(2)]], device const float * old_values [[buffer(3)]],
        device const float * old_gates [[buffer(4)]], device const float * queries [[buffer(5)]], device const float * keys [[buffer(6)]], device const float * values [[buffer(7)]], device const float * gates [[buffer(8)]],
        device float * after [[buffer(9)]], device float * out [[buffer(10)]], device const Line * lines [[buffer(11)]], constant Low & room [[buffer(30)]], uint h [[threadgroup_position_in_grid]],
        ushort j [[thread_index_in_threadgroup]]) {
    float base[HEAD], s[HEAD];
    const int at = (h*HEAD + j)*HEAD;
    for (int i = 0; i < HEAD; ++i) base[i] = before[at + i];
    for (uint t = 0; t < c.kept; ++t) step_of(base, {old_keys, old_values, old_gates}, t, room.from, h, j);
    if (c.open) for (int i = 0; i < HEAD; ++i) after[at + i] = base[i];
    for (uint row = 0; row < c.rows; ++row) {
        for (int i = 0; i < HEAD; ++i) s[i] = base[i];
        for (uint t = 0; t <= row; ++t) if (lines[row].sees >> t & 1) step_of(s, {keys, values, gates}, t, room.from, h, j);
        device const float * q = queries + (row*KEYS + h%KEYS)*HEAD;
        float o = 0;
        for (int i = 0; i < HEAD; ++i) o += s[i]*q[i];
        out[(row*VALUES + h)*HEAD + j] = o/sqrt(float(HEAD));
    }
    if (!c.open) for (int i = 0; i < HEAD; ++i) after[at + i] = s[i];          // a prompt is a chain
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

// Attention. Norm and rotation of the first 64 values (two neighbours are 32 apart). n: values of a head
static float turned(thread const float * v, int i, uint position) {
    if (i >= 64) return v[i];
    const int pair = i%32;
    const float a = position*pow(1e7f, -pair/32.0f), c = cos(a), s = sin(a);
    return i < 32 ? v[i]*c - v[i + 32]*s : v[i - 32]*s + v[i]*c;
}
static void normed(device const float * gamma, thread float * v, int n) {
    float sum = 0;
    for (int i = 0; i < n; ++i) sum += v[i]*v[i];
    sum = 1/sqrt(sum/n + EPS);
    for (int i = 0; i < n; ++i) v[i] *= sum*gamma[i];
}
struct Block { device uchar * at; };
struct Share { uint at; };                          // where the layer's part of a block begins
constant uint VALUES_AT = BLOCK*SHARED*WIDE*2, INDEX_AT = 2*VALUES_AT, GROUPS_AT = INDEX_AT + BLOCK*HEAD*2;
static device half * keys_of(device const Block * table, uint at, uint t) { return (device half *) (table[t/BLOCK].at + at) + t%BLOCK*SHARED*WIDE; }
static device half * index_of(device const Block * table, uint at, uint t) { return (device half *) (table[t/BLOCK].at + at + INDEX_AT) + t%BLOCK*HEAD; }
static device half * group_of(device const Block * table, uint at, uint g) { return (device half *) (table[g*FOUR/BLOCK].at + at + GROUPS_AT) + g%(BLOCK/FOUR)*HEAD; }

// Queries of the attention (16 heads of 256, each followed by its gate) and of the choice (4 heads of 128). Groups: heads x rows
struct Head { uint heads, size, step; };
kernel void plain_attention_query(constant Check & c [[buffer(0)]], device const float * in [[buffer(1)]], device const float * gamma [[buffer(2)]], device const Line * lines [[buffer(3)]], device float * out [[buffer(4)]],
        constant Head & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    float v[WIDE];
    for (uint i = 0; i < p.size; ++i) v[i] = in[(at.y*p.heads + at.x)*p.step + i];
    normed(gamma, v, p.size);
    for (uint i = lane; i < p.size; i += 32) out[(at.y*p.heads + at.x)*p.size + i] = turned(v, i, c.first + lines[at.y].depth);
}
kernel void plain_attention_store(constant Check & c [[buffer(0)]], device const float * k [[buffer(1)]], device const float * v [[buffer(2)]], device const float * index [[buffer(3)]], device const float * gamma [[buffer(4)]],
        device const Line * lines [[buffer(5)]], device const Block * table [[buffer(6)]], constant Share & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint from = (at.y*SHARED + at.x)*WIDE, token = c.stored + at.y;
    device half * keys = keys_of(table, p.at, token) + at.x*WIDE, * values = keys + VALUES_AT/2, * raw = index_of(table, p.at, token);
    float x[WIDE];
    for (int i = 0; i < WIDE; ++i) x[i] = k[from + i];
    normed(gamma, x, WIDE);
    for (int i = lane; i < WIDE; i += 32) { keys[i] = half(turned(x, i, c.first + lines[at.y].depth)); values[i] = half(v[from + i]); }
    if (at.x == 0) for (int i = lane; i < HEAD; i += 32) raw[i] = half(index[at.y*HEAD + i]);
}
// The complete groups that can't be taken back. Groups: as many as there can be. Then each open row's own. Groups: rows
kernel void plain_attention_groups(constant Check & c [[buffer(0)]], device const float * gamma [[buffer(1)]], device const Block * table [[buffer(2)]], constant Share & p [[buffer(30)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint g = (c.stored - c.kept)/FOUR + n;
    if (g >= (c.open ? c.stored : c.stored + c.rows)/FOUR) return;
    float v[HEAD];
    for (int i = 0; i < HEAD; ++i) { v[i] = 0; for (int b = 0; b < FOUR; ++b) v[i] += float(index_of(table, p.at, g*FOUR + b)[i]); v[i] /= FOUR; }
    normed(gamma, v, HEAD);
    device half * to = group_of(table, p.at, g);
    for (int i = lane; i < HEAD; i += 32) to[i] = half(turned(v, i, g*FOUR + c.first - c.stored));
}
kernel void plain_attention_own(constant Check & c [[buffer(0)]], device const float * gamma [[buffer(1)]], device const Block * table [[buffer(2)]], device const Line * lines [[buffer(3)]], device float * own [[buffer(4)]],
        constant Share & p [[buffer(30)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint place = c.stored + lines[row].depth;
    if (place%FOUR != FOUR - 1) return;
    float v[HEAD];
    for (int i = 0; i < HEAD; ++i) v[i] = 0;
    for (int b = FOUR - 1; b >= 0; --b) { device const half * x = index_of(table, p.at, older_token(lines, row, b, c.stored)); for (int i = 0; i < HEAD; ++i) v[i] += float(x[i]); }
    for (int i = 0; i < HEAD; ++i) v[i] /= FOUR;
    normed(gamma, v, HEAD);
    for (int i = lane; i < HEAD; i += 32) own[row*HEAD + i] = half(turned(v, i, place - (FOUR - 1) + c.first - c.stored));
}
// Scores of a row's complete groups, -1 for those that it doesn't have. Groups: (groups/32) x rows
struct Lots { uint at, groups; };                   // groups: distance of two rows. 0: no row can have more than TOP, so all are taken
kernel void plain_attention_scores(constant Check & c [[buffer(0)]], device const float * queries [[buffer(1)]], device const Block * table [[buffer(2)]], device const Line * lines [[buffer(3)]], device const float * own [[buffer(4)]],
        device float * scores [[buffer(5)]], constant Lots & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint g = at.x*32 + lane, row = at.y, place = c.stored + lines[row].depth;
    if (g >= p.groups) return;
    float score = -1;
    if (g < (place + 1)/FOUR) {
        float v[HEAD];
        if (g < c.stored/FOUR) { device const half * x = group_of(table, p.at, g); for (int i = 0; i < HEAD; ++i) v[i] = x[i]; }
        else { device const float * x = own + (older_token(lines, row, place - (g*FOUR + FOUR - 1), c.stored) - c.stored)*HEAD; for (int i = 0; i < HEAD; ++i) v[i] = x[i]; }
        score = 0;
        for (int h = 0; h < SCOUTS; ++h) { float s = 0; for (int i = 0; i < HEAD; ++i) s += queries[(row*SCOUTS + h)*HEAD + i]*v[i]; score += max(0.0f, s)/sqrt(float(HEAD)); }
    }
    scores[row*p.groups + g] = score;
}
// A group is taken if fewer than TOP are better. Among equals the earlier one is. Groups: (groups/32) x rows
kernel void plain_attention_choice(device const float * scores [[buffer(1)]], device uchar * taken [[buffer(2)]], constant Lots & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint g = at.x*32 + lane;
    if (g >= p.groups) return;
    device const float * all = scores + at.y*p.groups;
    int better = 0;
    for (uint i = 0; i < p.groups; ++i) better += all[i] > all[g] || (all[i] == all[g] && i < g);
    taken[at.y*p.groups + g] = all[g] >= 0 && better < TOP;
}
// A lane has every 32nd token. Groups: 16 heads x rows
kernel void plain_attention(constant Check & c [[buffer(0)]], device const float * queries [[buffer(1)]], device const Block * table [[buffer(2)]], device const float * products [[buffer(3)]], device const Line * lines [[buffer(4)]],
        device const uchar * taken [[buffer(5)]], device float * out [[buffer(6)]], constant Lots & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = at.y, head = at.x, complete = (c.stored + lines[row].depth + 1)/FOUR, sees = lines[row].sees;
    device const float * q = queries + (row*QUERIES + head)*WIDE;
    float top = -FLT_MAX, sum = 0, res[WIDE];
    for (int i = 0; i < WIDE; ++i) res[i] = 0;
    for (int turn = 0; turn < 2; ++turn) {
        for (uint t = lane; t < c.stored + c.rows; t += 32) {
            if (t >= c.stored && !(sees >> (t - c.stored) & 1)) continue;
            const uint g = (t < c.stored ? t : c.stored + lines[t - c.stored].depth)/FOUR;
            if (p.groups && g < complete && !taken[row*p.groups + g]) continue;
            device const half * key = keys_of(table, p.at, t) + head/(QUERIES/SHARED)*WIDE, * value = key + VALUES_AT/2;
            float s = 0;
            for (int i = 0; i < WIDE; ++i) s += q[i]*float(key[i]);
            s /= sqrt(float(WIDE));
            if (!turn) { top = max(top, s); continue; }
            const float w = exp(s - top);
            sum += w;
            for (int i = 0; i < WIDE; ++i) res[i] += w*float(value[i]);
        }
        if (!turn) top = simd_max(top);
    }
    sum = simd_sum(sum);
    for (int i = 0; i < WIDE; ++i) {
        const float v = simd_sum(res[i])/sum;
        if (lane == 0) out[(row*QUERIES + head)*WIDE + i] = v/(1 + exp(-products[((row*QUERIES + head)*2 + 1)*WIDE + i]));
    }
}

// The accepted rows of a tree, moved behind each other: keys and values of two heads each, and the index keys, which are a quarter of their size. check: the one whose rows these are. Groups: layers x 8
struct Accepted { uint number, kept, done, rows, tokens[16], path[16]; };       // Record of round.metal
kernel void plain_attention_settle(constant Check & c [[buffer(0)]], device const Accepted & record [[buffer(1)]], device const Block * table [[buffer(2)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint share = at.x*(GROUPS_AT + BLOCK/FOUR*HEAD*2);
    for (uint i = 1; i < record.kept; ++i) {
        const uint from = c.stored + record.path[i], to = c.stored + i;
        if (from == to) continue;
        device const half * a = keys_of(table, share, from);
        device half * b = keys_of(table, share, to);
        for (int j = at.y*64 + lane; j < int(at.y + 1)*64; j += 32) { b[j] = a[j]; b[VALUES_AT/2 + j] = a[VALUES_AT/2 + j]; }
        for (int j = at.y*16 + lane; j < int(at.y + 1)*16; j += 32) index_of(table, share, to)[j] = index_of(table, share, from)[j];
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

// The n-gram embeddings. A stream and the key of the token's hashes give a weight. The token's value times it is added to the stream, and so is a convolution of these over the older rows. Groups: streams x rows
kernel void plain_gram_gate(device const float * streams [[buffer(1)]], device const float * owed [[buffer(2)]], device const float * amount [[buffer(3)]], device const float * key [[buffer(4)]], device const float * value [[buffer(5)]],
        device const float * norm_key [[buffer(6)]], device const float * norm_query [[buffer(7)]], device const float * norm_conv [[buffer(8)]], device float * added [[buffer(9)]], device float * window [[buffer(10)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int from = (at.y*STREAMS + at.x)*WIDTH, own = at.y*WIDTH, part = at.x*WIDTH, to = GRAMS*STREAMS*WIDTH + from;
    const float f = 2/(1 + exp(-amount[at.y*STREAMS + at.x]));
    float h[WIDTH/32], a = 0, b = 0, d = 0, dot = 0;
    for (int i = lane, n = 0; i < WIDTH; i += 32, ++n) { h[n] = streams[from + i] + f*owed[own + i]; a += h[n]*h[n]; b += key[from + i]*key[from + i]; }
    const float query = 1/sqrt(simd_sum(a)/WIDTH + EPS), keys = 1/sqrt(simd_sum(b)/WIDTH + EPS);
    for (int i = lane, n = 0; i < WIDTH; i += 32, ++n) dot += h[n]*query*norm_query[part + i]*(key[from + i]*keys*norm_key[part + i]);
    const float s = simd_sum(dot)/sqrt(float(WIDTH)), gate = 1/(1 + exp(-sign(s)*sqrt(max(abs(s), 1e-6f))));
    for (int i = lane; i < WIDTH; i += 32) { const float v = value[own + i]*gate; d += v*v; }
    const float scale = 1/sqrt(simd_sum(d)/WIDTH + EPS);
    for (int i = lane, n = 0; i < WIDTH; i += 32, ++n) { const float v = value[own + i]*gate; added[from + i] = h[n] + v; window[to + i] = v*scale*norm_conv[part + i]; }
}
// The 9 rows before the check. Groups: 256 channels each x GRAMS
kernel void plain_gram_window(constant Check & c [[buffer(0)]], device const float * old [[buffer(1)]], device float * window [[buffer(2)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    for (int i = at.x*256 + lane, n = 0; n < 8; ++n, i += 32) window[at.y*STREAMS*WIDTH + i] = old[(c.kept + at.y)*STREAMS*WIDTH + i];
}
// The row itself and the 3rd, 6th and 9th before it on its path. Nothing is owed after this part. Groups: 256 channels each x rows
kernel void plain_gram_conv(device const float * window [[buffer(1)]], device const half * filter [[buffer(2)]], device const Line * lines [[buffer(3)]], device float * added [[buffer(4)]], device float * owed [[buffer(5)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    int from[4];
    for (int k = 0; k < 4; ++k) from[k] = older(lines, at.y, (3 - k)*3, GRAMS)*STREAMS*WIDTH;
    for (int c = at.x*256 + lane, n = 0; n < 8; ++n, c += 32) {
        float s = 0;
        for (int k = 0; k < 4; ++k) s += window[from[k] + c]*float(filter[c*4 + k]);
        added[at.y*STREAMS*WIDTH + c] += s/(1 + exp(-s));
        if (c < WIDTH) owed[at.y*WIDTH + c] = 0;
    }
}
// After a prompt: its last 9 rows are the next check's older ones. Groups: 256 channels each
kernel void plain_gram_front(constant Check & c [[buffer(0)]], device float * window [[buffer(1)]], uint at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (c.open) return;
    for (int i = at*256 + lane, n = 0; n < 8; ++n, i += 32) for (int r = 0; r < GRAMS; ++r) window[r*STREAMS*WIDTH + i] = window[(c.rows + r)*STREAMS*WIDTH + i];
}

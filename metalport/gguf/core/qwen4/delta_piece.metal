// Qwen4's delta net for pieces of a prompt, what lies between its two products (piece.h): a chain of rows of one chat, and all of them go into the state. What it calculates is in qwen4_plain.metal.
// Nothing here knows how many rows there are, that is in Check. They stay in scratch. Only the state and the front of the window are the chat's.
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
constant int HEAD = 128, KEYS = 16, VALUES = 32, CHANNELS = 8192, PRODUCTS = CHANNELS + VALUES*HEAD, WINDOW = 3, ROWS = 16, SET = 8, FOURS = HEAD/4;
constant float EPS = 1e-6f;

// A lane's four channels of row t, which is negative before the piece
inline float4 channels(device const float4 * products, device const float4 * old, int kept, int t, int column) { return t < 0 ? old[(kept + WINDOW + t)*CHANNELS/4 + column] : products[t*PRODUCTS/4 + column]; }
// q, k and v: convolution along the chain, SiLU, and length 1 for q and k. Groups: 64 heads x sets of SET rows
kernel void delta_piece_heads(constant Check & c [[buffer(0)]], device const float4 * products [[buffer(1)]], device const float4 * old [[buffer(2)]], device float4 * window [[buffer(3)]], device const float4 * filter [[buffer(4)]],
        device float4 * queries [[buffer(5)]], device float4 * keys [[buffer(6)]], device float4 * values [[buffer(7)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int head = at.x, column = head*FOURS + lane, first = at.y*SET, end = min(first + SET, int(c.rows));
    const float4x4 taps = transpose(float4x4(filter[column*4], filter[column*4 + 1], filter[column*4 + 2], filter[column*4 + 3]));
    float4 a = channels(products, old, c.kept, first - 3, column), b = channels(products, old, c.kept, first - 2, column), d = channels(products, old, c.kept, first - 1, column);
    for (int t = first; t < end; ++t) {
        const float4 now = channels(products, old, c.kept, t, column);
        float4 r = taps[0]*a + taps[1]*b + taps[2]*d + taps[3]*now;
        r = r/(1 + exp(-r));
        if (head < 2*KEYS) r *= 1/sqrt(simd_sum(dot(r, r)) + EPS);
        if (head < KEYS) queries[(t*KEYS + head)*FOURS + lane] = r;
        else if (head < 2*KEYS) keys[(t*KEYS + head - KEYS)*FOURS + lane] = r;
        else values[(t*VALUES + head - 2*KEYS)*FOURS + lane] = r;
        a = b; b = d; d = now;
    }
    if (at.y == 0) EVERY (int j = 0; j < WINDOW; ++j) window[j*CHANNELS/4 + column] = channels(products, old, c.kept, int(c.rows) + j - WINDOW, column);       // the next check's older rows
}
// Decay (as it multiplies the state) and beta of each head. Groups: rows
kernel void delta_piece_gates(device const float * ba [[buffer(1)]], device const float * bias [[buffer(2)]], device const float * factor [[buffer(3)]], device float2 * gates [[buffer(4)]],
        uint t [[threadgroup_position_in_grid]], ushort h [[thread_index_in_simdgroup]]) {
    gates[t*VALUES + h] = float2(exp(log(1 + exp(ba[t*2*VALUES + VALUES + h] + bias[h]))*factor[h]), 1/(1 + exp(-ba[t*2*VALUES + h])));
}
// As in delta.metal: a token changes four rows of a head's state
inline void add_token(thread float4 (& s)[4], float4 key, float4 value, float decay, float beta) {
    EVERY (short j = 0; j < 4; ++j) s[j] *= decay;
    const float4 d = (value - simd_sum(float4(dot(s[0], key), dot(s[1], key), dot(s[2], key), dot(s[3], key))))*beta;
    EVERY (short j = 0; j < 4; ++j) s[j] += key*d[j];
}
// The state takes the kept rows of the check before and then the piece's, and each of these gets its output. A SIMD group has four of the 128 rows of a head's state from the first token
// to the last, so it never waits for others. Groups: 32 heads x 32 fours
kernel void delta_piece_state(constant Check & c [[buffer(0)]], device const float4 * before [[buffer(1)]], device float4 * after [[buffer(2)]], device const float4 * old_keys [[buffer(3)]], device const float4 * old_values [[buffer(4)]],
        device const float * old_gates [[buffer(5)]], device const float4 * queries [[buffer(6)]], device const float4 * keys [[buffer(7)]], device const float4 * values [[buffer(8)]], device const float2 * gates [[buffer(9)]],
        device float4 * sums [[buffer(10)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int h = at.y, four = at.x, shared = h%KEYS, place = (h*HEAD + four*4)*FOURS + lane;
    float4 s[4];
    EVERY (short j = 0; j < 4; ++j) s[j] = before[place + j*FOURS];
    for (int i = 0; i < int(c.kept); ++i) add_token(s, old_keys[(i*KEYS + shared)*FOURS + lane], old_values[(i*VALUES + h)*FOURS + four], old_gates[i*VALUES + h], old_gates[(ROWS + i)*VALUES + h]);
    for (int t = 0; t < int(c.rows); ++t) {
        const float2 g = gates[t*VALUES + h];
        add_token(s, keys[(t*KEYS + shared)*FOURS + lane], values[(t*VALUES + h)*FOURS + four], g.x, g.y);
        const float4 q = queries[(t*KEYS + shared)*FOURS + lane], r = simd_sum(float4(dot(s[0], q), dot(s[1], q), dot(s[2], q), dot(s[3], q)));
        if (lane == 0) sums[(t*VALUES + h)*FOURS + four] = r/sqrt(float(HEAD));
    }
    EVERY (short j = 0; j < 4; ++j) after[place + j*FOURS] = s[j];
}
// Norm of a head, and its gate. Groups: 32 heads x sets of SET rows
kernel void delta_piece_gate(constant Check & c [[buffer(0)]], device const float4 * sums [[buffer(1)]], device const float4 * gamma [[buffer(2)]], device const float4 * products [[buffer(3)]], device half4 * out [[buffer(4)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int h = at.x, first = at.y*SET, end = min(first + SET, int(c.rows));
    for (int t = first; t < end; ++t) {
        const float4 v = sums[(t*VALUES + h)*FOURS + lane], z = products[t*PRODUCTS/4 + CHANNELS/4 + h*FOURS + lane];
        out[(t*VALUES + h)*FOURS + lane] = half4(v*(1/sqrt(simd_sum(dot(v, v))/HEAD + EPS))*gamma[lane]/(1 + exp(-z)));
    }
}

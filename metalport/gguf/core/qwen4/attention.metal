// Qwen4's attention in 4 waves, weights in the file's order, FP32. What it calculates is in qwen4_plain.metal, where a chat keeps keys and values in qwen4.h.
//   products   2,048 values to q with its gates (8,192), k and v (512 each), the key for choosing (128), and for long chats the query for it (512)
//   store      keys and values of these rows, and the means of the groups of 4 tokens that are settled now. At the same time each row of a long chat chooses its 512 best groups
//   look       one thread group for each head and row, so every row may see other tokens, and its time does not depend on the chat's length behind 2,048 tokens
//   output     4,096 values to 2,048
// The rows of a chat have to be a chain.
// Pieces of a prompt, 17 to 512 rows of one chat, go through the same steps with other products: a thread group reads its weights once for up to 32 rows. There the groups are finished before a row chooses.
#define EVERY(x) _Pragma("clang loop unroll(full)") for (x)
constant int WIDTH = 2048, QUERIES = 16, SHARED = 2, WIDE = 256, SCOUTS = 4, HEAD = 128, FOUR = 4, TOP = 512, BLOCK = 256;
constant int LIST = TOP + 32;                       // distance of two rows' lists. Number TOP of a list is how many groups it has
constant float EPS = 1e-6f, NOTHING = -FLT_MAX/2;
constant uint VALUES_AT = BLOCK*SHARED*WIDE*2, INDEX_AT = 2*VALUES_AT, GROUPS_AT = INDEX_AT + BLOCK*HEAD*2;
#include "qwen4/tiles.metalh"

// Groups: outputs/8/TILES x sets of 8 rows
template<int IN, int OUT, short TILES, short GROUPS> kernel void attention_product(device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[GROUPS][TILES][32];
    const int first = at.y*8, output = at.x*TILES*8;
    const Inputs in(x, first, IN, lane);
    EVERY (short t = 0; t < TILES; ++t) {
        simdgroup_float8x8 sum = q8_tile(w + (output + t*8 + fm_of(lane))*(IN/32*34), in, sg, GROUPS, IN/32, lane);
        parts[sg][t][lane] = float2(sum.thread_elements()[0], sum.thread_elements()[1]);
    }
    tiles_end<TILES, GROUPS>(parts, out + output, OUT, first, lane, sg);
}
// BF16, WIDTH inputs. A SIMD group has one output for all rows. Groups: outputs/8
struct Small { uint outputs; };
kernel void attention_small(device const ushort4 * w [[buffer(1)]], device const float4 * x [[buffer(2)]], device float * out [[buffer(3)]], constant Small & p [[buffer(30)]],
        uint at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint output = at*8 + sg;
    float4 m[16];
    EVERY (short i = 0; i < 16; ++i) m[i] = as_type<float4>(uint4(w[output*WIDTH/4 + i*32 + lane]) << 16);
    for (int r = 0; r < rows; ++r) {
        float sum = 0;
        EVERY (short i = 0; i < 16; ++i) sum += dot(m[i], x[r*WIDTH/4 + i*32 + lane]);
        sum = simd_sum(sum);
        if (lane == 0) out[r*p.outputs + output] = sum;
    }
}

// The same with 8x8 matrices. Groups: outputs/8/TILES x sets of 8 rows
template<short TILES, short GROUPS> kernel void attention_small_tiles(device const ushort * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]], constant Small & p [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[GROUPS][TILES][32];
    const int first = at.y*8, output = at.x*TILES*8;
    const Inputs in(x, first, WIDTH, lane);
    EVERY (short t = 0; t < TILES; ++t) {
        device const ushort4 * line = (device const ushort4 *) (w + (output + t*8 + fm_of(lane))*WIDTH) + fn_of(lane);
        simdgroup_float8x8 sum = zero();
        for (short b = sg; b < WIDTH/32; b += GROUPS) {
            const float4 m0 = as_type<float4>(uint4(line[8*b]) << 16), m1 = as_type<float4>(uint4(line[8*b + 1]) << 16), x0 = in.x[0][8*b], x1 = in.x[1][8*b];
            EVERY (short i = 0; i < 4; ++i) simdgroup_multiply_accumulate(sum, held(m0[i], m1[i]), held(x0[i], x1[i]), sum);
        }
        parts[sg][t][lane] = float2(sum.thread_elements()[0], sum.thread_elements()[1]);
    }
    tiles_end<TILES, GROUPS>(parts, out + output, p.outputs, first, lane, sg);
}

// Products of a piece of a prompt: a thread group has TILES*8 outputs for SETS*8 rows, inputs in FP16, sums in FP32. Kernels don't use `rows`, so that one pipeline does every length: rows behind the last one are calculated as well.
// Groups: outputs/8/TILES x sets of SETS*8 rows
struct Q8 {
    static constexpr int line(int in) { return in/32*34; }
    static void load(device const uchar * w, short b, short fn, thread float4 & m0, thread float4 & m1) {
        device const uchar * block = w + b*34;
        const float d = *(device const half *) block;
        const ushort4 q = *(device const packed_ushort4 *) (block + 2 + 4*fn);
        m0 = d*float4(as_type<char4>(q.xy)); m1 = d*float4(as_type<char4>(q.zw));
    }
};
struct B16 {
    static constexpr int line(int in) { return in*2; }
    static void load(device const uchar * w, short b, short fn, thread float4 & m0, thread float4 & m1) {
        device const ushort4 * v = (device const ushort4 *) w + 8*b + fn;
        m0 = as_type<float4>(uint4(v[0]) << 16); m1 = as_type<float4>(uint4(v[1]) << 16);
    }
};
template<typename W, int IN, int OUT, short TILES, short SETS, typename X> kernel void attention_piece(device const uchar * w [[buffer(1)]], device const X * x [[buffer(2)]], device float * out [[buffer(3)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short GROUPS = 8;
    threadgroup float2 parts[GROUPS][TILES*SETS][32];
    const int first = at.y*SETS*8, output = at.x*TILES*8;
    const short fm = fm_of(lane), fn = fn_of(lane);
    device const vec<X, 4> * in = (device const vec<X, 4> *) (x + (first + fn)*IN) + fm;       // what the lane needs of row fn, then of fn + 1
    device const uchar * lines = w + (output + fm)*W::line(IN);
    simdgroup_float8x8 sum[TILES][SETS];
    EVERY (short t = 0; t < TILES; ++t) EVERY (short r = 0; r < SETS; ++r) sum[t][r] = zero();
    for (short b = sg; b < IN/32; b += GROUPS) {
        float4 x0[SETS], x1[SETS];
        EVERY (short r = 0; r < SETS; ++r) { x0[r] = float4(in[r*8*(IN/4) + 8*b]); x1[r] = float4(in[(r*8 + 1)*(IN/4) + 8*b]); }
        EVERY (short t = 0; t < TILES; ++t) {
            float4 m0, m1;
            W::load(lines + t*8*W::line(IN), b, fn, m0, m1);
            EVERY (short i = 0; i < 4; ++i) { const simdgroup_float8x8 m = held(m0[i], m1[i]); EVERY (short r = 0; r < SETS; ++r) simdgroup_multiply_accumulate(sum[t][r], m, held(x0[r][i], x1[r][i]), sum[t][r]); }
        }
    }
    EVERY (short t = 0; t < TILES; ++t) EVERY (short r = 0; r < SETS; ++r) parts[sg][t*SETS + r][lane] = float2(sum[t][r].thread_elements()[0], sum[t][r].thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = sg; n < TILES*SETS; n += GROUPS) {
        float2 v = 0;
        EVERY (short i = 0; i < GROUPS; ++i) v += parts[i][n][lane];
        device float * to = out + (first + n%SETS*8 + fn)*OUT + output + n/SETS*8 + fm;
        to[0] = v.x; to[OUT] = v.y;
    }
}

// Rotation of a head's first 64 values, where value i is turned with value i + 32. A lane has the values 4*lane to 4*lane + 3, so its partner is 8 lanes away
inline float4 turned(float4 v, ushort lane, uint position) {
    const float4 other = simd_shuffle_xor(v, 8);
    if (lane >= 16) return v;
    const float4 a = float(position)*pow(1e7f, -(float4(0, 1, 2, 3) + 4*(lane%8))/32.0f), c = cos(a), s = sin(a);
    return lane < 8 ? v*c - other*s : other*s + v*c;
}
inline float4 normed_head(float4 v, device const float4 * gamma, ushort lane) { return v*(1/sqrt(simd_sum(dot(v, v))/HEAD + EPS))*gamma[lane]; }

struct Block { device uchar * at; };
struct Share { uint at, groups, from; };            // at: where the layer's part of a block begins. groups: distance of two rows' scores. 0: no row can have more than TOP groups, so there is no list. from: the first row that chooses
// A token's key for choosing: of an older one as it is stored, of this check's rows from the product
inline float4 index_of(device const Block * table, device const float4 * now, uint at, uint stored, uint t, ushort lane) {
    return t < stored ? float4(((device const half4 *) (table[t/BLOCK].at + at + INDEX_AT))[t%BLOCK*HEAD/4 + lane]) : float4(half4(now[(t - stored)*HEAD/4 + lane]));
}
inline float4 group_key(constant Check & c, device const Block * table, device const float4 * now, device const float4 * gamma, uint at, uint g, ushort lane) {
    float4 v = 0;
    EVERY (short b = 0; b < FOUR; ++b) v += index_of(table, now, at, c.stored, g*FOUR + b, lane);
    return turned(normed_head(v/FOUR, gamma, lane), lane, g*FOUR + c.first - c.stored);
}
// Groups: SHARED x rows
kernel void attention_store(constant Check & c [[buffer(0)]], device const float4 * k [[buffer(1)]], device const float4 * v [[buffer(2)]], device const float4 * index [[buffer(3)]], device const float4 * gamma [[buffer(4)]],
        device const Block * table [[buffer(5)]], constant Share & p [[buffer(30)]], uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint token = c.stored + at.y, from = (at.y*SHARED + at.x)*WIDE/4 + lane;
    device uchar * block = table[token/BLOCK].at + p.at;
    device half4 * key = (device half4 *) block + (token%BLOCK*SHARED + at.x)*WIDE/4 + lane, * value = key + VALUES_AT/8;
    float4 a = k[from], b = k[from + 32];
    const float f = 1/sqrt(simd_sum(dot(a, a) + dot(b, b))/WIDE + EPS);
    key[0] = half4(turned(a*f*gamma[lane], lane, c.first + at.y)); key[32] = half4(b*f*gamma[lane + 32]);
    value[0] = half4(v[from]); value[32] = half4(v[from + 32]);
    if (at.x == 0) ((device half4 *) (block + INDEX_AT))[token%BLOCK*HEAD/4 + lane] = half4(index[at.y*HEAD/4 + lane]);
}
// The complete groups that can't be taken back. Groups: as many as there can be
kernel void attention_groups(constant Check & c [[buffer(0)]], device const float4 * index [[buffer(1)]], device const float4 * gamma [[buffer(2)]], device const Block * table [[buffer(3)]], constant Share & p [[buffer(30)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint g = (c.stored - c.kept)/FOUR + n;
    if (g >= (c.open ? c.stored : c.stored + c.rows)/FOUR) return;
    ((device half4 *) (table[g*FOUR/BLOCK].at + p.at + GROUPS_AT))[g%(BLOCK/FOUR)*HEAD/4 + lane] = half4(group_key(c, table, index, gamma, p.at, g, lane));
}

// A row's TOP best complete groups in the order of the text. Among equal ones the earlier is better. It makes the groups that the step above makes at the same time, and those of this check's rows, for itself. For a PIECE of a prompt all groups are made before.
// A SIMD group has one stretch of the groups. Groups: rows
template<bool PIECE> kernel void attention_choose(constant Check & c [[buffer(0)]], device const float4 * scout [[buffer(1)]], device const float4 * gamma_q [[buffer(2)]], device const float4 * gamma_k [[buffer(3)]], device const float4 * index [[buffer(4)]],
        device const Block * table [[buffer(5)]], device uint * scores [[buffer(6)]], device uint * list [[buffer(7)]], constant Share & p [[buffer(30)]],
        uint at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
    threadgroup uint3 counts[2][32];                // in turns, so that one barrier for each pass is enough
    const uint row = p.from + at, all = (c.stored + row + 1)/FOUR, settled = PIECE ? all : (c.stored - c.kept)/FOUR;
    list += row*LIST; scores += at*p.groups;
    if (all <= uint(TOP)) {
        for (uint i = sg*32 + lane; i < all; i += sgs*32) list[i] = i;
        if (sg == 0 && lane == 0) list[TOP] = all;
        return;
    }
    float4 q[SCOUTS];
    EVERY (short h = 0; h < SCOUTS; ++h) q[h] = turned(normed_head(scout[(row*SCOUTS + h)*HEAD/4 + lane], gamma_q, lane), lane, c.first + row);
    const uint each = (all + sgs - 1)/sgs, from = sg*each, to = min(from + each, all);
    uint high = 0, low = ~0u;
    for (uint g = from; g < to; ++g) {
        float4 x;
        if (g < settled) x = float4(((device const half4 *) (table[g*FOUR/BLOCK].at + p.at + GROUPS_AT))[g%(BLOCK/FOUR)*HEAD/4 + lane]);
        else x = float4(half4(group_key(c, table, index, gamma_k, p.at, g, lane)));         // rounded as it will be stored, so that a later row sees the same whether it comes in this check or the next one
        const float4 s = max(simd_sum(float4(dot(q[0], x), dot(q[1], x), dot(q[2], x), dot(q[3], x))), 0.0f);
        const uint score = as_type<uint>(abs((s.x + s.y + s.z + s.w)/sqrt(float(HEAD))));
        high = max(high, score); low = min(low, score);
        if (lane == 0) scores[g] = score;
    }
    if (lane == 0) counts[1][sg] = uint3(high, low, 0);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (short i = 0; i < sgs; ++i) { high = max(high, counts[1][i].x); low = min(low, counts[1][i].y); }
    // Scores are not negative, so their bits are in the same order as they are. Two bits at a time, from the first one that is not the same in all: the largest number that at least TOP groups reach.
    // A number that exactly TOP groups reach is as good
    const int open = (33 - int(clz(high ^ low)))/2*2;
    uint least = open >= 32 ? 0 : high >> open << open;
    short turn = 0;
    for (int bit = open - 2; bit >= 0; bit -= 2, turn ^= 1) {
        const uint3 mark = least + (uint3(1, 2, 3) << bit);
        uint3 n = 0;
        for (uint g = from + lane; g < to; g += 32) n += uint3(scores[g] >= mark);
        n = simd_sum(n);
        if (lane == 0) counts[turn][sg] = n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n = 0;
        for (short i = 0; i < sgs; ++i) n += counts[turn][i];
        least += uint(n.z >= uint(TOP) ? 3 : n.y >= uint(TOP) ? 2 : n.x >= uint(TOP) ? 1 : 0) << bit;
        if (any(n == uint(TOP))) { turn ^= 1; break; }
    }
    // All above it, and the first ones of those that are equal to it
    uint3 n = 0;
    for (uint g = from + lane; g < to; g += 32) n += uint3(scores[g] > least, scores[g] == least, 0);
    n = simd_sum(n);
    if (lane == 0) counts[turn][sg] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint above = 0, place = 0, equal = 0;
    for (short i = 0; i < sgs; ++i) above += counts[turn][i].x;
    const uint room = TOP - above;
    for (short i = 0; i < sg; ++i) { place += counts[turn][i].x + min(counts[turn][i].y, room - min(room, equal)); equal += counts[turn][i].y; }
    for (uint g = from; g < to; g += 32) {
        const uint mine = g + lane, score = mine < to ? scores[mine] : 0;
        const uint same = mine < to && score == least, before = equal + simd_prefix_exclusive_sum(same);
        const uint take = mine < to && (score > least || (same && before < room)), where = place + simd_prefix_exclusive_sum(take);
        if (take) list[where] = mine;
        place += simd_sum(take); equal += simd_sum(same);
    }
    if (sg == 0 && lane == 0) list[TOP] = TOP;
}

// HEADS heads of a row that share their keys and values: a lane has 8 of the 256 values of each query, of a key and of a value, and the SIMD groups take QUADS groups of 4 tokens at a time in turns. Each head's largest score
// so far is taken out of its sums, and they are made smaller whenever it grows. HEADS doesn't change the order in which a head adds. Groups: QUERIES/HEADS x rows
template<short GROUPS, short QUADS, short HEADS> kernel void attention_look(constant Check & c [[buffer(0)]], device const float4 * products [[buffer(1)]], device const float4 * gamma [[buffer(2)]], device const Block * table [[buffer(3)]],
        device const uint * list [[buffer(4)]], device float4 * out [[buffer(5)]], constant Share & p [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int TOKEN = SHARED*WIDE/4;            // from a token's key to the next one's
    threadgroup float4 parts[GROUPS][HEADS][WIDE/4];
    threadgroup float2 ends[GROUPS][HEADS];
    const uint row = at.y, head = at.x*HEADS, total = c.stored + row + 1, complete = total/FOUR, over = total%FOUR;
    list += row*LIST;
    const uint count = p.groups ? list[TOP] : complete, quads = count + (over ? 1 : 0);
    products += (row*QUERIES + head)*2*WIDE/4; out += (row*QUERIES + head)*WIDE/4;
    float4 q0[HEADS], q1[HEADS], r0[HEADS], r1[HEADS];
    float top[HEADS], sum[HEADS];
    EVERY (short h = 0; h < HEADS; ++h) {
        const float4 a = products[h*2*WIDE/4 + lane], b = products[h*2*WIDE/4 + lane + 32];
        const float f = 1/sqrt(simd_sum(dot(a, a) + dot(b, b))/WIDE + EPS)/sqrt(float(WIDE));
        q0[h] = turned(a*f*gamma[lane], lane, c.first + row); q1[h] = b*(f*gamma[lane + 32]);
        r0[h] = 0; r1[h] = 0; top[h] = NOTHING; sum[h] = 0;
    }
    const uint side = head/(QUERIES/SHARED)*WIDE/4 + lane;
    for (uint first = sg*QUADS; first < quads; first += GROUPS*QUADS) {
        device const half4 * key[QUADS];
        float4 s[HEADS][QUADS];
        EVERY (short i = 0; i < QUADS; ++i) {
            const uint n = min(first + i, quads - 1), g = n == count ? complete : p.groups ? list[n] : n;
            key[i] = (device const half4 *) (table[g*FOUR/BLOCK].at + p.at) + g%(BLOCK/FOUR)*FOUR*TOKEN + side;
            EVERY (short j = 0; j < FOUR; ++j) {
                const float4 a = float4(key[i][j*TOKEN]), b = float4(key[i][j*TOKEN + 32]);
                EVERY (short h = 0; h < HEADS; ++h) s[h][i][j] = dot(q0[h], a) + dot(q1[h], b);
            }
        }
        EVERY (short h = 0; h < HEADS; ++h) {
            EVERY (short i = 0; i < QUADS; ++i) {
                s[h][i] = simd_sum(s[h][i]);
                if (first + i >= count) s[h][i] = select(float4(NOTHING), s[h][i], uint4(0, 1, 2, 3) < (first + i == count ? over : 0));     // tokens behind the last complete group, or none
            }
            float4 m = s[h][0];
            EVERY (short i = 1; i < QUADS; ++i) m = max(m, s[h][i]);
            const float most = max(max(m.x, m.y), max(m.z, m.w));
            if (most > top[h]) { const float less = exp(top[h] - most); r0[h] *= less; r1[h] *= less; sum[h] *= less; top[h] = most; }
            EVERY (short i = 0; i < QUADS; ++i) { s[h][i] = exp(s[h][i] - top[h]); sum[h] += s[h][i].x + s[h][i].y + s[h][i].z + s[h][i].w; }
        }
        EVERY (short i = 0; i < QUADS; ++i) EVERY (short j = 0; j < FOUR; ++j) {
            const float4 a = float4(key[i][VALUES_AT/8 + j*TOKEN]), b = float4(key[i][VALUES_AT/8 + j*TOKEN + 32]);
            EVERY (short h = 0; h < HEADS; ++h) { r0[h] += s[h][i][j]*a; r1[h] += s[h][i][j]*b; }
        }
    }
    EVERY (short h = 0; h < HEADS; ++h) {
        parts[sg][h][lane] = r0[h]; parts[sg][h][lane + 32] = r1[h];
        if (lane == 0) ends[sg][h] = float2(top[h], sum[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short n = sg; n < 2*HEADS; n += GROUPS) {          // half a head each
        const short h = n/2, place = n%2*32 + lane;
        float highest = NOTHING, all = 0;
        EVERY (short i = 0; i < GROUPS; ++i) highest = max(highest, ends[i][h].x);
        float4 v = 0;
        EVERY (short i = 0; i < GROUPS; ++i) { const float w = exp(ends[i][h].x - highest); all += w*ends[i][h].y; v += w*parts[i][h][place]; }
        out[h*WIDE/4 + place] = v/all/(1 + exp(-products[(h*2 + 1)*WIDE/4 + place]));
    }
}
// A piece's look with 8x8 matrices: a thread group has the 8 heads that share keys and values, for ROWS rows behind each other, and reads the groups of tokens that any of these rows looks at.
// The rows' lists become one: a group's number, and above it a bit for each row that has it. The group that isn't complete yet belongs to its row's. In no order that means something. The first word is how many they are
constant int JOINED = TOP + 1;                      // groups of a row, at most
constant uint NUMBER = (1 << 24) - 1;
// Groups: sets of ROWS rows
template<int ROWS> kernel void attention_join(constant Check & c [[buffer(0)]], device const uint * list [[buffer(1)]], device uint * joined [[buffer(2)]], device atomic_uint * seen [[buffer(3)]],
        uint at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
    threadgroup uchar who[ROWS][JOINED];            // the rows that have it, 0 if an earlier row has it too
    threadgroup uint counts[32];
    uint have[ROWS], open[ROWS];                    // complete groups of a row, and its group that isn't
    EVERY (short r = 0; r < ROWS; ++r) {
        const uint row = min(at*ROWS + r, c.rows - 1), total = c.stored + row + 1;
        have[r] = list[row*LIST + TOP]; open[r] = total%FOUR ? total/FOUR : NUMBER;
    }
    joined += at*(ROWS*JOINED + 1);
    const uint last = min(c.stored + at*ROWS + ROWS, c.stored + c.rows) - 1;
    if ((last + 1)/FOUR <= uint(TOP)) {             // every row has all its groups: the same order as in a piece that doesn't choose
        for (uint n = sg*32 + lane; n <= last/FOUR; n += sgs*32) joined[1 + n] = n | ~NUMBER;
        if (sg == 0 && lane == 0) joined[0] = last/FOUR + 1;
        return;
    }
    uint mine = 0;
    EVERY (short r = 0; r < ROWS; ++r) {
        device const uint * own = list + min(at*ROWS + r, c.rows - 1)*LIST;
        for (uint n = sg*32 + lane; n < have[r] + 1; n += sgs*32) {
            const uint g = n == have[r] ? open[r] : own[n];
            uint bits = g == NUMBER ? 0 : 1 << r;
            EVERY (short o = 0; o < ROWS; ++o) if (o != r && bits) {
                device const uint * other = list + min(at*ROWS + o, c.rows - 1)*LIST;
                uint low = 0, high = have[o];       // the first one that isn't before g
                while (low < high) { const uint mid = (low + high)/2; if (other[mid] < g) low = mid + 1; else high = mid; }
                if (g == open[o] || (low < have[o] && other[low] == g)) bits = o < r ? 0 : bits | 1 << o;
            }
            who[r][n] = bits; mine += bits != 0;
        }
    }
    mine = simd_sum(mine);
    if (lane == 0) counts[sg] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint place = 1, all = 0;
    for (short i = 0; i < sgs; ++i) { place += i < sg ? counts[i] : 0; all += counts[i]; }
    if (sg == 0 && lane == 0) { joined[0] = all; atomic_fetch_add_explicit(seen, all, memory_order_relaxed); atomic_fetch_add_explicit(seen + 1, 1, memory_order_relaxed); }
    EVERY (short r = 0; r < ROWS; ++r) {
        device const uint * own = list + min(at*ROWS + r, c.rows - 1)*LIST;
        for (uint first = sg*32; first < have[r] + 1; first += sgs*32) {
            const uint n = first + lane, bits = n < have[r] + 1 ? who[r][n] : 0, take = bits != 0, where = place + simd_prefix_exclusive_sum(take);
            if (take) joined[where] = (n == have[r] ? open[r] : own[n]) | bits << 24;
            place += simd_sum(take);
        }
    }
}
// The lanes that have the same queries of a matrix, and other tokens
template<typename F> inline float2 over_tokens(float2 v, F f) { v = f(v, simd_shuffle_xor(v, 2)); v = f(v, simd_shuffle_xor(v, 4)); return f(v, simd_shuffle_xor(v, 16)); }
struct Largest { float2 operator()(float2 a, float2 b) const { return max(a, b); } };
struct Added { float2 operator()(float2 a, float2 b) const { return a + b; } };
inline int line_of(short r, short h) { return (r*QUERIES + h)*2*WIDE/4; }          // where a query of a row begins
inline uint entry_of(device const uint * joined, bool listed, uint n) { return listed ? joined[1 + n] : n | ~NUMBER; }
inline device const half4 * keys_of(device const Block * table, uint at, uint g, uint side) { return (device const half4 *) (table[g*FOUR/BLOCK].at + at) + (g%(BLOCK/FOUR)*FOUR*SHARED + side)*WIDE/4; }
// 8 SIMD groups take turns of TILES*8 tokens: the scores of their tokens, then all look for each query's largest score so far, then each adds 32 of the 256 values of all tokens of the turn. Writes the queries back as they are used.
// Groups: SHARED x sets of ROWS rows
template<short ROWS, short TILES> kernel void attention_look_joined(constant Check & c [[buffer(0)]], device float4 * products [[buffer(1)]], device const float4 * gamma [[buffer(2)]], device const Block * table [[buffer(3)]],
        device const uint * joined [[buffer(4)]], device float4 * out [[buffer(5)]], constant Share & p [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int TOKEN = SHARED*WIDE/4, SIDE = QUERIES/SHARED, ENTRIES = 2*TILES, TURN = 8*ENTRIES;
    threadgroup float2 weight[8][TILES][ROWS][32], tops[8][ROWS][4];
    const short fm = fm_of(lane), fn = fn_of(lane);
    const uint row = at.y*ROWS, last = c.stored + c.rows - 1;
    joined += at.y*(ROWS*JOINED + 1);
    const uint count = p.groups ? joined[0] : min(c.stored + row + ROWS - 1, last)/FOUR + 1;
    products += (row*QUERIES + at.x*SIDE)*2*WIDE/4; out += (row*QUERIES + at.x*SIDE)*WIDE/4;
    EVERY (short i = 0; i < ROWS; ++i) {
        const short n = sg*ROWS + i, r = n/SIDE;
        device float4 * v = products + line_of(r, n%SIDE) + lane;
        const float4 a = v[0], b = v[32];
        const float f = 1/sqrt(simd_sum(dot(a, a) + dot(b, b))/WIDE + EPS)/sqrt(float(WIDE));
        v[0] = turned(a*f*gamma[lane], lane, c.first + row + r); v[32] = b*(f*gamma[lane + 32]);
    }
    threadgroup_barrier(mem_flags::mem_device);
    float2 top[ROWS], sum[ROWS];
    simdgroup_float8x8 result[4][ROWS];             // values 4*fm + s of this SIMD group's 32, for two queries
    EVERY (short r = 0; r < ROWS; ++r) { top[r] = NOTHING; sum[r] = 0; EVERY (short s = 0; s < 4; ++s) result[s][r] = zero(); }
    for (uint first = 0; first < count; first += TURN) {
        simdgroup_float8x8 score[TILES][ROWS];
        device const half4 * key[TILES];
        uint word[TILES];
        EVERY (short t = 0; t < TILES; ++t) {
            const uint n = first + sg*ENTRIES + t*2 + fm/4, e = entry_of(joined, p.groups, min(n, count - 1));
            word[t] = n < count ? e : e & NUMBER;
            key[t] = keys_of(table, p.at, e & NUMBER, at.x) + fm%4*TOKEN + fn;
            EVERY (short r = 0; r < ROWS; ++r) score[t][r] = zero();
        }
        EVERY (short b = 0; b < WIDE/32; ++b) {
            float4 q0[ROWS], q1[ROWS];
            EVERY (short r = 0; r < ROWS; ++r) { q0[r] = products[line_of(r, fn) + b*8 + fm]; q1[r] = products[line_of(r, fn + 1) + b*8 + fm]; }
            EVERY (short t = 0; t < TILES; ++t) {
                const float4 k0 = float4(key[t][b*8]), k1 = float4(key[t][b*8 + 1]);
                EVERY (short s = 0; s < 4; ++s) { const simdgroup_float8x8 k = held(k0[s], k1[s]); EVERY (short r = 0; r < ROWS; ++r) simdgroup_multiply_accumulate(score[t][r], k, held(q0[r][s], q1[r][s]), score[t][r]); }
            }
        }
        float2 x[TILES][ROWS];
        EVERY (short r = 0; r < ROWS; ++r) {
            float2 most = NOTHING;
            EVERY (short t = 0; t < TILES; ++t) {
                const bool seen = (word[t] >> (24 + r) & 1) && (word[t] & NUMBER)*FOUR + fm%4 <= min(c.stored + row + r, last);
                x[t][r] = seen ? float2(score[t][r].thread_elements()[0], score[t][r].thread_elements()[1]) : float2(NOTHING);
                most = max(most, x[t][r]);
            }
            most = over_tokens(most, Largest());
            if (fm == 0) tops[sg][r][fn/2] = most;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        EVERY (short r = 0; r < ROWS; ++r) {
            float2 most = top[r];
            EVERY (short i = 0; i < 8; ++i) most = max(most, tops[i][r][fn/2]);
            const float2 less = exp(top[r] - most);
            top[r] = most; sum[r] *= less;
            EVERY (short s = 0; s < 4; ++s) { result[s][r].thread_elements()[0] *= less.x; result[s][r].thread_elements()[1] *= less.y; }
            EVERY (short t = 0; t < TILES; ++t) { const float2 w = select(exp(x[t][r] - most), float2(0), x[t][r] == NOTHING); sum[r] += w; weight[sg][t][r][lane] = w; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short i = 0; i < 8; ++i) EVERY (short t = 0; t < TILES; ++t) {
            const uint n = first + i*ENTRIES + t*2 + fn/4;
            device const half4 * value = keys_of(table, p.at, entry_of(joined, p.groups, min(n, count - 1)) & NUMBER, at.x) + VALUES_AT/8 + fn%4*TOKEN + sg*8 + fm;
            const float4 v0 = float4(value[0]), v1 = float4(value[TOKEN]);
            simdgroup_float8x8 w[ROWS];
            EVERY (short r = 0; r < ROWS; ++r) { const float2 y = weight[i][t][r][lane]; w[r] = held(y.x, y.y); }
            EVERY (short s = 0; s < 4; ++s) { const simdgroup_float8x8 v = held(v0[s], v1[s]); EVERY (short r = 0; r < ROWS; ++r) simdgroup_multiply_accumulate(result[s][r], v, w[r], result[s][r]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    EVERY (short r = 0; r < ROWS; ++r) { const float2 all = over_tokens(sum[r], Added()); if (fm == 0) tops[sg][r][fn/2] = all; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    EVERY (short r = 0; r < ROWS; ++r) {
        float2 all = 0;
        EVERY (short i = 0; i < 8; ++i) all += tops[i][r][fn/2];
        EVERY (short e = 0; e < 2; ++e) {
            float4 v;
            EVERY (short s = 0; s < 4; ++s) v[s] = result[s][r].thread_elements()[e];
            out[(r*QUERIES + fn + e)*WIDE/4 + sg*8 + fm] = v/all[e]/(1 + exp(-products[line_of(r, fn + e) + WIDE/4 + sg*8 + fm]));
        }
    }
}
#define NAMED(NAME, KERNEL, ...) template [[host_name(NAME)]] kernel decltype(KERNEL<__VA_ARGS__>) KERNEL<__VA_ARGS__>;
NAMED("attention_query", attention_product, 2048, 8192, 2, 8) NAMED("attention_shared", attention_product, 2048, 512, 2, 8)
NAMED("attention_output", attention_product, 4096, 2048, 1, 16)
NAMED("attention_index_tiles", attention_small_tiles, 1, 8) NAMED("attention_scout_tiles", attention_small_tiles, 2, 8)
NAMED("attention_choose", attention_choose, false) NAMED("attention_piece_choose", attention_choose, true)
#define PIECE(NAME, X, ...) NAMED("attention_piece_" NAME "_8", attention_piece, __VA_ARGS__, 1, X) NAMED("attention_piece_" NAME "_16", attention_piece, __VA_ARGS__, 2, X) \
    NAMED("attention_piece_" NAME "_24", attention_piece, __VA_ARGS__, 3, X) NAMED("attention_piece_" NAME "_32", attention_piece, __VA_ARGS__, 4, X)
PIECE("q", half, Q8, 2048, 8192, 2) PIECE("shared", half, Q8, 2048, 512, 2) PIECE("index", half, B16, 2048, 128, 1) PIECE("scout", half, B16, 2048, 512, 2) PIECE("output", float, Q8, 4096, 2048, 2)
#define LOOK(GROUPS, QUADS, HEADS) NAMED("attention_look_" #GROUPS "_" #QUADS "_" #HEADS, attention_look, GROUPS, QUADS, HEADS)
LOOK(4, 2, 1) LOOK(4, 2, 2) LOOK(4, 2, 4) LOOK(8, 1, 2) LOOK(4, 1, 4)
#define LOOK_JOINED(ROWS, TILES) NAMED("attention_join_" #ROWS, attention_join, ROWS) NAMED("attention_look_joined_" #ROWS, attention_look_joined, ROWS, TILES)
LOOK_JOINED(2, 4) LOOK_JOINED(4, 2) LOOK_JOINED(8, 1)

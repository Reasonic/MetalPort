// Qwen4's attention in 4 waves, weights in the file's order, FP32. What it calculates is in qwen4_plain.metal, where a chat keeps keys and values in qwen4.h.
//   products   2,048 values to q with its gates (8,192), k and v (512 each), the key for choosing (128), and for long chats the query for it (512)
//   store      keys and values of these rows, and the means of the groups of 4 tokens that are settled now. At the same time each row of a long chat chooses its 512 best groups
//   look       one thread group for each head and row, so every row may see other tokens, and its time does not depend on the chat's length behind 2,048 tokens
//   output     4,096 values to 2,048
// The rows of a chat have to be a chain.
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

// Rotation of a head's first 64 values, where value i is turned with value i + 32. A lane has the values 4*lane to 4*lane + 3, so its partner is 8 lanes away
inline float4 turned(float4 v, ushort lane, uint position) {
    const float4 other = simd_shuffle_xor(v, 8);
    if (lane >= 16) return v;
    const float4 a = float(position)*pow(1e7f, -(float4(0, 1, 2, 3) + 4*(lane%8))/32.0f), c = cos(a), s = sin(a);
    return lane < 8 ? v*c - other*s : other*s + v*c;
}
inline float4 normed_head(float4 v, device const float4 * gamma, ushort lane) { return v*(1/sqrt(simd_sum(dot(v, v))/HEAD + EPS))*gamma[lane]; }

struct Block { device uchar * at; };
struct Share { uint at, groups; };                  // at: where the layer's part of a block begins. groups: distance of two rows' scores. 0: no row can have more than TOP groups, so there is no list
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

// A row's TOP best complete groups in the order of the text. Among equal ones the earlier is better. It makes the groups that the step above makes at the same time, and those of this check's rows, for itself.
// A SIMD group has one stretch of the groups. Groups: rows
kernel void attention_choose(constant Check & c [[buffer(0)]], device const float4 * scout [[buffer(1)]], device const float4 * gamma_q [[buffer(2)]], device const float4 * gamma_k [[buffer(3)]], device const float4 * index [[buffer(4)]],
        device const Block * table [[buffer(5)]], device uint * scores [[buffer(6)]], device uint * list [[buffer(7)]], constant Share & p [[buffer(30)]],
        uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
    threadgroup uint3 counts[2][32];                // in turns, so that one barrier for each pass is enough
    const uint all = (c.stored + row + 1)/FOUR, settled = (c.stored - c.kept)/FOUR;
    list += row*LIST; scores += row*p.groups;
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

// A head of a row: a lane has 8 of the 256 values of the query, of a key and of a value, and the SIMD groups take QUADS groups of 4 tokens at a time in turns. The largest score so far is taken out of the sums, and the
// sums are made smaller whenever it grows. Groups: QUERIES x rows
template<short GROUPS, short QUADS> kernel void attention_look(constant Check & c [[buffer(0)]], device const float4 * products [[buffer(1)]], device const float4 * gamma [[buffer(2)]], device const Block * table [[buffer(3)]],
        device const uint * list [[buffer(4)]], device float4 * out [[buffer(5)]], constant Share & p [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int TOKEN = SHARED*WIDE/4;            // from a token's key to the next one's
    threadgroup float4 parts[GROUPS][WIDE/4];
    threadgroup float2 ends[GROUPS];
    const uint row = at.y, head = at.x, total = c.stored + row + 1, complete = total/FOUR, over = total%FOUR;
    list += row*LIST;
    const uint count = p.groups ? list[TOP] : complete, quads = count + (over ? 1 : 0);
    products += (row*QUERIES + head)*2*WIDE/4;
    float4 q0 = products[lane], q1 = products[lane + 32];
    const float f = 1/sqrt(simd_sum(dot(q0, q0) + dot(q1, q1))/WIDE + EPS)/sqrt(float(WIDE));
    q0 = turned(q0*f*gamma[lane], lane, c.first + row); q1 *= f*gamma[lane + 32];
    const uint side = head/(QUERIES/SHARED)*WIDE/4 + lane;
    float4 r0 = 0, r1 = 0;
    float top = NOTHING, sum = 0;
    for (uint first = sg*QUADS; first < quads; first += GROUPS*QUADS) {
        device const half4 * key[QUADS];
        float4 s[QUADS];
        EVERY (short i = 0; i < QUADS; ++i) {
            const uint n = min(first + i, quads - 1), g = n == count ? complete : p.groups ? list[n] : n;
            key[i] = (device const half4 *) (table[g*FOUR/BLOCK].at + p.at) + g%(BLOCK/FOUR)*FOUR*TOKEN + side;
            EVERY (short j = 0; j < FOUR; ++j) s[i][j] = dot(q0, float4(key[i][j*TOKEN])) + dot(q1, float4(key[i][j*TOKEN + 32]));
        }
        EVERY (short i = 0; i < QUADS; ++i) {
            s[i] = simd_sum(s[i]);
            if (first + i >= count) s[i] = select(float4(NOTHING), s[i], uint4(0, 1, 2, 3) < (first + i == count ? over : 0));     // tokens behind the last complete group, or none
        }
        float4 m = s[0];
        EVERY (short i = 1; i < QUADS; ++i) m = max(m, s[i]);
        const float most = max(max(m.x, m.y), max(m.z, m.w));
        if (most > top) { const float less = exp(top - most); r0 *= less; r1 *= less; sum *= less; top = most; }
        EVERY (short i = 0; i < QUADS; ++i) {
            const float4 w = exp(s[i] - top);
            sum += w.x + w.y + w.z + w.w;
            device const half4 * value = key[i] + VALUES_AT/8;
            EVERY (short j = 0; j < FOUR; ++j) { r0 += w[j]*float4(value[j*TOKEN]); r1 += w[j]*float4(value[j*TOKEN + 32]); }
        }
    }
    parts[sg][lane] = r0; parts[sg][lane + 32] = r1;
    if (lane == 0) ends[sg] = float2(top, sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 1) return;
    top = NOTHING; sum = 0;
    EVERY (short i = 0; i < GROUPS; ++i) top = max(top, ends[i].x);
    float4 v = 0;
    const ushort place = sg*32 + lane;
    EVERY (short i = 0; i < GROUPS; ++i) { const float w = exp(ends[i].x - top); sum += w*ends[i].y; v += w*parts[i][place]; }
    out[(row*QUERIES + head)*WIDE/4 + place] = v/sum/(1 + exp(-products[WIDE/4 + place]));
}
#define NAMED(NAME, KERNEL, ...) template [[host_name(NAME)]] kernel decltype(KERNEL<__VA_ARGS__>) KERNEL<__VA_ARGS__>;
NAMED("attention_query", attention_product, 2048, 8192, 2, 8) NAMED("attention_shared", attention_product, 2048, 512, 2, 8)
NAMED("attention_output", attention_product, 4096, 2048, 1, 16)
#define LOOK(GROUPS, QUADS) NAMED("attention_look_" #GROUPS "_" #QUADS, attention_look, GROUPS, QUADS)
LOOK(4, 1) LOOK(8, 1) LOOK(16, 1) LOOK(4, 2) LOOK(8, 2) LOOK(16, 2) LOOK(4, 4) LOOK(8, 4)

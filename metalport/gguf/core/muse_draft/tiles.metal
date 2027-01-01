// Muse's draft for chips with SIMD matrices: its convolutions, its attention and its inputs. The steps are in tiles.mm. The Q4_K products are those of the target's
// attention (muse/attention.metal): weights in the order q4.tiles16, text in FP16 with a factor for each row and the sum of each 256 values.
#define DT_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
constant int DT_WIDTH = 6656, DT_GROUPS = 416, DT_TAKEN = 5, DT_BLOCK = 256, DT_WINDOW = 2048, DT_HEADS = 32, DT_SHARED = 8;
constant float DT_EPS = 1e-5f, DT_BASE = 500000;
constant short dt_sets = rows > 8 ? 2 : 1;              // eight rows are the columns (or rows) of one 8 x 8 matrix
struct dt_block { device half * at; };
inline short2 dt_place(ushort l) { return short2(((l/4) & 4) + (l/2)%4, ((l/4) & 2)*2 + (l%2)*2); }      // row and first column of an 8 x 8 matrix that a thread holds

// The five inputs of the target's layers, one behind the other, in FP16 with one factor for a row. Groups: rows, 13 SIMD groups, a thread has 16 values of each input
kernel void dt_inputs(device const float4 * a0 [[buffer(1)]], device const float4 * a1 [[buffer(2)]], device const float4 * a2 [[buffer(3)]], device const float4 * a3 [[buffer(4)]], device const float4 * a4 [[buffer(5)]],
        device half4 * out [[buffer(6)]], device float * factor [[buffer(7)]], device float * sums [[buffer(8)]],
        uint row [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32];
    device const float4 * from[DT_TAKEN] = {a0, a1, a2, a3, a4};
    float4 v[DT_TAKEN][4], most = 0;
    DT_UNROLL (short k = 0; k < DT_TAKEN; ++k) DT_UNROLL (short i = 0; i < 4; ++i) { v[k][i] = from[k][row*(DT_WIDTH/4) + id*4 + i]; most = max(most, abs(v[k][i])); }
    const float mine = simd_max(max(max(most.x, most.y), max(most.z, most.w)));
    if (lane == 0) part[sg] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float top = simd_max(lane < 13 ? part[lane] : 0), f = exp2(ceil(log2(max(top, 1e-20f))));       // a power of two
    DT_UNROLL (short k = 0; k < DT_TAKEN; ++k) {
        float s = 0;
        DT_UNROLL (short i = 0; i < 4; ++i) { const half4 h = half4(v[k][i]/f); out[(row*DT_TAKEN + k)*(DT_WIDTH/4) + id*4 + i] = h; s += dot(float4(h), float4(1)); }
        const float first = simd_sum(lane < 16 ? s : 0), second = simd_sum(lane < 16 ? 0 : s);
        if (lane == 0) { sums[(row*DT_TAKEN + k)*(DT_WIDTH/256) + 2*sg] = first; sums[(row*DT_TAKEN + k)*(DT_WIDTH/256) + 2*sg + 1] = second; }
    }
    if (id == 0) factor[row] = f;
}

// out[row][output] = BF16 weights (6656 x 1664) times x. Order bf16.tiles16: a tile is 16 outputs x 256 inputs. For each 32 inputs a thread of a SIMD group has 16 weights:
// outputs fm and 8 + fm, inputs 4*fn to 4*fn + 7. Groups: outputs/16, 13 SIMD groups with two tiles each
kernel void dt_mix(device const ushort4 * w [[buffer(1)]], device const float4 * x [[buffer(2)]], device float * out [[buffer(3)]],
        uint m [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[13][16][16];
    const short2 at = dt_place(lane);
    simdgroup_float8x8 acc[2][2];
    device const float4 * text[2][2];
    DT_UNROLL (short g = 0; g < 2; ++g) if (g < dt_sets) DT_UNROLL (short e = 0; e < 2; ++e) { text[g][e] = x + min(8*g + at.y + e, rows - 1)*(DT_WIDTH/4) + sg*128 + at.x; acc[g][e] = make_filled_simdgroup_matrix<float, 8>(0.0f); }
    w += (ulong(m)*(DT_WIDTH/256) + 2*sg)*1024 + lane*4;
    for (short p = 0; p < 16; ++p) {
        simdgroup_float8x8 y[2][4];
        DT_UNROLL (short g = 0; g < 2; ++g) if (g < dt_sets) DT_UNROLL (short e = 0; e < 2; ++e) { const float4 v = text[g][e][8*p]; DT_UNROLL (short k = 0; k < 4; ++k) y[g][k].thread_elements()[e] = v[k]; }
        DT_UNROLL (short t = 0; t < 2; ++t) {
            const float4 one = as_type<float4>(uint4(w[p*128 + 2*t]) << 16), two = as_type<float4>(uint4(w[p*128 + 2*t + 1]) << 16);
            DT_UNROLL (short k = 0; k < 4; ++k) {
                simdgroup_float8x8 a; a.thread_elements()[0] = one[k]; a.thread_elements()[1] = two[k];
                DT_UNROLL (short g = 0; g < 2; ++g) if (g < dt_sets) simdgroup_multiply_accumulate(acc[g][t], a, y[g][k], acc[g][t]);
            }
        }
    }
    DT_UNROLL (short g = 0; g < 2; ++g) if (g < dt_sets) DT_UNROLL (short t = 0; t < 2; ++t) DT_UNROLL (short e = 0; e < 2; ++e) part[sg][8*g + at.y + e][t*8 + at.x] = acc[g][t].thread_elements()[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id >= 16*rows) return;
    float v = 0;
    DT_UNROLL (short s = 0; s < 13; ++s) v += part[s][id/16][id%16];
    out[id/16*(4*DT_GROUPS) + m*16 + id%16] = v;
}
// A part's first convolution, also in FP16 with a factor of 1 and the sum of each 256 values. Groups: rows, 13 SIMD groups, a thread has 16 columns, which share their factors
kernel void dt_conv(device const float4 * x [[buffer(1)]], device const float * mix [[buffer(2)]], device const float4 * base [[buffer(3)]], device float4 * out [[buffer(4)]], device half4 * out16 [[buffer(5)]], device float * factor [[buffer(6)]], device float * sums [[buffer(7)]],
        uint row [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const float here = mix[row*4*DT_GROUPS + id], past = mix[(row*4 + 1)*DT_GROUPS + id];
    float s = 0;
    DT_UNROLL (short i = 0; i < 4; ++i) {
        const uint at = id*4 + i;
        float4 v = (here + base[at])*x[row*(DT_WIDTH/4) + at];
        if (row) v += (past + base[DT_WIDTH/4 + at])*x[(row - 1)*(DT_WIDTH/4) + at];
        const half4 h = half4(v);
        out[row*(DT_WIDTH/4) + at] = v; out16[row*(DT_WIDTH/4) + at] = h;
        s += dot(float4(h), float4(1));
    }
    const float first = simd_sum(lane < 16 ? s : 0), second = simd_sum(lane < 16 ? 0 : s);
    if (lane == 0) { sums[row*(DT_WIDTH/256) + 2*sg] = first; sums[row*(DT_WIDTH/256) + 2*sg + 1] = second; }
    if (id == 0) factor[row] = 1;
}

// Queries and keys of the places normed and turned, values as they are, all in FP16 and in the order of a block: [32 heads of q, 8 of k, 8 of v][16 rows][128].
// Groups: 48 heads x rows, one SIMD group
kernel void dt_ready(constant Check & c [[buffer(0)]], device const float * q [[buffer(1)]], device const float * k [[buffer(2)]], device const float * v [[buffer(3)]], device const float2 * q_norm [[buffer(4)]], device const float2 * k_norm [[buffer(5)]], device half2 * out [[buffer(6)]], device float * sums [[buffer(7)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int head = at.x, row = at.y;
    if (head < DT_HEADS/2 && lane == 0) sums[row*(DT_HEADS/2) + head] = 0;        // dt_look adds to them
    const bool query = head < DT_HEADS, value = head >= DT_HEADS + DT_SHARED;
    device const float2 * x = (device const float2 *) (query ? q + (row*DT_HEADS + head)*128 : value ? v + (row*DT_SHARED + head - DT_HEADS - DT_SHARED)*128 : k + (row*DT_SHARED + head - DT_HEADS)*128), * norm = query ? q_norm : k_norm;
    out += (head*16 + row)*64 + lane;
    const float2 a = x[lane], b = x[32 + lane];
    const float f = 1/sqrt(simd_sum(dot(a, a) + dot(b, b))/128 + DT_EPS);
    if (value) { out[0] = half2(a); out[32] = half2(b); return; }
    const float2 u = a*f*norm[lane], w = b*f*norm[32 + lane], turn = float(c.first + row)*pow(float2(DT_BASE), -float2(2*lane, 2*lane + 1)/64), cs = cos(turn), sn = sin(turn);       // value i turns with value i + 64
    out[0] = half2(u*cs - w*sn); out[32] = half2(u*sn + w*cs);
}
// Attention of one head and eight places over the window and all places. Eight SIMD groups take the stored tokens in turns of 32. Every thread loads its own
// elements of the matrices, as half4, so matrix i has every fourth value of a head. No maximum for the softmax, as in the target: tiles.mm says why exp stays inside FP32.
// out [row][head][128] in FP16 with a factor of 1 and the sum of each 256, as the output product wants it: two heads add to each. Groups: 32 heads x sets of 8 places
inline short dt_value(short i, short j) { return i/4*32 + j*4 + i%4; }
kernel void dt_look(constant Check & c [[buffer(0)]], device const half4 * own [[buffer(1)]], device const dt_block * table [[buffer(2)]], device half4 * out [[buffer(3)]], device float * factor [[buffer(4)]], device atomic_float * sums [[buffer(5)]], constant int & layer [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 part[8][8][32];
    threadgroup float ends[8][8];
    const short2 place = dt_place(lane);
    const int head = at.x, shared = head/4, row = at.y*8 + place.x, stored = c.stored, low = max(0, int(c.first) + row - DT_WINDOW + 1), lowest = max(0, int(c.first) + int(at.y)*8 - DT_WINDOW + 1);
    simdgroup_half8x8 in[16];
    simdgroup_float8x8 res[16];
    { device const half4 * q = own + (head*16 + min(row, rows - 1))*32 + place.y;
      DT_UNROLL (short g = 0; g < 4; ++g) { const half4 one = q[g*8], two = q[g*8 + 1]; DT_UNROLL (short j = 0; j < 4; ++j) { in[g*4 + j].thread_elements()[0] = one[j]; in[g*4 + j].thread_elements()[1] = two[j]; res[g*4 + j] = make_filled_simdgroup_matrix<float, 8>(0.0f); } } }
    float sum = 0;
    // eight tokens: keys k and values v, token number `first` and on
    #define DT_EIGHT(K, V, SEEN) { \
        device const half4 * k_ = (K), * v_ = (V); \
        simdgroup_float8x8 x = make_filled_simdgroup_matrix<float, 8>(0.0f); \
        DT_UNROLL (short g = 0; g < 4; ++g) { const half4 one = k_[place.y*32 + g*8 + place.x], two = k_[(place.y + 1)*32 + g*8 + place.x]; \
            DT_UNROLL (short j = 0; j < 4; ++j) { simdgroup_half8x8 key; key.thread_elements()[0] = one[j]; key.thread_elements()[1] = two[j]; simdgroup_multiply_accumulate(x, in[g*4 + j], key, x); } } \
        DT_UNROLL (short e = 0; e < 2; ++e) { const int n = place.y + e; const float y = (SEEN) ? exp(x.thread_elements()[e]*0.08838834764831845f) : 0; x.thread_elements()[e] = y; sum += y; } \
        DT_UNROLL (short g = 0; g < 4; ++g) { const half4 one = v_[place.x*32 + g*8 + place.y], two = v_[place.x*32 + g*8 + place.y + 1]; \
            DT_UNROLL (short j = 0; j < 4; ++j) { simdgroup_half8x8 value; value.thread_elements()[0] = one[j]; value.thread_elements()[1] = two[j]; simdgroup_multiply_accumulate(res[g*4 + j], x, value, res[g*4 + j]); } } }
    for (int chunk = lowest/32 + sg; chunk*32 < stored; chunk += 8) {
        device const half4 * k = (device const half4 *) table[chunk/(DT_BLOCK/32)].at + ((layer*2*DT_SHARED + shared)*DT_BLOCK + chunk%(DT_BLOCK/32)*32)*32, * v = k + DT_SHARED*DT_BLOCK*32;
        DT_UNROLL (short b = 0; b < 4; ++b) { const int first = chunk*32 + 8*b; DT_EIGHT(k + 8*b*32, v + 8*b*32, first + n >= low && first + n < stored) }
    }
    if (sg < dt_sets) { const int first = sg*8; device const half4 * k = own + ((DT_HEADS + shared)*16 + first)*32; DT_EIGHT(k, k + DT_SHARED*16*32, first + n < rows) }
    sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 8);
    const float w = sum > 0 ? 1/sum : 0;
    DT_UNROLL (short i = 0; i < 16; ++i) DT_UNROLL (short e = 0; e < 2; ++e) ((threadgroup half *) part[sg][place.x])[dt_value(i, place.y + e)] = half(res[i].thread_elements()[e]*w);
    if (place.y == 0) ends[sg][place.x] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int mine = at.y*8 + sg;                       // from here on a SIMD group has one place
    if (mine >= rows) return;
    float4 v = 0; float all = 0;
    DT_UNROLL (short p = 0; p < 8; ++p) { const float e = ends[p][sg]; all += e; v += e*float4(part[p][sg][lane]); }
    const half4 y = half4(v/all);
    out[(mine*DT_HEADS + head)*32 + lane] = y;
    const float s = simd_sum(dot(float4(y), float4(1)));
    if (lane == 0) { atomic_fetch_add_explicit(sums + mine*(DT_HEADS/2) + head/2, s, memory_order_relaxed); if (head == 0) factor[mine] = 1; }
}

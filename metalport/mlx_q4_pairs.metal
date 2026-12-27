// Each SIMD group computes four output channels for up to two assignments.
// Each lane visits 16 adjacent features, in four groups of four. Preserve
// both the FP32 reduction order and the BF16 rounding between projections.
const uint lane = thread_position_in_grid.x % 32;
const uint group = thread_position_in_grid.x / 32;
const uint first = (group % (H/4)) * 4;
const uint mark = starts[group / (H/4)];
if (!mark) return;
const uint base = mark - 1;
const uint expert = ids[base];
const uint extra = uint(mark < uint(ids_shape[0]) && ids[mark] == expert);
float sums[2][4] = {};
for (uint j = lane*16; j < K; j += 512) {
    float4 activation[2][4];
    float dc[2] = {};
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const uint slot = base + i*extra;
        const uint offset = (DOWN ? slot : order[slot]/TOP)*K + j;
        dc[i] = row_sums[offset/16];
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const uint at = offset + k*4;
            const float4 x = float4(inp[at], inp[at+1], inp[at+2], inp[at+3]);
            // Compensate for the position of each nibble once per input.
            activation[i][k] = x * float4(1.0f, 1.0f/16, 1.0f/256, 1.0f/4096);
        }
    }
    #pragma unroll
    for (uint h = 0; h < 4; ++h) {
        const uint row = expert*H + first + h;
        const uint off = row*(K/64) + j/64;
        const uint word = row*(K/8) + j/8;
        const float s = float(sc[off]);
        const float b = float(bi[off]);
        const ushort4 w = as_type<ushort4>(uint2(wt[word], wt[word+1]));
        float partial[2] = {};
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const float4 q = float4(uint4(w[k]) & uint4(15, 240, 3840, 61440));
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                const float4 p = activation[i][k]*q;
                partial[i] += ((p.x+p.y)+p.z)+p.w;
            }
        }
        #pragma unroll
        for (uint i = 0; i < 2; ++i) sums[i][h] += s*partial[i] + b*dc[i];
    }
}
#pragma unroll
for (uint h = 0; h < 4; ++h) {
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const float val = simd_sum(sums[i][h]);
        if (lane == 0 && i <= extra) {
            const uint dest = DOWN ? order[base+i] : base+i;
            out[dest*H + first+h] = bfloat(val);
        }
    }
}

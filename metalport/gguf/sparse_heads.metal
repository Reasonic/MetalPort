// One sparse mask row, Q heads, one 32-lane SIMD group per 32 selected keys.
// Keep queries and running sums private until the existing cross-group merge.
half4 query[Q][2];
float4 result[Q][2];
FOR_UNROLL (short h = 0; h < Q; ++h) {
    device const float4 * src = (device const float4 *)(q + h*args.nb02);
    FOR_UNROLL (short j = 0; j < 2; ++j) {
        query[h][j] = half4(src[tiisg + j*32]);
        result[h][j] = float4(0);
    }
}
for (int block = sgitg*32; block < args.ne11; block += NSG*32) {
    const int row = pidx[block + tiisg];
    const float bias = row < 0 ? -MAXHALF : float(pm_base[row]);
    if (simd_max(bias) <= -MAXHALF) continue;

    float score[Q] = {};
    FOR_UNROLL (short col = 0; col < 32; ++col) {
        const int key = simd_shuffle(row, col);
        if (key >= 0) {
            device const half4 * src = (device const half4 *)(k + key*args.nb11) + tiisg;
            const float4 a = float4(src[0]);
            const float4 b = float4(src[32]);
            FOR_UNROLL (short h = 0; h < Q; ++h) {
                const float sum = simd_sum(dot(a, float4(query[h][0])) +
                                           dot(b, float4(query[h][1])));
                if (col == tiisg) score[h] = sum;
            }
        }
    }

    float prob[Q];
    FOR_UNROLL (short h = 0; h < Q; ++h) {
        const float x = fma(score[h], args.scale, bias);
        const float prev = M[h];
        M[h] = simd_max(max(prev, x));
        const float scale = exp(prev - M[h]);
        prob[h] = exp(x - M[h]);
        S[h] = S[h]*scale + simd_sum(prob[h]);
        // Round the rescale before adding the next block, like the shared-memory path.
        FOR_UNROLL (short j = 0; j < 2; ++j) {
            result[h][j] = fma(result[h][j], float4(scale), float4(0));
        }
    }

    float4 values[Q][2] = {};
    FOR_UNROLL (short col = 0; col < 32; ++col) {
        const int key = simd_shuffle(row, col);
        if (key >= 0) {
            device const half4 * src = (device const half4 *)(v + key*args.nb21) + tiisg;
            const float4 a = float4(src[0]);
            const float4 b = float4(src[32]);
            FOR_UNROLL (short h = 0; h < Q; ++h) {
                const float w = simd_shuffle(prob[h], col);
                values[h][0] += a*w;
                values[h][1] += b*w;
            }
        }
    }
    FOR_UNROLL (short h = 0; h < Q; ++h) {
        FOR_UNROLL (short j = 0; j < 2; ++j) result[h][j] += values[h][j];
    }
}
FOR_UNROLL (short h = 0; h < Q; ++h) {
    FOR_UNROLL (short j = 0; j < 2; ++j) so4[h*DV4 + j*32] = result[h][j];
}

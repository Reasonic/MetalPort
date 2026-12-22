// One SIMD group handles four independent state rows for the same head.
// Keep each dot product in the original lane order. Packed loads allow views
// with a four-byte offset. The cache copy can be fused into the final store.
if (S_v == 128 && G == 1 && K == 1 && !FC_gated_delta_net_rep && args.ne22 >= 32) {
    constexpr int rows = 4;
    const uint row = (tgpig.x*NSG + ty)*rows;
    const uint state = ((i23*args.ne21 + i21)*S_v + row)*S_v + tx*NSG;
    const uint base = i23*args.ne22*args.ne21 + i21;
    const float scale = 1.0f / sqrt((float)S_v);
    device const float * query = (device const float *)(q + i23*args.nb03 + (i21%args.ne01)*args.nb01) + tx*NSG;
    device const float * key = (device const float *)(k + i23*args.nb13 + (i21%args.ne11)*args.nb11) + tx*NSG;
    device const float * val = (device const float *)(v + i23*args.nb23 + i21*args.nb21) + row;
    device float * y = (device float *)dst + base*S_v + row;
    float4 acc[rows];
    FOR_UNROLL (short r = 0; r < rows; ++r) {
        acc[r] = *(device const packed_float4 *)((device const float *)s + state + r*S_v);
    }
    for (int t = 0; t < args.ne22; ++t) {
        const uint p = base + t*args.ne21;
        const float decay = exp(((device const float *)g)[p]);
        const float beta = ((device const float *)b)[p];
        const float4 kt = *(device const packed_float4 *)(key + t*args.ns12);
        const float4 qt = *(device const packed_float4 *)(query + t*args.ns02);
        FOR_UNROLL (short r = 0; r < rows; ++r) {
            acc[r] *= decay;
            float proj = 0;
            FOR_UNROLL (short j = 0; j < 4; ++j) proj += acc[r][j]*kt[j];
            const float residual = (val[t*args.ns22 + r] - simd_sum(proj))*beta;
            acc[r] += kt*residual;
            float score = 0;
            FOR_UNROLL (short j = 0; j < 4; ++j) score += acc[r][j]*qt[j];
            score = simd_sum(score);
            if (tx == 0) y[t*args.ne21*S_v + r] = score*scale;
        }
    }
    device float * final_state = args.nb_out > 0 ? (device float *)dst_fuse :
            (device float *)dst + args.ne22*args.ne21*S_v*args.ne23;
    FOR_UNROLL (short r = 0; r < rows; ++r) {
        *(device packed_float4 *)(final_state + state + r*S_v) = acc[r];
    }
    return;
}

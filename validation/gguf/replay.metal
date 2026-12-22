// Reconstruct accepted history before the new microbatch. A sequence may
// have accepted fewer draft rows than its neighbors. Keep all four row
// accumulators live, with the same lane reduction order as ordinary prefill.
if (FC_gated_delta_net_rep) {
    const int pending = ((device const int *)n_rep)[i23];
    const device char * keys = pk + i23*args.nb63 + (i21%args.ne11)*args.nb61;
    const device char * values = pv + i23*args.nb73 + i21*args.nb71;
    const device char * gates = pgb + i23*args.nb83 + i21*args.nb81;
    for (int i = 0; i < pending; ++i) {
        const float gain = exp(*(device const float *)(gates + i*args.nb82));
        const float step = *(device const float *)(gates + (i + args.n_pend)*args.nb82);
        const float4 key4 = *(device const packed_float4 *)(keys + i*args.nb62 + tx*NSG*sizeof(float));
        const float4 value4 = *(device const packed_float4 *)(values + i*args.nb72 + row*sizeof(float));
        FOR_UNROLL (short r = 0; r < rows; ++r) {
            acc[r] *= gain;
            float dot_k = 0;
            FOR_UNROLL (short j = 0; j < 4; ++j) dot_k += acc[r][j]*key4[j];
            acc[r] += key4*((value4[r] - simd_sum(dot_k))*step);
        }
    }
    if (args.keep) {
        FOR_UNROLL (short r = 0; r < rows; ++r) {
            *(device packed_float4 *)(final_state + state + r*S_v) = acc[r];
        }
    }
}

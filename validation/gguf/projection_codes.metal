// Keep signed integer codes in 64-wide panels. Each 32 values share two
// FP32 coefficients stored separately to preserve aligned char4 reads.
kernel void kernel_mp_expand5(constant int4 & s, device const block_q5_K * w,
                              device char4 * out, uint i [[thread_position_in_grid]]) {
    if (i >= uint(s.x*s.y/16)) return;
    const device block_q5_K * p = w + i/16;
    const int group = (i/2)%8, offset = 16*(i%2);
    const uint row = i/(s.x/16), segment = i%(s.x/16);
    const uint dest = (segment/4*s.y+row)*4 + segment%4;
    if (!(i&1)) {
        const uchar2 f = get_scale_min_k4_just2(group & ~1, group & 1, p->scales);
        ((device float2 *)(out+s.x*s.y/4))[dest/2] = float2(float(p->d)*f.x, float(p->dmin)*f.y);
    }
    const device uint * low = (const device uint *)(p->qs + (group/2)*32 + offset);
    const device uint * high = (const device uint *)(p->qh + offset);
    FOR_UNROLL (short v=0; v<4; ++v) {
        const uint lo = (low[v] >> (4*(group&1))) & 0x0f0f0f0fu;
        const uint hi = (high[v] >> group) & 0x01010101u;
        out[dest*4+v] = as_type<char4>(lo | (hi << 4));
    }
}

kernel void kernel_mp_expand8(constant int4 & s, device const block_q8_0 * w,
                              device char4 * out, uint i [[thread_position_in_grid]]) {
    if (i >= uint(s.x*s.y/16)) return;
    const uint row=i/(s.x/16), segment=i%(s.x/16);
    const uint dest=(segment/4*s.y+row)*4+segment%4;
    if (!(i&1)) ((device float2 *)(out+s.x*s.y/4))[dest/2] = float2(w[i/2].d,0.f);
    FOR_UNROLL (short v=0; v<4; ++v)
        out[dest*4+v] = char4(((device const packed_char4 *) w[i/2].qs)[(i%2)*4+v]);
}

kernel void kernel_mp_staged(constant int4 & s, device char4 * w, device float * x,
                             device float * y, uint3 g [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_threadgroup]]) {
    constexpr int rows=@ROWS@, cols=@COLS@, threads=@GROUPS@*32;
    const int k=s.x, m=s.y, n=s.z;
    int row=g.x*rows, col=g.y*cols;
    threadgroup half tile[rows*64];
    auto a=tensor(tile,dextents<int,2>(64,rows));
    auto b=tensor(x+ulong(col)*k,dextents<int,2>(k,min(cols,n-col)));
    auto c=tensor(y+ulong(col)*m+row,dextents<int,2>(min(rows,m-row),min(cols,n-col)),array<int,2>({1,m}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(cols,rows,static_cast<int>(dynamic_extent),false,true,true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<@GROUPS@>> mm;
    auto acc=mm.get_destination_cooperative_tensor<decltype(b),decltype(a),float>();
    for (int j=0; j<k; j+=64) {
        half4x4 values[rows*4/threads];
        FOR_UNROLL (int p=0; p<rows*4; p+=threads) {
            const int r = min((lane+p)/4,m-row-1);
            const int segment = (j/64*m+row+r)*4+lane%4;
            const float2 factors = ((device float2 *)(w+k*m/4))[segment/2];
            FOR_UNROLL (int v=0; v<4; ++v)
                values[p/threads][v] = half4(float4(w[segment*4+v])*factors.x - factors.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (int p=0; p<rows*4; p+=threads)
            *(threadgroup half4x4 *)(tile+16*(lane+p)) = values[p/threads];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto xb=tensor(x+ulong(col)*k+j,dextents<int,2>(64,min(cols,n-col)),array<int,2>({1,k}));
        mm.run(xb,a,acc);
    }
    acc.store(c);
}

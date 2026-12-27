// Rebuild exactly the half tiles used by the existing tensor path.
// Each lane owns 16 adjacent weights. All consumers share this expansion.
kernel void kernel_mp_expand5(constant int4 & s, device const block_q5_K * w,
                              device half4x4 * out, uint i [[thread_position_in_grid]]) {
    if (i >= uint(s.x*s.y/16)) return;
    const device block_q5_K * p = w + i/16;
    const int group = (i/2)%8, offset = 16*(i%2);
    const uchar2 f = get_scale_min_k4_just2(group & ~1, group & 1, p->scales);
    const float gain = float(p->d)*f.x, bias = float(p->dmin)*f.y;
    const device uint * low = (const device uint *)(p->qs + (group/2)*32 + offset);
    const device uint * high = (const device uint *)(p->qh + offset);
    half4x4 a;
    FOR_UNROLL (short v=0; v<4; ++v) {
        const uint lo = (low[v] >> (4*(group&1))) & 0x0f0f0f0fu;
        const uint hi = (high[v] >> group) & 0x01010101u;
        a[v] = half4(gain*float4(as_type<uchar4>(lo | (hi << 4))) - bias);
    }
    const uint row = i / (s.x/16), segment = i % (s.x/16);
    out[@SLAB@ ? (segment/4*s.y + row)*4 + segment%4 : i] = a;
}

kernel void kernel_mp_expand8(constant int4 & s, device const block_q8_0 * w,
                              device half4x4 * out, uint i [[thread_position_in_grid]]) {
    if (i >= uint(s.x*s.y/16)) return;
    half4x4 a;
    dequantize_q8_0(w+i/2, short(i%2), a);
    const uint row = i / (s.x/16), segment = i % (s.x/16);
    out[@SLAB@ ? (segment/4*s.y + row)*4 + segment%4 : i] = a;
}

kernel void kernel_mp_staged(constant int4 & s, device half * w, device float * x,
                             device float * y, uint3 g [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_threadgroup]]) {
    constexpr int rows=@ROWS@, cols=@COLS@;
    const int k=s.x, m=s.y, n=s.z;
    int row=g.x*rows, col=g.y*cols;
    if (@BAND@) {
        const int mt=(m+rows-1)/rows, nt=(n+cols-1)/cols;
        const int span=min(4,nt-int(g.y/4)*4);
        const int slot=(g.y%4)*mt+g.x;
        row=(slot/span)*rows;
        col=(g.y/4*4 + slot%span)*cols;
    }
    auto a=tensor(w+ulong(row)*k,dextents<int,2>(k,min(rows,m-row)));
    auto b=tensor(x+ulong(col)*k,dextents<int,2>(k,min(cols,n-col)));
    auto c=tensor(y+ulong(col)*m+row,dextents<int,2>(min(rows,m-row),min(cols,n-col)),array<int,2>({1,m}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(cols,rows,static_cast<int>(dynamic_extent),false,true,true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<@GROUPS@>> mm;
    auto acc=mm.get_destination_cooperative_tensor<decltype(b),decltype(a),float>();
    threadgroup half tile[@LOCAL@ ? rows*64 : 1];
    if (@LOCAL@) {
        for (int j=0; j<k; j+=64) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (int p=0; p<rows*4; p+=32*@GROUPS@) {
                const int r = min((lane+p)/4,m-row-1);
                *(threadgroup half4x4 *)(tile+16*(lane+p)) =
                    *(device half4x4 *)(w+ulong(j)*m+(row+r)*64+16*(lane%4));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto wa=tensor(tile,dextents<int,2>(64,rows));
            auto xb=tensor(x+ulong(col)*k+j,dextents<int,2>(64,min(cols,n-col)),array<int,2>({1,k}));
            mm.run(xb,wa,acc);
        }
    } else if (@SLAB@) {
        for (int j=0; j<k; j+=64) {
            auto wa=tensor(w+ulong(j)*m+row*64,dextents<int,2>(64,min(rows,m-row)));
            auto xb=tensor(x+ulong(col)*k+j,dextents<int,2>(64,min(cols,n-col)),array<int,2>({1,k}));
            mm.run(xb,wa,acc);
        }
    } else {
        mm.run(b,a,acc);
    }
    acc.store(c);
}

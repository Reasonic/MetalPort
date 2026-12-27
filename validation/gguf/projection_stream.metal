// Unpack compressed blocks into on-chip panels, including incomplete edges.
// Every lane handles one 16-element segment per strip of 32 features.
kernel void kernel_mp_stream8(constant int4 & s, device const block_q8_0 * w,
                               device float * x, device float * y,
                               uint2 g [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_threadgroup]]) {
    constexpr int rows=@ROWS@, cols=@COLS@, depth=@DEPTH@;
    const int k=s.x, m=s.y, n=s.z;
    const int row=g.x*rows, col=g.y*cols;
    const int r=min(row+int(lane/2),m-1);
    const device block_q8_0 * src=w+ulong(r)*(k/32);
    threadgroup half tile[rows*depth*@COPIES@];
    auto a=tensor(tile,dextents<int,2>(depth,rows));
    auto b=tensor(x+ulong(col)*k,dextents<int,2>(k,min(cols,n-col)));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(cols,rows,static_cast<int>(dynamic_extent),false,true,true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<@GROUPS@>> mm;
    auto acc=mm.get_destination_cooperative_tensor<decltype(b),decltype(a),float>();
    for (int j=0; j<k; j+=depth) {
        half4x4 blocks[depth/32];
        FOR_UNROLL (short i=0; i<depth/32; ++i)
            dequantize_q8_0(src+j/32+i,short(lane%2),blocks[i]);
        if (@COPIES@==1) threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half * bank=tile+((j/depth)%@COPIES@)*rows*depth;
        FOR_UNROLL (short i=0; i<depth/32; ++i)
            *(threadgroup half4x4 *)(bank+lane/2*depth+lane%2*16+i*32)=blocks[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto wa=tensor(bank,dextents<int,2>(depth,rows));
        auto xb=tensor(x+ulong(col)*k+j,dextents<int,2>(depth,min(cols,n-col)),array<int,2>({1,k}));
        mm.run(xb,wa,acc);
    }
    auto c=tensor(y+ulong(col)*m+row,dextents<int,2>(min(rows,m-row),min(cols,n-col)),array<int,2>({1,m}));
    acc.store(c);
}

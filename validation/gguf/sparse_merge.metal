// Half of the SIMD groups publish their partials. The other half merge
// them into registers in the same binary tree as the four-head path.
// Only the sending groups need space, even when all eight heads are live.
threadgroup float * stats = (threadgroup float *)shmem_f16;
threadgroup float4 * parts = (threadgroup float4 *)(stats + Q*NSG);
for (short r = NSG/2; r > 0; r >>= 1) {
    if (sgitg >= r && sgitg < 2*r) {
        FOR_UNROLL (short h = 0; h < Q; ++h) {
            const int slot = (sgitg - r)*Q + h;
            if (tiisg == 0) {
                stats[2*slot] = M[h];
                stats[2*slot + 1] = S[h];
            }
            FOR_UNROLL (short j = 0; j < 2; ++j) {
                parts[slot*64 + j*32 + tiisg] = result[h][j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg < r) {
        FOR_UNROLL (short h = 0; h < Q; ++h) {
            const int slot = sgitg*Q + h;
            const float other = stats[2*slot];
            const float next = max(M[h], other);
            const float a = exp(M[h] - next);
            const float b = exp(other - next);
            S[h] = S[h]*a + stats[2*slot + 1]*b;
            M[h] = next;
            FOR_UNROLL (short j = 0; j < 2; ++j) {
                result[h][j] = result[h][j]*a + parts[slot*64 + j*32 + tiisg]*b;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (sgitg == 0) {
    FOR_UNROLL (short h = 0; h < Q; ++h) {
        const int64_t row = (int64_t(iq3)*args.ne2 + iq1)*args.ne1 + iq2 + h;
        const float scale = S[h] == 0.0f ? 0.0f : 1.0f/S[h];
        FOR_UNROLL (short j = 0; j < 2; ++j) {
            ((device float4 *)dst)[row*64 + j*32 + tiisg] = result[h][j]*scale;
        }
    }
}
return;

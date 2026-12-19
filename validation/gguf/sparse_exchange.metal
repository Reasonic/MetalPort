// Reuse the same slots for each four-head slice. Each receiving group
// consumes its partner before any sender can overwrite the scratch.
constexpr short slice = 4;
threadgroup float * stats = (threadgroup float *)shmem_f16;
threadgroup float4 * parts = (threadgroup float4 *)(stats + slice*NSG);
for (short r = NSG/2; r > 0; r >>= 1) {
    FOR_UNROLL (short offset = 0; offset < Q; offset += slice) {
        if (sgitg >= r && sgitg < 2*r) {
            FOR_UNROLL (short u = 0; u < slice; ++u) {
                const int h = offset + u;
                const int slot = (sgitg - r)*slice + u;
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
            FOR_UNROLL (short u = 0; u < slice; ++u) {
                const int h = offset + u;
                const int slot = sgitg*slice + u;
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
}

// The plain product of any matrix in the file's order. Every model can use it.
#include "unpack.metalh"

// out[row][output] of a matrix, up to 16 rows. Groups: outputs. A weight is unpacked once for all rows
struct Product { uint inputs, from, to; };          // from, to: distance of two rows in x and out
template<class T> kernel void plain_product(device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]], constant Product & p [[buffer(30)]],
        uint at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    w += at*T::bytes(p.inputs);
    float sum[16] = {};
    for (uint n = lane; n < p.inputs/32; n += 32) {
        float v[32];
        T::get(w, n, v);
        for (int r = 0; r < rows; ++r) { float s = 0; for (short i = 0; i < 32; ++i) s += v[i]*x[r*p.from + n*32 + i]; sum[r] += s; }
    }
    for (int r = 0; r < rows; ++r) { const float s = simd_sum(sum[r]); if (lane == 0) out[r*p.to + at] = s; }
}
typedef decltype(plain_product<F32>) plain_product_t;
template [[host_name("plain_product_Q8_0")]] kernel plain_product_t plain_product<Q8_0>;
template [[host_name("plain_product_Q6_K")]] kernel plain_product_t plain_product<Q6_K>;
template [[host_name("plain_product_Q5_K")]] kernel plain_product_t plain_product<Q5_K>;
template [[host_name("plain_product_Q4_K")]] kernel plain_product_t plain_product<Q4_K>;
template [[host_name("plain_product_BF16")]] kernel plain_product_t plain_product<BF16>;
template [[host_name("plain_product_F32")]] kernel plain_product_t plain_product<F32>;

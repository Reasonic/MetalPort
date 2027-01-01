// The plain product of any matrix in the file's order. Every model can use it.
#include "unpack.metalh"

// out[row][output] of a matrix. Groups: outputs x rows. Unpacking a weight once for all rows was slower, not faster
struct Product { uint inputs, from, to; };          // from, to: distance of two rows in x and out
template<class T> kernel void plain_product(device const uchar * w [[buffer(1)]], device const float * x [[buffer(2)]], device float * out [[buffer(3)]], constant Product & p [[buffer(30)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const float v = product<T>(w + at.x*T::bytes(p.inputs), x + at.y*p.from, p.inputs, lane);
    if (lane == 0) out[at.y*p.to + at.x] = v;
}
typedef decltype(plain_product<F32>) plain_product_t;
template [[host_name("plain_product_Q8_0")]] kernel plain_product_t plain_product<Q8_0>;
template [[host_name("plain_product_Q6_K")]] kernel plain_product_t plain_product<Q6_K>;
template [[host_name("plain_product_Q5_K")]] kernel plain_product_t plain_product<Q5_K>;
template [[host_name("plain_product_Q4_K")]] kernel plain_product_t plain_product<Q4_K>;
template [[host_name("plain_product_BF16")]] kernel plain_product_t plain_product<BF16>;
template [[host_name("plain_product_F32")]] kernel plain_product_t plain_product<F32>;

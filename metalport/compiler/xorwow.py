"""XORWOW using the seed mapping and uniform conversion of cuRAND 10.3.

Only the initial subsequence is implemented. Clang must eliminate the
unsupported call, including when offsets are not known at compile time.
"""

CUDA = """
struct curandState { unsigned a,b,c,d,e,w; };
extern "C" __device__ void mp_unsupported_skipahead();
__device__ __forceinline__ void curand_init(unsigned long long seed,
        unsigned long long sequence,unsigned long long offset,curandState *s) {
    if (sequence || offset) mp_unsupported_skipahead();
    unsigned lo = (unsigned(seed)^0xaad26b49u)*1099087573u;
    unsigned hi = (unsigned(seed>>32)^0xf7dcefddu)*2591861531u;
    *s = {lo+123456789u,lo^362436069u,hi+521288629u,hi^88675123u,
          lo+5783321u,lo+hi+6615241u};
}
__device__ __forceinline__ float curand_uniform(curandState *s) {
    unsigned mix = s->a ^ (s->a>>2);
    unsigned next = s->e ^ (s->e<<4) ^ mix ^ (mix<<1);
    *s = {s->b,s->c,s->d,s->e,next,s->w+362437u};
    return (float(next+s->w)+0.5f)*0x1p-32f;
}
"""

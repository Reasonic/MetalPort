"""Generate a shared dot product for score programs with hard decision boundaries."""

# Bias gradients can jump to zero when rounding flips a clamp predicate.
# Evaluate the score in the same order in forward and backward. Round
# once after scale and bias so cancellation doesn't drop a small term.
SOURCE = """
#define MP_STABLE_EDGE 1
#pragma METAL fp contract(off)
inline float2 mp_add_score(float2 a,float b) {
    float sum=a.x+b, v=sum-a.x;
    return float2(sum,a.y+((a.x-(sum-v))+(b-v)));
}
template<typename X>
inline float mp_dot_score(device const X *q, device const X *k, uint width,
                          uint stride, uint lane, float scale, float bias) {
    float2 s=0.f;
    for (uint j=lane;j<width;j+=32) {
        float x=float(q[j]), y=float(k[j*stride]), term=x*y;
        s=mp_add_score(s,term);
        s.y+=fma(x,y,-term);
    }
    for (ushort step=16;step;step>>=1) {
        float2 other=simd_shuffle_xor(s,step);
        s=mp_add_score(s,other.x);
        s.y+=other.y;
    }
    float scaled=s.x*scale;
    float2 result=mp_add_score(float2(scaled,fma(s.x,scale,-scaled)+s.y*scale),bias);
    return result.x+result.y;
}
"""

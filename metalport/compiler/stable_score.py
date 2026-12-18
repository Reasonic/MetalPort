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


_TRIG = """
// Improve rounding near extrema, where a single ulp can change which
// keys share the gradient of a row maximum. Reduce x by the nearest
// multiple of pi/2. Use an FMA for the final rounding of cos(residual).
inline float mp_trig(float x, bool sine) {
    if (abs(x) <= 8192.f) {
        float q=rint(x * 0.63661977236758134f);
        int quadrant=int(q) & 3;
        if ((quadrant & 1) == int(sine)) {
            float r=fma(q, -1.5707963705062866f, x);
            r=fma(q, 4.371138828673793e-8f, r);
            if (abs(r) <= 0.125f) {
                float z=r*r;
                float t=fma(z, -1.f/720.f, 1.f/24.f);
                float v=fma(z, fma(z,t,-0.5f), 1.f);
                return (quadrant & 2) ? -v : v;
            }
        }
    }
    return sine ? precise::sin(x) : precise::cos(x);
}
inline float mp_sin(float x){ return mp_trig(x,true); }
inline float mp_cos(float x){ return mp_trig(x,false); }
"""


def stable_trig(modifier, dual):
    """Keep the same score and reduction order in forward and backward."""

    def lower(program):
        return program.replace("precise::sin(", "mp_sin(").replace(
            "precise::cos(", "mp_cos("
        )

    prefix = "" if "#define MP_STABLE_EDGE" in modifier else SOURCE
    return prefix + _TRIG + lower(modifier), lower(dual)

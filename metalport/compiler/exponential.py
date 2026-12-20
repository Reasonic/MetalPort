"""Compensated single-precision base-2 exponential for NVVM ex2.approx.ftz."""

# The input is rounded to a multiple of one, leaving |r| <= 0.5.
# Use ln(2)^j / j! for j=11..1, splitting the low-order coefficients
# into the nearest float plus their residual. Recover each rounding
# error with FMA. The leading term and its sum are within a factor of
# two, so their difference in each residual is exact (Sterbenz).
SOURCE = r"""
inline float2 mp_exp_step(float r, float2 h, float hi, float lo) {
    float t = fma(r, h.x, hi);
    float e = fma(r, h.x, hi - t);
    return float2(t, fma(r, h.y, lo + e));
}
inline float mp_ex2_ftz(float x) {
    if (isnan(x)) return x;
    if (x < -126.f) return 0.f;
    if (x >= 128.f) return INFINITY;
    float k = rint(x);
    float r = x - k;
    float a = fma(r, 0x1.e8cac8p-32f, 0x1.e4cf52p-28f);
    a = fma(r, a, 0x1.b5253ep-24f);
    a = fma(r, a, 0x1.62c022p-20f);
    a = fma(r, a, 0x1.ffcbfcp-17f);
    a = fma(r, a, 0x1.430912p-13f);
    float2 h = mp_exp_step(r, float2(a, 0.f), 0x1.5d87fep-10f, 0x1.e299ccp-36f);
    h = mp_exp_step(r, h, 0x1.3b2ab6p-7f, 0x1.f749ceep-32f);
    h = mp_exp_step(r, h, 0x1.c6b08ep-5f, -0x1.1f6be8p-30f);
    h = mp_exp_step(r, h, 0x1.ebfbep-3f, -0x1.f4e9c8p-33f);
    h = mp_exp_step(r, h, 0x1.62e43p-1f, -0x1.05c611p-29f);
    float y = fma(r, h.x, 1.f);
    float e = fma(r, h.y, fma(r, h.x, 1.f - y));
    return as_type<float>(as_type<uint>(y + e) + (uint(int(k)) << 23));
}
"""

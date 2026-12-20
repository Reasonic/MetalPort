"""Elementwise score rules shared by forward, JVP and mixed second derivatives.

The scalar score compiler only substitutes validated, typed Metal temporaries.
The three columns are f(x), f'(x) and f''(x), with y denoting f(x).
"""

import torch

# Keep each operator and its two derivatives in one place. A score function
# must be used within its real domain. frac follows PyTorch at integer inputs.
RULES = {
    torch.erf: (
        "mp_erf({x}, false)",
        "1.1283791671f*precise::exp(-{x}*{x})",
        "-2.2567583342f*{x}*precise::exp(-{x}*{x})",
    ),
    torch.erfc: (
        "mp_erf({x}, true)",
        "-1.1283791671f*precise::exp(-{x}*{x})",
        "2.2567583342f*{x}*precise::exp(-{x}*{x})",
    ),
    torch.rad2deg: ("{x}*57.29577951308232f", "57.29577951308232f", "0.f"),
    torch.deg2rad: ("{x}*0.017453292519943295f", "0.017453292519943295f", "0.f"),
    torch.frac: ("{x}-trunc({x})", "1.f", "0.f"),
    torch.neg: ("-{x}", "-1.f", "0.f"),
    torch.logit: (
        "precise::log({x}/(1.f-{x}))",
        "1.f/({x}*(1.f-{x}))",
        "(2.f*{x}-1.f)/({x}*{x}*(1.f-{x})*(1.f-{x}))",
    ),
    torch.tan: ("precise::tan({x})", "1.f+{y}*{y}", "2.f*{y}*(1.f+{y}*{y})"),
    torch.cosh: ("precise::cosh({x})", "precise::sinh({x})", "{y}"),
    torch.sinh: ("precise::sinh({x})", "precise::cosh({x})", "{y}"),
    torch.atanh: (
        "precise::atanh({x})",
        "1.f/(1.f-{x}*{x})",
        "2.f*{x}/((1.f-{x}*{x})*(1.f-{x}*{x}))",
    ),
    torch.acosh: (
        "precise::acosh({x})",
        "precise::rsqrt(({x}-1.f)*({x}+1.f))",
        "-{x}*precise::rsqrt(({x}-1.f)*({x}+1.f))/(({x}-1.f)*({x}+1.f))",
    ),
    torch.acos: (
        "precise::acos({x})",
        "-precise::rsqrt(1.f-{x}*{x})",
        "-{x}*precise::rsqrt(1.f-{x}*{x})/(1.f-{x}*{x})",
    ),
    torch.asin: (
        "precise::asin({x})",
        "precise::rsqrt(1.f-{x}*{x})",
        "{x}*precise::rsqrt(1.f-{x}*{x})/(1.f-{x}*{x})",
    ),
}


# Metal has no scalar erf. Interpolate at the zeros of T8 on [0,1] for
# erf(sqrt(t))/sqrt(t) and T11 on [0,1/2] for exp(a*a)*erfc(a)/t,
# a=1/t-1. Evaluate the small complement directly for positive tails.
_ERF_HEAD = """
inline float mp_erf(float x, bool complement) {
    float a = abs(x);
"""
_ERF_BODY = """    if (a <= 1.f) {
        float t = x*x;
        float p = -9.667045003e-6f;
        p = fma(p,t, 0.000112659592f);
        p = fma(p,t,-0.000848408043f);
        p = fma(p,t, 0.00522103181f);
        p = fma(p,t,-0.0268654307f);
        p = fma(p,t, 0.112837825f);
        p = fma(p,t,-0.376126385f);
        p = fma(p,t, 1.128379167f);
        return complement ? fma(-x,p,1.f) : x*p;
    }
    float t = 1.f/(1.f+a);
    float p = -6.180383119f;
    p = fma(p,t, 14.52645272f);
    p = fma(p,t,-11.63535636f);
    p = fma(p,t, 1.493118982f);
    p = fma(p,t, 2.51802587f);
    p = fma(p,t,-0.381805068f);
    p = fma(p,t,-0.673289232f);
    p = fma(p,t,-0.284341292f);
    p = fma(p,t, 0.282171733f);
    p = fma(p,t, 0.56418859f);
    p = fma(p,t, 0.564189586f);
    float tail = t*p*precise::exp(-a*a);
    if (complement) return x < 0.f ? 2.f-tail : tail;
    return copysign(1.f-tail,x);
}
"""


_ERF = _ERF_HEAD + _ERF_BODY

# Abramowitz & Stegun 7.1.26, with the rounding order used by PyTorch's
# vectorized ARM FP32 erf. A single ulp can split or create an amax tie,
# changing which keys receive the peak derivative. Keep the accurate central
# series near zero (cancellation) and always compute erfc independently.
_ARM_TAIL = """
    if (!complement && a >= 1.f) {
        float t = 1.f / fma(0.3275911f, a, 1.f);
        float r = fma(1.061405429f, t, -1.453152027f);
        r = fma(r, t, 1.421413741f);
        r = fma(r, t, -0.284496736f);
        r = fma(r, t, 0.254829592f);
        return copysign(fma(-t * precise::exp(-a*a), r, 1.f), x);
    }
"""


def helpers(lines, *, erf_mode="precise"):
    if not any("mp_erf(" in line for line in lines):
        return []
    if erf_mode == "torch_arm":
        return [_ERF_HEAD + _ARM_TAIL + _ERF_BODY]
    return [_ERF]

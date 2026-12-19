"""Elementwise score rules shared by forward, JVP and mixed second derivatives.

The scalar score compiler only substitutes validated, typed Metal temporaries.
The three columns are f(x), f'(x) and f''(x), with y denoting f(x).
"""

import torch

# Keep each operator and its two derivatives in one place. A score function
# must be used within its real domain. frac follows PyTorch at integer inputs.
RULES = {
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

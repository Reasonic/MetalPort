"""Scalar Metal expressions shared by CUDA and attention lowering."""


def expm1(x):
    # Avoid cancellation around zero. Degree seven is within one FP32
    # ulp from truncation alone throughout [-1/4, 1/4].
    poly = "0.00019841269841f"
    for term in (
        "0.0013888888889f",
        "0.0083333333333f",
        "0.041666666667f",
        "0.16666666667f",
        "0.5f",
        "1.f",
    ):
        poly = f"fma(({x}),{poly},{term})"
    return f"(abs({x})<=0.25f ? ({x})*{poly} : precise::exp({x})-1.f)"

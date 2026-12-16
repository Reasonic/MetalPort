"""Bounded mixed precision for FP32 expressions widened by C++ literals.

A high/low pair carries extra precision through straight-line arithmetic.
This has FP32 exponent range. No double buffers, branching on double
values, double reductions or general IEEE binary64 emulation.
"""

import math
import struct
from .ir import require, _type

SOURCE = """
inline float2 mp_sum(float a, float b) {
    float s=a+b, t=s-a;
    return float2(s,(a-(s-t))+(b-t));
}
inline float2 mp_fadd(float2 a, float2 b) {
    float2 s=mp_sum(a.x,b.x);
    return mp_sum(s.x,(a.y+b.y)+s.y);
}
inline float2 mp_fsub(float2 a, float2 b) { return mp_fadd(a,-b); }
inline float2 mp_fmul(float2 a, float2 b) {
    float p=a.x*b.x;
    float e=fma(a.x,b.x,-p);
    return mp_sum(p,e+(a.x*b.y+a.y*b.x));
}
inline float2 mp_fdiv(float2 a, float2 b) {
    float q=a.x/b.x;
    float2 r=mp_fsub(a,mp_fmul(float2(q,0.f),b));
    return mp_sum(q,r.x/b.x);
}
"""


def constant(value):
    require(
        math.isfinite(value) and (value == 0 or 2**-100 <= abs(value) <= 2**100),
        "Wide literal outside the supported range",
    )
    high = struct.unpack("<f", struct.pack("<f", value))[0]
    words = struct.unpack("<II", struct.pack("<ff", high, value - high))
    return "float2(" + ",".join(f"as_type<float>({v}u)" for v in words) + ")"


def validate(ops):
    for inst in ops:
        op = inst.opcode
        operands = list(inst.operands)
        if _type(inst) == "double":
            require(
                op in ("fadd", "fsub", "fmul", "fdiv", "fneg", "select", "phi")
                or (op == "fpext" and _type(operands[0]) == "float"),
                "Unsupported double operation",
            )
        elif any(_type(x) == "double" for x in operands):
            require(op == "fptrunc" and _type(inst) == "float", "Unsupported use of double")

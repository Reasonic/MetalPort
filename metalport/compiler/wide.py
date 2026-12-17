"""Bounded mixed precision for FP32 expressions widened by C++ literals.

A high/low pair carries extra precision through straight-line arithmetic.
This has FP32 exponent range. No double buffers, branching on computed double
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


def constant(value, ordered=False):
    if ordered and value >= 2**128:
        # A finite upper bound greater than every finite float. The low
        # word keeps it strictly below a widened positive infinity.
        return "float2(INFINITY,-1.f)"
    require(
        math.isfinite(value) and (value == 0 or 2**-100 <= abs(value) <= 2**100),
        "Wide literal outside the supported range",
    )
    high = struct.unpack("<f", struct.pack("<f", value))[0]
    if ordered:
        # There is at most one nonrepresentable literal for each high
        # word. Its direction from the rounded value resolves all ties.
        return f"float2({high.hex()}f,{int(value > high) - int(value < high)}.f)"
    words = struct.unpack("<II", struct.pack("<ff", high, value - high))
    return "float2(" + ",".join(f"as_type<float>({v}u)" for v in words) + ")"


def validate(ops):
    ordered = any(
        i.opcode == "fcmp" and any(_type(a) == "double" for a in i.operands)
        for i in ops
    )
    sentinels = set()
    rounded = {}
    for inst in ops:
        op = inst.opcode
        operands = list(inst.operands)
        if ordered:
            # No widened arithmetic may feed a comparison. Every value
            # comes from FP32, a bounded literal or one upper bound.
            for x in operands:
                if _type(x) == "double" and x.value_kind.name == "constant_fp":
                    v = x.get_constant_value()
                    require(math.isfinite(v))
                    if v >= 2**128:
                        sentinels.add(v)
                        require(len(sentinels) == 1, "Ambiguous upper bounds")
                    else:
                        require(abs(v) <= 2**100)
                        high = struct.unpack("<f", struct.pack("<f", v))[0]
                        if v != high:
                            require(
                                rounded.setdefault(high, v) == v,
                                "Ambiguous comparison literals",
                            )
        if _type(inst) == "double":
            if ordered:
                require(
                    op in ("fpext", "phi", "select"),
                    "Computed double comparisons are unsupported",
                )
            require(
                op in ("fadd", "fsub", "fmul", "fdiv", "fneg", "select", "phi")
                or (op == "fpext" and _type(operands[0]) == "float"),
                "Unsupported double operation",
            )
        elif any(_type(x) == "double" for x in operands):
            require(
                op == "fcmp" or (op == "fptrunc" and _type(inst) == "float"),
                "Unsupported use of double",
            )
    return ordered

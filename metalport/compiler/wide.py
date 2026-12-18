"""Bounded mixed precision for FP32 expressions widened by C++ literals.

A high/low pair carries extra precision through straight-line arithmetic.
This has FP32 exponent range. No double buffers, double reductions or
general IEEE binary64 emulation.
"""

import math
import struct
from .ir import require, _type

SOURCE = """
// For a normalized pair only one word can have a fractional part
// near an integer boundary. Keep the sign of that residual when
// truncating, even when the high word alone would round up.
inline long mp_truncate(float2 v) {
    long whole=long(v.x)+long(v.y);
    float tail=(v.x-trunc(v.x))+(v.y-trunc(v.y));
    return whole+long(whole<0 && tail>0.f)-long(whole>0 && tail<0.f);
}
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


def direct_comparisons(ops):
    # Some kernels use double literals for thresholds *and* unrelated
    # arithmetic. Only a direct widened float vs literal can be isolated.
    widened = {i for i in ops if i.opcode == 'fpext'}
    # Also admit an integer extent plus a small, finite literal.
    # A runtime separation check rejects uncertain threshold decisions.
    integers = {i for i in ops if i.opcode in ('sitofp','uitofp')
                and _type(next(iter(i.operands))) == 'i32'}
    shifted = set()
    for i in ops:
        if i.opcode == 'fadd' and _type(i) == 'double':
            a,b = i.operands
            if a in integers and b.value_kind.name == 'constant_fp' and abs(b.get_constant_value())<=16:
                shifted.add(i)
    result = set()
    for inst in ops:
        if inst.opcode == 'fcmp':
            a,b = inst.operands
            if _type(a) == 'double' and (
                a in widened and b.value_kind.name == 'constant_fp' or
                b in widened and a.value_kind.name == 'constant_fp' or
                a in shifted and b in widened or b in shifted and a in widened
            ):
                result.add(inst)
    return result


def validate(ops, direct=()):
    ordered = any(
        i not in direct and i.opcode == "fcmp" and any(_type(a) == "double" for a in i.operands)
        for i in ops
    )
    sentinels = set()
    rounded = {}
    # A power-of-two scale of a widened float and a single addition of
    # another FP32 value have an exact high/low decomposition in range.
    scaled = set()
    widened = {i for i in ops if i.opcode == "fpext"}
    for inst in ops:
        op = inst.opcode
        operands = list(inst.operands)
        if ordered:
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
                if op in ("fmul", "fadd"):
                    a, b = operands
                    require(
                        b.value_kind.name == "constant_fp",
                        "Expected a literal wide threshold",
                    )
                    v = b.get_constant_value()
                    require(
                        abs(v) <= 2**100
                        and struct.unpack("<f", struct.pack("<f", v))[0] == v
                        and (not v or abs(v) >= 2**-100),
                        "Expected exact FP32 threshold",
                    )
                    if op == "fmul":
                        require(
                            a in widened and math.frexp(v)[0] == 0.5,
                            "Expected binary scale",
                        )
                        scaled.add(inst)
                    else:
                        require(
                            a in widened or a in scaled,
                            "Expected a single threshold offset",
                        )
                    require(not sentinels and not rounded, "Mixed comparison modes")
                else:
                    require(
                        op in ("fpext", "phi", "select"),
                        "Computed double comparisons are unsupported",
                    )
            require(
                op in ("fadd", "fsub", "fmul", "fdiv", "fneg", "select", "phi")
                or (not ordered and op=="call" and operands[-1].name in ("llvm.minnum.f64","llvm.maxnum.f64"))
                or (not ordered and op in ("sitofp", "uitofp")
                    and _type(operands[0]) in ("i8", "i16", "i32", "i64"))
                or (op == "fpext" and _type(operands[0]) in ("float", "half")),
                "Unsupported double operation",
            )
        elif any(_type(x) == "double" for x in operands):
            require(
                op=="call" and operands[-1].name in ("mp_wide_sin","mp_wide_cos") or op == "fcmp" or (op == "fptrunc" and _type(inst) == "float")
                or (not ordered and op in ("fptosi", "fptoui")
                    and _type(inst) in ("i32", "i64")),
                "Unsupported use of double",
            )
    if ordered and any(
        i.opcode in ("fmul", "fadd") and _type(i) == "double" for i in ops
    ):
        require(not sentinels and not rounded, "Mixed comparison modes")
    return ordered

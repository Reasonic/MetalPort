"""Probe only: do the matrix-unit kernels lose accuracy by rounding toward zero? Same kernels with
inputs (1), weights (2) or both (3) rounded to the nearest half before they enter the registers."""
from . import build_exact_stack as parent
from .t_decode_tile_kernel import DECODE as _DECODE, DENSE as _DENSE

# The kernels as they were before the fix.
DECODE = _DECODE[:_DECODE.index("// The unit cuts")] + _DECODE[_DECODE.index("// Weights of one row"):]
DENSE = _DENSE.replace("p = mp_near(live*y[0]), q = mp_near(live*y[4])", "p = live*y[0], q = live*y[4]")
HASHES = parent.HASHES
patch_sources = parent.patch_sources
NEAR = """
inline float4 mp_near(float4 v) { return as_type<float4>((as_type<uint4>(v) + 0x1000u) & 0xffffe000u); }
"""


def once(text, a, b, n=1):
    if text.count(a) != n:
        raise ValueError((a, text.count(a)))
    return text.replace(a, b)


def variant(k):
    decode, dense = DECODE.replace("mp_unit", f"mp_unit{k}"), DENSE.replace("mp_unit", f"mp_unit{k}").replace("kernel_mp_check", f"kernel_mp_round{k}")
    if k & 1:
        dense = once(dense, "p = live*y[0], q = live*y[4];", "p = mp_near(live*y[0]), q = mp_near(live*y[4]);")
    if k & 2:
        for name in ("a", "b"):
            decode = decode.replace(f"        {name} = half4(", f"        {name} = mp_half(").replace(f"; {name} = half4(", f"; {name} = mp_half(")
    return decode + dense


KERNEL = "\n#ifdef GGML_METAL_HAS_TENSOR\n" + NEAR + "inline half4 mp_half(float4 v) { return half4(mp_near(v)); }\n" + DECODE + DENSE + "".join(map(variant, (1, 2, 3))) + "#endif\n"
if __name__ == "__main__":
    print(KERNEL.count("mp_half("))

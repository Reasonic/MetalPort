"""Synthetic source probes. No vendor code, driver or JIT installation required."""
BATCH = """import triton
import triton.language as tl

@triton.jit
def project(left, right, result, height, width, inner, ax, ay, az, bx, by, bz, cx, cy, cz,
            R: tl.constexpr, C: tl.constexpr, D: tl.constexpr):
    batch = tl.program_id(2)
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.program_id(1) * C + tl.arange(0, C)
    accum = tl.zeros((R, C), dtype=tl.float32)
    for block in range(0, tl.cdiv(inner, D)):
        k = block * D + tl.arange(0, D)
        a = tl.load(left + batch * ax + r[:, None] * ay + k[None, :] * az,
                    mask=(r[:, None] < height) & (k[None, :] < inner), other=0.)
        b = tl.load(right + batch * bx + k[:, None] * by + c[None, :] * bz,
                    mask=(k[:, None] < inner) & (c[None, :] < width), other=0.)
        accum = tl.dot(a, b, accum)
    accum = accum * tl.sigmoid(accum)
    tl.store(result + batch * cx + r[:, None] * cy + c[None, :] * cz, accum,
             mask=(r[:, None] < height) & (c[None, :] < width))
"""
MATRIX = (BATCH.replace("    batch = tl.program_id(2)\n","")
          .replace("ax, ay, az, bx, by, bz, cx, cy, cz", "ay, az, by, bz, cy, cz")
          .replace(" + batch * ax","").replace(" + batch * bx","").replace(" + batch * cx","")
          .replace("range(0, tl.cdiv", "range(tl.cdiv")
          .replace("accum = tl.dot(a, b, accum)", "accum += tl.dot(a, b)")
          .replace("accum * tl.sigmoid(accum)", "tl.maximum(accum, 0.0)"))
PLAIN = BATCH.replace("    accum = accum * tl.sigmoid(accum)\n", "")

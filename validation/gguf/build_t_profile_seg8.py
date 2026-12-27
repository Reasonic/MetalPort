"""Optional, NOT bit-exact: INT8 residual streams (build_t_profile_stream8) with one scale per segment of a row.

On real streams the largest of 2,048 values is 6 to 11 times their RMS, so one scale per row wastes precision: the mix
was 1.8 to 4.8% off (run 120507). Here every 256 or 128 neighbouring values have their own scale.
segN: gate products stay in half precision. segNGate: the gate's products are INT8 too. segNGateSmall: also build_t_profile_small8.
"""
import re

from . import build_t_profile_small8 as small
from . import build_t_profile_stream8 as stream
from .build_fusion_v5 import NORM
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL

PARTS = {f"seg{n}{g}": (n, g) for n in (256, 128) for g in ("", "Gate", "GateSmall")}
MODES = tuple(m + a for m in PARTS for a in ("", "Audit"))
HASHES = stream.HASHES


def apply(src, seg):
    n, m = src[NORM], src[MATMUL]
    limit = "    const float limit = simd_max(lane < width/32 ? peaks[lane] : 0.0f);\n"
    store = "    if (col == 0) steps[row] = limit*scale/127;"
    if n.count(limit) != 2 or n.count(store) != 2:
        raise ValueError("update kernels changed")
    # A SIMD group holds 128 neighbouring values, two of them 256.
    n = n.replace(limit, "    const float limit = " + ("peaks[group]" if seg == 128 else "max(peaks[group], peaks[group ^ 1])") + ";\n")
    n = n.replace(store, f"    if (col%{seg//4} == 0) steps[ulong(row)*(4*width/{seg}) + 4*col/{seg}] = limit*scale/127;")
    m = replace_once(m, "const int ra = a.base + tg.y*R, rb = tg.x*T, D = a.K/4;", f"constexpr int D = {seg};\n    const int ra = a.base + tg.y*R, rb = tg.x*T, parts = a.K/D;")
    m = replace_once(m, "    for (int s = 0; s < 4; ++s) {\n        auto weights = tensor(w + ulong(ra)*a.K + s*D", "    for (int s = 0; s < parts; ++s) {\n        auto weights = tensor(w + ulong(ra)*a.K + s*D")
    m = replace_once(m, "sum[i] += float(c[i])*steps[n*4 + s];", "sum[i] += float(c[i])*steps[ulong(n)*parts + s];")
    m = replace_once(m, "if (s == 3) dst[ulong(n)*a.M + m]", "if (s == parts - 1) dst[ulong(n)*a.M + m]")
    m = replace_once(m, "matmul2d<matmul2d_descriptor(T, R, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply), execution_simdgroups<S>> mm;\n    float sum[128]",
                     "matmul2d<matmul2d_descriptor(T, R, D, false, true, true, matmul2d_descriptor::mode::multiply), execution_simdgroups<S>> mm;\n    float sum[128]")
    m, hits = re.subn(r"\*steps\[ulong\(t\)\*dims\.w \+ h\]", f"*steps[(ulong(t)*dims.w + h)*(width/{seg}) + column/{seg}]", m)
    if hits != 2:
        raise ValueError(hits)
    return {**src, NORM: n, MATMUL: m}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = "Audit" if mode.endswith("Audit") else ""
    seg, gate = PARTS[mode.removesuffix("Audit")]
    src = apply(stream.patch_sources(raw, "stream8" + ("Gate" if gate else "") + audit), seg)
    return small.apply(src) if gate == "GateSmall" else src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

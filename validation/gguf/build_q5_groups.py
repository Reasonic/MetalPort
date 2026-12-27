"""Accumulate four independent Q5_K affine groups per vector in the verifier."""
from . import build_proof
from .build_decode_rows import MV
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES

MODES = ("control", "q5Groups")
LOAD = """        float4 activations[8];
        FOR_UNROLL (short l = 0; l < 8; ++l) {
            const float4 chunk = float4(y1[l], y1[l+32], y2[l], y2[l+32]);
            activations[l] = chunk;
            sumy += chunk;
        }
"""
DOT = """            const uint4 bits = uint4(hm1, hm2, hm3, hm4);
            FOR_UNROLL (short l = 0; l < 8; ++l) {
                const uint a0 = q1[l];
                const uint a1 = q2[l];
                const float4 codes = float4(a0&15u, a0&240u, a1&15u, a1&240u);
                const bool4 high = (uint4(qh[l]) & bits) != uint4(0u);
                acc1 += activations[l] * codes;
                acc2 += select(float4(0.f), activations[l], high);
            }"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "q5Groups":
        s = src[MV]
        a = s.index("void kernel_mul_mv_q5_K_f32_impl(")
        b = s.index("\n}", a)
        body = s[a:b]
        first = body.index("        for (short l = 0; l < 8; ++l) {", body.index("float4 sumy ="))
        stop = body.index("\n        for (short row", first)
        x = body.index("            FOR_UNROLL (short l = 0;", stop)
        y = body.index("\n\n            sumf[row]", x)
        if body[x:y].count("acc2[") != 4:
            raise ValueError("Expected four independent groups")
        replacement = body[:first]+LOAD+body[stop:x]+DOT+body[y:]
        src[MV] = replace_once(s, body, replacement)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

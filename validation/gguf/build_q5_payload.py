"""Fetch packed weight payloads for every output row before Q5 activation work."""
from . import build_proof
from .build_decode_rows import MV
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES

MODES = ("control", "q5Payload")

# Q5_K guarantees only four-byte alignment, including on odd row strides.
LOAD = """
        static_assert(alignof(block_q5_K) >= 4, "Q5 word alignment");
        uchar4 low[nr0][2], upper[nr0][2], high[nr0][2];
        FOR_UNROLL (short rr = 0; rr < nr0; ++rr) {
            const ulong off = ulong(rr)*args.nb01;
            FOR_UNROLL (short j = 0; j < 2; ++j) {
                low[rr][j] = *(device const uchar4 *)(q1 + off + j*4);
                upper[rr][j] = *(device const uchar4 *)(q1 + off + 64 + j*4);
                high[rr][j] = *(device const uchar4 *)(qh + off + j*4);
            }
        }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    shader = src[MV]
    a = shader.index("void kernel_mul_mv_q5_K_f32_impl(")
    b = shader.index("\n}", a)
    body = shader[a:b]
    anchor = "        device const float * y2 = y1 + 128;"
    body = replace_once(body, anchor, LOAD + anchor)
    for pointer, array, expected in (("q1", "low", 2), ("q2", "upper", 2), ("qh", "high", 1)):
        old = pointer + "[l]"
        if body.count(old) != expected:
            raise ValueError("Unexpected Q5 payload layout")
        body = body.replace(old, array + "[row][l/4][l%4]")
    for line in ("            device const uint8_t * q2 = q1 + 64;",
                 "            q1 += args.nb01;", "            qh += args.nb01;"):
        body = replace_once(body, line, "")
    src[MV] = shader[:a] + body + shader[b:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

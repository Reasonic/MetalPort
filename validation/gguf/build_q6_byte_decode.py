"""Assemble four signed Q6_K coefficients at once, preserving FP32 dot order."""
from . import build_proof
from .build_decode_rows import MV
from .build_short_q6 import HASHES
from .build_moe import build_variants

MODES = ("control", "q6ByteDecode")
WORDS = """            const uint low0 = as_type<uint>(uchar4(*(device const packed_uchar4 *)q1));
            const uint low1 = as_type<uint>(uchar4(*(device const packed_uchar4 *)q2));
            const uint top = as_type<uint>(uchar4(*(device const packed_uchar4 *)qh));
            // 0..63 plus 96 remains inside one byte. Flipping its sign
            // bit after addition maps each signed coefficient to -32..31.
"""
LOOP = """
            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * int(c0[l]);
                sums[1] += yl[4*l + 1] * int(c1[l]);
                sums[2] += yl[4*l + 2] * int(c2[l]);
                sums[3] += yl[4*l + 3] * int(c3[l]);
            }
"""


def decode():
    s = WORDS
    for i in range(4):
        s += f"""            const uint u{i} = ((low{i%2} >> {4*(i//2)}) & 0x0f0f0f0fu) |
                (((top >> {i*2}) & 0x03030303u) << 4);
            const char4 c{i} = as_type<char4>((u{i} + 0x60606060u) ^ 0x80808080u);
"""
    return s+LOOP


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "q6ByteDecode":
        shader = src[MV]
        a = shader.index("void kernel_mul_mv_q6_K_f32_tokens_impl(")
        b = shader.index("            float4 sums[4] = {};", a)
        start = shader.index("            FOR_UNROLL", b)
        end = shader.index("\n            sumf[row] +=", start)
        if shader[start:end].count("qh[l]") != 4 or end > shader.index("\n}", a):
            raise ValueError("Unexpected Q6 token loop")
        src[MV] = shader[:start]+decode()+shader[end:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

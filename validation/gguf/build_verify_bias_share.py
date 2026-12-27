"""Share Q4_K activation sums between the two output-row halves of a SIMD group."""
from . import build_proof
from .build_decode_rows import MV
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES

MODES = ("control", "verifyBiasShare")
ORIGINAL = """        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }"""

# Both halves see the same 512-element activation. Each owns a different
# output row. Sum two groups per lane and exchange only their final sums.
SHARED = """        const bool high = tiisg >= 16;
        float2 own = float2(0.f);
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0];
            yl[i+8] = y4[i+ 32];
            yh[i+0] = y4[i+128];
            yh[i+8] = y4[i+160];
            own.x += high ? yh[i+0] : yl[i+0];
            own.y += high ? yh[i+8] : yl[i+8];
        }
        const float2 peer_sums = simd_shuffle_xor(own, ushort(16));
        const float4 sumy = high ? float4(peer_sums, own) : float4(own, peer_sums);"""


def transform(shader):
    start = shader.index("void mp_joint_dot(")
    end = shader.index("\n}", start)
    body = shader[start:end]
    for guard in ("(tiisg%16)/8", "it = tiisg%8", "constexpr int nb = 2;",
                  "int ib = ix; ib < nb; ib += 4", "y4 = y + ix * QK_K + 64 * iq + 8 * ir;"):
        if guard not in body:
            raise ValueError("Unexpected activation addressing")
    return shader[:start] + replace_once(body, ORIGINAL, SHARED) + shader[end:]


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "verifyBiasShare":
        src[MV] = transform(src[MV])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

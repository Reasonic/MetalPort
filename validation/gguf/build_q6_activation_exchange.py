"""Split identical activation reads between the two halves of a Q6_K SIMD group."""

from .build_decode_rows import MV
from .build_moe import build_variants, replace_once
from .build_q6_halves import patch_sources as halves
from .build_short_q6 import HASHES

MODES = ("control", "exchange2", "exchange4")


def exchange(shader):
    """Each pair of lanes computes different rows from the same 256 features."""
    begin = shader.index("void kernel_mul_mv_q6_K_f32_tokens_halves_impl(")
    end = shader.index("\n}", begin)
    body = shader[begin:end]
    for fragment in (
        "const ushort side = tiisg/16;",
        "const short tid = tiisg%16;",
        "const short ix  = 0;",
        "const int r1 = tgpig.y*4;",
    ):
        if body.count(fragment) != 1:
            raise ValueError("Expected two identical activation streams")
    start = body.index("        for (short l = 0; l < 4; ++l) {")
    stop = body.index("        for (short row = 0; row < nr0; ++row)", start)
    old = body[start:stop]
    if old.count("float4(") != 4 or old.count("pitch]") != 16:
        raise ValueError("Unexpected Q6_K activation loads")
    # Both source lanes execute each shuffle, including the second half.
    # The first half owns tokens 0 and 1, the second half owns 2 and 3.
    new = """        FOR_UNROLL (short l = 0; l < 4; ++l) {
            FOR_UNROLL (short g = 0; g < 4; ++g) {
                const device float * part = y + l + 32*g + 2*side*pitch;
                const float2 local_pair = float2(part[0], part[pitch]);
                const float2 peer_pair = simd_shuffle_xor(local_pair, ushort(16));
                yl[4*l + g] = side == 0 ? float4(local_pair, peer_pair)
                                        : float4(peer_pair, local_pair);
            }
        }

"""
    return shader[:begin] + replace_once(body, old, new) + shader[end:]


def patch_sources(raw, mode):
    if mode == "control":
        return halves(raw, "control")
    if mode not in MODES:
        raise ValueError(mode)
    src = halves(raw, "halves2" if mode == "exchange2" else "halves2x4")
    src[MV] = exchange(src[MV])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

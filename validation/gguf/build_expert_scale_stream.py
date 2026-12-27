"""Keep one IQ4_XS header live across eight fused gate and up subgroups."""

from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "iq4scale8")


def apply(src, mode):
    if mode == "control":
        return src
    if mode not in MODES:
        raise ValueError(mode)
    shader = src[MATMUL]
    start = shader.index("kernel void kernel_mp_expert_pair(")
    end = shader.index("\n}", start)
    body = shader[start:end]
    for anchor in (
        "const device Block * p = src + k/256;",
        "if (is_same<Block, block_iq4_xs>::value)",
        "const int group = (k/32)%8;",
        "const device uchar * codes = b->qs + 16*group + 8*(tiitg%2);",
    ):
        if body.count(anchor) != 1:
            raise ValueError(f"Expected fused IQ4_XS stream near {anchor}")
    loop = "    for (int k = 0; k < args.ne00; k += 32) {"
    body = replace_once(
        body, loop,
        """    uint nibble_stream = 0;
    uint upper_stream = 0;
    float block_scale = 0.f;
""" + loop,
    )
    # Read bytes separately to avoid requiring aligned 32-bit loads. The
    # two streams supply the low four and high two bits of each scale.
    body = replace_once(
        body,
        """            const int lo_scale = (b->scales_l[group/2] >> (4*(group%2))) & 15;
            const int hi_scale = (b->scales_h >> (group*2)) & 3;
            const float d = float(b->d)*((lo_scale | (hi_scale << 4)) - 32);""",
        """            if (group == 0) {
                nibble_stream = uint(b->scales_l[0]) | (uint(b->scales_l[1]) << 8)
                              | (uint(b->scales_l[2]) << 16) | (uint(b->scales_l[3]) << 24);
                upper_stream = uint(b->scales_h);
                block_scale = float(b->d);
            }
            const int signed_scale = int((nibble_stream & 15u) | ((upper_stream & 3u) << 4)) - 32;
            const float d = block_scale * signed_scale;
            nibble_stream >>= 4;
            upper_stream >>= 2;""",
    )
    src[MATMUL] = shader[:start] + body + shader[end:]
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

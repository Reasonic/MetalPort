"""Exchange only the odd lane's token pair before the original Q6 reduction."""

from . import build_q6_token_halves
from .build_decode_rows import MV
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES

SCHEDULES = {"neighborPair4": "tokenhalf4", "neighborPair2": "tokenhalf2"}
MODES = ("control", *SCHEDULES)


def adjacent(shader):
    start = shader.index("void kernel_mul_mv_q6_K_f32_tokens_halves_impl(")
    end = shader.index("\n}", start)
    body = shader[start:end]
    if body.count("simd_sum(tiisg%2 ? float4(0.f) : lanes)") != 1:
        raise ValueError("Expected the single-block Q6 reduction")
    body = replace_once(body, "const short tid = tiisg%16;", "const short tid = tiisg/2;")
    body = replace_once(body, "const ushort side = tiisg/16;", "const ushort side = tiisg%2;")
    # Even lanes already hold columns 0 and 1 in their native reduction
    # positions. All lanes execute the exchange before masking odd lanes.
    body = replace_once(
        body,
        """        const ushort source = tiisg/2;
        const float2 left = simd_shuffle(sumf[row], source);
        const float2 right = simd_shuffle(sumf[row], ushort(source + 16));
        const float4 lanes = float4(left, right);""",
        """        const float2 right = simd_shuffle(sumf[row], ushort(tiisg ^ 1));
        const float4 lanes = float4(sumf[row], right);""",
    )
    return shader[:start] + body + shader[end:]


def patch_sources(raw, mode):
    if mode == "control":
        return build_q6_token_halves.patch_sources(raw, mode)
    if mode not in SCHEDULES:
        raise ValueError(mode)
    src = build_q6_token_halves.patch_sources(raw, SCHEDULES[mode])
    src[MV] = adjacent(src[MV])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

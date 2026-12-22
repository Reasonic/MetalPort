"""IQ4 expert pair experiments. Keep FP32 scales and the same 32-column MMA order."""

from . import build_stage_v10 as staged
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL

MODES = ("staged", "lanes", "words", "double", "four", "lanes2")
HASHES = staged.previous.HASHES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    s = staged.patch_sources(raw, "staged")
    shader = s[MATMUL]
    first = shader.index("kernel void kernel_mp_expert_pair(")
    end = shader.index("typedef decltype(kernel_mp_expert_pair", first)
    body = shader[first:end]
    lookup = "const float2 v = d*float2(mp_iq4_pairs[codes[j]]);"
    if mode.startswith("lanes"):
        # Each lane owns one codebook entry. Broadcast the exact values
        # for each nibble rather than issuing a dependent table lookup.
        body = replace_once(
            body,
            lookup,
            """const ushort code = codes[j];
                const float level = kvalues_iq4nl_f[tiitg%16];
                const float2 v = d*float2(simd_shuffle(level, ushort(code&15)),
                                         simd_shuffle(level, ushort(code>>4)));""",
        )
    if mode == "words":
        body = replace_once(
            body,
            "half2x4 low, high;",
            """const packed_ushort4 block = *(device const packed_ushort4 *)codes;
            half2x4 low, high;""",
        )
        body = replace_once(
            body,
            lookup,
            """const uchar code = uchar(block[j/2] >> (8*(j%2)));
                const float2 v = d*float2(mp_iq4_pairs[code]);""",
        )
    if mode in ("double", "four", "lanes2"):
        loop = "    for (int k = 0; k < args.ne00; k += 32) {"
        body = replace_once(
            body,
            loop,
            ("    #pragma unroll 4" if mode == "four" else "    #pragma unroll 2")
            + "\n"
            + loop,
        )
    s[MATMUL] = shader[:first] + body + shader[end:]
    return s


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

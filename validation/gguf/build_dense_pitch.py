"""Vary the threadgroup row stride, keeping the same 64-column tensor slices."""

from .build_expert_banks import HASHES, patch_sources as banks
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

PITCHES = (72, 80, 88, 96, 112, 128)
MODES = ("eight", *(f"pad{n}" for n in PITCHES))


def pad(src, pitch):
    if pitch not in PITCHES:
        raise ValueError("Unsupported Q5 tile pitch")
    s = src[MATMUL]
    start = s.index("    // Two adjacent Q5_K groups")
    end = s.index("    else\n    // Each lane", start)
    body = replace_once(s[start:end], "(tiitg/2)*64", f"(tiitg/2)*{pitch}")
    body = replace_once(
        body,
        "dextents<int, 2>(64, NRA))",
        f"dextents<int, 2>(64, NRA), array<int,2>({{1,{pitch}}}))",
    )
    src[HOST] = replace_once(
        src[HOST], "smem = paired ? 64*64*", f"smem = paired ? {pitch}*64*"
    )
    src[MATMUL] = s[:start] + body + s[end:]
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = banks(raw, "eight")
    return src if mode == "eight" else pad(src, int(mode[3:]))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

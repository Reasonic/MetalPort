"""Restrict prompt activation transfers to the 16-row tiles actually used."""

from . import build_token_plan
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "activeTiles", "tokenTiles")


def restrict_tiles(shader, entry):
    start = shader.index("kernel void " + entry + "(")
    end = shader.index("\n}", start)
    body = shader[start:end]
    for anchor in ("const uint count = descriptor[2];", "i*32 + tiitg/4",
                   "matmul2d_descriptor(16, 64, 32", "mm.run(a0, w, sum0);",
                   *(f"if (count > {16*i}) mm.run(a{i}, w, sum{i});" for i in range(1, 4))):
        if body.count(anchor) != 1:
            raise ValueError(f"Unexpected expert tiling near {anchor}")
    # Four threads fill one activation row. Each group of 64 threads fills
    # one complete 16-row input tile. Do not branch around a barrier or change
    # which lanes dequantize weights. Keep the clamped last row on partial tiles.
    body = replace_once(
        body, "    const device float * act[2];",
        """    const uint row_tile = (tiitg / 64) * 16;
    const bool need_lo = count > row_tile;
    const bool need_hi = count > row_tile + 32;
    const device float * act[2];""")
    for i, var in enumerate(("lo", "hi")):
        body = replace_once(
            body, f"        const auto {var} = (half2x4)(*(const device float2x4 *)(act[{i}] + k));",
            f"""        half2x4 {var};
        if (need_{var}) {var} = (half2x4)(*(const device float2x4 *)(act[{i}] + k));""")
    body = replace_once(body, "        *(threadgroup half2x4 *)(tokens + 8*tiitg) = lo;",
                        "        if (need_lo) *(threadgroup half2x4 *)(tokens + 8*tiitg) = lo;")
    body = replace_once(body, "if (count > 32) *(threadgroup half2x4 *)(tokens + 32*32 + 8*tiitg) = hi;",
                        "if (need_hi) *(threadgroup half2x4 *)(tokens + 32*32 + 8*tiitg) = hi;")
    return shader[:start] + body + shader[end:]


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    combined = mode == "tokenTiles"
    src = build_token_plan.patch_sources(raw, "tokenPrompt" if combined else "control")
    if mode != "control":
        src[MATMUL] = restrict_tiles(src[MATMUL], "kernel_mp_expert_pair")
        if combined:
            src[MATMUL] = restrict_tiles(src[MATMUL], "kernel_mp_compact_glu")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Build paired experts with or without activation reuse across dense tiles."""

from textwrap import indent

from . import build_pair_v7 as previous
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL

HASHES = previous.HASHES

OFFSETS = """    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;"""

# Keep dispatch dimensions unchanged. Linearize the existing grid and visit
# weight tiles first. This also handles the last partial token and weight tiles.
ORDER = """    int ra = tgpig.y * NRA;
    int rb = tgpig.x * NRB;
    if (is_same<T1, float>::value &&
            (is_same<block_q, block_q5_K>::value || is_same<block_q, block_q8_0>::value)
            && K >= 1024 && M >= 512 && N >= 512) {
        const uint mt = (uint(M) + NRA - 1)/NRA;
        const uint nt = (uint(N) + NRB - 1)/NRB;
        if (ulong(mt)*nt <= 0xffffffffu) {
            const uint slot = tgpig.y*nt + tgpig.x;
            ra = (slot % mt)*NRA;
            rb = (slot / mt)*NRB;
        }
    }"""


def dense_tiles(shader):
    shader = replace_once(shader, OFFSETS, ORDER)
    # The paired Q5_K path already requires whole 256-weight blocks.
    # Make the four scale/bit offsets constants without changing K order.
    loop = "        for (int k = 0; k < K; k += 64) {\n"
    end = "            mm.run(inputs, weights, cT);\n        }"
    if shader.count(loop) != 1:
        raise ValueError("Expected the paired Q5_K loop")
    start = shader.index(loop) + len(loop)
    stop = shader.index(end, start) + len(end)
    body = shader[start:stop]
    if "const device block_q5_K * p = row + k/256;" not in body:
        raise ValueError("Unexpected Q5_K weight layout")
    return replace_once(
        shader,
        loop + body,
        """        for (int base = 0; base < K; base += 256) {
            FOR_UNROLL (short part64 = 0; part64 < 4; ++part64) {
                const int k = base + part64*64;
"""
        + indent(body, "    ")
        + "\n        }",
    )


def patch_sources(raw, mode):
    if mode not in ("pair", "tiles", "diagnostic"):
        raise ValueError(mode)
    sources = previous.patch_sources(
        raw, "diagnostic" if mode == "diagnostic" else "pair"
    )
    if mode != "pair":
        sources[MATMUL] = dense_tiles(sources[MATMUL])
    return sources


if __name__ == "__main__":
    build_variants(("pair", "tiles", "diagnostic"), HASHES, patch_sources)

"""Carry a Q5_K row's high bits and coefficients through four prompt steps."""

from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "keepbits", "keepbits2")


def stream(shader, mode):
    if mode == "control":
        return shader
    if mode not in MODES:
        raise ValueError(mode)
    a = shader.index("// Two adjacent Q5_K groups")
    start = shader.index("        for (int base = 0; base < K; base += 256) {", a)
    stop = shader.index("                mm.run(inputs, weights, cT);", start)
    stop = shader.index("\n", stop)
    body = shader[start:stop]
    marker = "                SA_4x4 tiles[2];"
    if body.count(marker) != 1 or body.count("high[v]") != 1:
        raise ValueError("Unexpected Q5_K expansion")
    if "const device uint * high = (const device uint *)(p->qh + offset);" not in body:
        raise ValueError("Missing Q5_K high bits")
    # A lane owns 16 bytes of qh covering 64 features on each of four
    # successive steps. Keep all four words in registers. The original
    # shared tile, contraction order, activation reads and tail handling stay.
    unroll = "2" if mode == "keepbits2" else "4"
    opening = """        for (int base_k = 0; base_k < K; base_k += 256) {
            const device block_q5_K * p = row + base_k/256;
            const device uint * bits = (const device uint *)(p->qh + offset);
            const uint4 high = uint4(bits[0], bits[1], bits[2], bits[3]);
            const float coeff = float(p->d);
            const float minimum = float(p->dmin);
            #pragma clang loop unroll_count(@UNROLL@)
            for (int step64 = 0; step64 < 4; ++step64) {
                const int k = base_k + 64*step64;
                const device uint * low = (const device uint *)(p->qs + 32*step64 + offset);
""".replace("@UNROLL@", unroll)
    tail = body[body.index(marker):]
    tail = replace_once(tail, "float(p->d)*factors.x", "coeff*factors.x")
    tail = replace_once(tail, "float(p->dmin)*factors.y", "minimum*factors.y")
    tail = replace_once(tail, "k/32%8 + part", "2*step64 + part")
    return shader[:start] + opening + tail + shader[stop:]


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    src = shared_sources(raw, "q5four")
    src[MATMUL] = stream(src[MATMUL], mode)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

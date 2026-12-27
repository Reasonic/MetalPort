"""Decode each Q5_K prompt group's FP32 gain and bias once per weight row."""

from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "q5SharedAffine")

PAIR = """        // Two logical threads unpack opposite halves of one row.
        // Check the physical SIMD pairing once, outside the K loop.
        const ushort owner = tiitg % 2;
        const bool paired = simd_shuffle_xor(uint(tiitg), ushort(1)) == (uint(tiitg)^1u);
"""

SHARED = """                // One affine decode per group, rather than per half-group.
                // Exchange full floats before expanding the 16 local codes.
                const int even_group = 2*part64;
                const uchar2 factors = get_scale_min_k4_just2(even_group, owner, p->scales);
                const float2 own = float2(float(p->d)*factors.x, float(p->dmin)*factors.y);
                float2 peer = simd_shuffle_xor(own, ushort(1));
                if (!paired) {
                    const uchar2 other = get_scale_min_k4_just2(even_group, 1-owner, p->scales);
                    peer = float2(float(p->d)*other.x, float(p->dmin)*other.y);
                }
"""

REDUNDANT = """                    const uchar2 factors = get_scale_min_k4_just2(group & ~1, part, p->scales);
                    const float gain = float(p->d)*factors.x;
                    const float bias = float(p->dmin)*factors.y;"""

SELECT = """                    const float2 affine = part == owner ? own : peer;
                    const float gain = affine.x;
                    const float bias = affine.y;"""


def transform(shader):
    start = shader.index("    // Two adjacent Q5_K groups")
    end = shader.index("    // Each lane produces 16 adjacent weights.", start)
    panel = shader[start:end]
    for anchor in (
        "NUM_THREADS == 128",
        "min(ra + int(tiitg/2), M - 1)",
        "const int offset = int(tiitg%2)*16;",
        "for (int base = 0; base < K; base += 256)",
        "const int k = base + part64*64;",
        "const int group = k/32%8 + part;",
    ):
        if panel.count(anchor) != 1:
            raise ValueError(f"Unrecognized paired Q5_K layout near {anchor}")
    for marker, addition in (
        ("        const int offset = int(tiitg%2)*16;", PAIR),
        ("                SA_4x4 tiles[2];", SHARED),
    ):
        panel = replace_once(panel, marker, addition + marker)
    return shader[:start] + replace_once(panel, REDUNDANT, SELECT) + shader[end:]


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "q5SharedAffine":
        src[MATMUL] = transform(src[MATMUL])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

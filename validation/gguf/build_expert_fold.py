"""Hand compact SwiGLU outputs to Q4_K down in contiguous 32-column slabs."""

from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "expertFold")
GLU = "kernel void kernel_mp_compact_glu("
DOWN = "kernel void kernel_mp_compact_down("

# One descriptor occupies [offset * width, (offset + count) * width).
# Both products use the same descriptors. Keep the route table and padding
# after the compact data untouched, including when the final tile is short.
STORE = """        device half * y = (device half *)dst + ulong(offset)*args.ne0
                       + ulong(first)*count + 32u*r;"""
BASE = """        const device S1_2x4 * panels = (const device S1_2x4 *)(
                (const device half *)src1 + ulong(offset)*args.ne00);
        const uint vectors = count*4u;
"""
LOAD = """            // Each slab has exactly count rows, four half8 loads per row.
            // Zero inactive MPP inputs locally, never gather a repeated tail row.
            const device S1_2x4 * slab = panels + ulong(k/8)*count;
            S1_2x4 lo = half2x4(half4(0.0h), half4(0.0h));
            S1_2x4 hi = lo;
            if (uint(tiitg) < vectors) lo = slab[tiitg];
            if (uint(tiitg)+128u < vectors) hi = slab[uint(tiitg)+128u];
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    host, shader = src[HOST], src[MATMUL]
    for marker in ('next_down ? "kernel_mp_compact_glu"', '"kernel_mp_compact_down"',
                   "args.ne00 = w->ne[0];", "ggml_metal_encoder_set_buffer(enc,bid_dst,2);"):
        if host.count(marker) != 1:
            raise ValueError(f"Unexpected compact dispatch near {marker}")
    if shader.count(GLU) != 1 or shader.count(DOWN) != 1:
        raise ValueError("Expected one pair of compact shaders")
    g, d = shader.index(GLU), shader.index(DOWN)
    glu = shader[g:shader.index("\n}", g)]
    down = shader[d:shader.index("\n}", d)]
    if ("first = tgpig.y*32;" not in glu or "*(device half4 *)(y+x)" not in glu
            or "using S1_2x4 = half2x4;" not in down or "k += 32" not in down
            or down.count("act[") != 4 or down.count("mm.run(") != 4):
        raise ValueError("Unexpected compact tile or dtype")
    producer = replace_once(
        glu, "        device half * y = (device half *)dst + ulong(offset+r)*args.ne0 + first;",
        STORE,
    )
    a = down.index("        // Clamp inactive lanes")
    b = down.index("        threadgroup S0 * weights", a)
    c = down.index("            // Fetch both rows", b)
    e = down.index("            S0_4x4 pack;", c)
    consumer = down[:a] + BASE + down[b:c] + LOAD + down[e:]
    src[MATMUL] = replace_once(replace_once(shader, glu, producer), down, consumer)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

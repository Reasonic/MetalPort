"""Balance input and weight reuse in complete prompt tile grids using Z-order."""
from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "denseZOrder")
OLD = """            ra = (slot % mt)*NRA;
            rb = (slot / mt)*NRB;"""
NEW = """            uint weight_tile = slot % mt;
            uint token_tile = slot / mt;
            // Keep a bijection for ragged grids by permuting only complete
            // regions. A 16 by 16 patch needs exactly eight interleaved bits.
            const uint origin = weight_tile & ~15u;
            const uint band = token_tile & ~15u;
            if (origin + 16 <= mt && band + 16 <= nt) {
                const uint z = ((token_tile & 15u) << 4) | (weight_tile & 15u);
                uint2 xy = uint2(z, z >> 1) & uint2(0x55u);
                xy = (xy | (xy >> 1)) & uint2(0x33u);
                xy = (xy | (xy >> 2)) & uint2(0x0fu);
                weight_tile = origin + xy.x;
                token_tile = band + xy.y;
            }
            ra = weight_tile*NRA;
            rb = token_tile*NRB;"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "denseZOrder":
        src[MATMUL] = replace_once(src[MATMUL], OLD, NEW)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

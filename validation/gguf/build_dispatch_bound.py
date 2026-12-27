"""Tighten the launch bound for the actual descriptor width without resizing storage."""
from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "dispatchBound")
OLD = "            const int max_tiles = (int) ggml_metal_op_mul_mat_id_max_tiles(op);"
NEW = """            // Each populated expert consumes one row. Each additional
            // descriptor for that expert requires another 64 assignments.
            const int64_t mp_rows = int64_t(ne20)*ne21;
            const int64_t mp_active = std::min<int64_t>(mp_rows, ne02);
            const int max_tiles = tile_width == 64 && next_down && mp_active > 0 ?
                int(mp_active + (mp_rows - mp_active)/64) :
                (int) ggml_metal_op_mul_mat_id_max_tiles(op);"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "dispatchBound":
        if "if (args.tile_width == 64) {\n    #define MP_TILE 64" not in src["kernels/mul_mm.metal"]:
            raise ValueError("Unknown descriptor width")
        src[HOST] = replace_once(src[HOST], OLD, NEW)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

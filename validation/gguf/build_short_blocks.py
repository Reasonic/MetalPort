"""Tune row reuse for short b13044 Metal projections without changing K splits."""

from . import build_vector
from .build_moe import build_variants, replace_once

DEVICE = "ggml-metal-device.cpp"
HASHES = {
    **build_vector.HASHES,
    DEVICE: "9850e431672df04bed963b360da4d5a1e35c2733890808c99d8d56727bce5c28",
}
MODES = ("packed", "rows8", "rows16", "rows32")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_vector.patch_sources(raw, "packed")
    if mode == "packed":
        return src
    return tune_rows(src, int(mode[4:]) // 8)


def tune_rows(src, width, *, large_q5=False):
    if width not in (1, 2, 4):
        raise ValueError("Unknown tile size")
    # b13044 already handles eight tokens in one MMA tile. Adjust only
    # independent output rows. An unsupported group size must fall back
    # to the original pipeline before the backend considers splitting K.
    anchor = "    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma(lib, op, tiling.nsg, tiling.nt, tiling.rt, add);"
    selection = (
        "mp_type == GGML_TYPE_Q5_K && tiling.nt == 4 && op->src[1]->ne[1] >= 6"
        if large_q5
        else "(mp_type == GGML_TYPE_Q5_K || mp_type == GGML_TYPE_Q8_0) && op->src[1]->ne[1] >= 2"
    )
    src[DEVICE] = replace_once(
        src[DEVICE],
        anchor,
        f"""    const int mp_nt = {width};
    const auto mp_type = op->src[0]->type;
    if ({selection} && op->src[1]->ne[1] <= 8 &&
        tiling.rt == 1 && tiling.nt != mp_nt &&
        ggml_metal_mul_mv_mma_smem(tiling.nsg, mp_nt, 1, false) <= GGML_METAL_MMA_SMEM_MAX) {{
        auto p = ggml_metal_library_get_pipeline_mul_mv_mma(lib, op, tiling.nsg, mp_nt, 1, add);
        if (ggml_metal_pipeline_max_theads_per_threadgroup(p) >= tiling.nsg*32) return p;
    }}
"""
        + anchor,
    )
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

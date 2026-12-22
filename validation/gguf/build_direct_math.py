"""Ablate short-block projection dispatch after prefill on an isolated b13044 build."""

from . import build_replay
from .build_moe import build_variants, replace_once
from .build_prefill import HOST


def patch_sources(raw, mode):
    if mode != "diagnostic":
        raise ValueError(mode)
    src = build_replay.patch_sources(raw, "replay")
    anchor = "static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {"
    src[HOST] = replace_once(
        src[HOST],
        anchor,
        """
// Test binary only. The caller has one context, synchronizes before changing
// this mask and resets it before each prefill, including a short final batch.
static int mp_direct_mask = 0;
extern "C" __attribute__((visibility("default"))) void mp_direct_math(int mask) {
    mp_direct_mask = mask;
}

"""
        + anchor,
    )
    anchor = (
        "    if (props_dev->has_simdgroup_mm && ggml_metal_op_mul_mat_use_mma(op)) {"
    )
    src[HOST] = replace_once(
        src[HOST],
        anchor,
        """
    if (mp_direct_mask && op->src[1]->type == GGML_TYPE_F32 &&
        op->src[1]->ne[1] >= 2 && op->src[1]->ne[1] <= 8 &&
        op->src[1]->ne[2] == 1 && op->src[1]->ne[3] == 1) {
        const auto type = op->src[0]->type;
        if (((mp_direct_mask & 1) && type == GGML_TYPE_Q5_K) ||
            ((mp_direct_mask & 2) && type == GGML_TYPE_Q8_0) ||
            ((mp_direct_mask & 4) && type == GGML_TYPE_Q6_K) ||
            ((mp_direct_mask & 8) && type == GGML_TYPE_BF16) ||
            ((mp_direct_mask & 16) && type == GGML_TYPE_F32)) {
            return ggml_metal_op_mul_mat_mv(ctx, idx);
        }
    }

"""
        + anchor,
    )
    return src


if __name__ == "__main__":
    build_variants(("diagnostic",), build_replay.HASHES, patch_sources)

"""Share the exact FULL fusion decision within one Metal node encoding."""

from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "fusionMemo")

# One owner per command encoder, including concurrent chunks. A null pointer
# with count 1 is an evaluated miss. Only count 0 means no full lookup yet.
SLOT = """
    struct mp_match_slot {
        int node = -1;
        int count = 0;
        const ggml_metal_fusion * match = nullptr;
    };
    mutable mp_match_slot mp_full;
"""
LOOKUP = """        if (mode == GGML_METAL_FUSION_FULL && i0 == mp_full.node) {
            if (mp_full.count == 0) {
                mp_full.match = ggml_metal_fusion_next(
                        gf, idxs.data(), (int) idxs.size(), i0, mode, &mp_full.count);
            }
            *n_out = mp_full.count;
            return mp_full.match;
        }
"""
CALL = "    int res = ggml_metal_op_encode_impl(ctx, idx);"
SCOPED_CALL = """    ctx->mp_full.node = idx;
""" + CALL + """
    ctx->mp_full = {};
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    host = src[HOST]
    anchor = "struct ggml_metal_op {"
    host = replace_once(host, anchor, anchor + SLOT)
    anchor = "        return ggml_metal_fusion_next(gf, idxs.data(), (int) idxs.size(), i0, mode, n_out);"
    host = replace_once(host, anchor, LOOKUP + anchor)
    src[HOST] = replace_once(host, CALL, SCOPED_CALL)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

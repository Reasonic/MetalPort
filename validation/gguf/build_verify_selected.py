"""Combine the tiled prompt copy and the four-column Q6_K output projection."""

from .build_tiled_copy import HASHES, patch_sources as tiled
from .build_verify_columns import apply, DEVICE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST


def patch_sources(raw, mode):
    if mode != "verified":
        raise ValueError(mode)
    src = apply(tiled(raw, "tile16"), "v4", ("q6_K",))
    # Limit this use to a large, complete vocabulary projection. A draft
    # step produces a single vector. Never mask target outputs.
    anchor = "(tsrc0 == GGML_TYPE_Q6_K) && ne11 >= 4"
    src[DEVICE] = replace_once(
        src[DEVICE],
        anchor,
        """(tsrc0 == GGML_TYPE_Q6_K) && ne00 >= 1024 && ne01 >= 8192 &&
        (op->flags & GGML_TENSOR_FLAG_OUTPUT) && strcmp(op->name, "result_output") == 0 &&
        ne11 >= 4""",
    )
    anchor = "        const int limit = args.mp_draft_rows;"
    src[HOST] = replace_once(
        src[HOST],
        anchor,
        r"""        if (op->src[0]->type == GGML_TYPE_Q6_K && nr1 == 4 && std::getenv("MP_TRACE_VERIFY")) {
            std::fprintf(stderr, "MP_Q6_TARGET %d %d %d %d\n", ne00, ne01, ne11, args.mp_draft_rows);
        }
"""
        + anchor,
    )
    return src


if __name__ == "__main__":
    build_variants(("verified",), HASHES, patch_sources)

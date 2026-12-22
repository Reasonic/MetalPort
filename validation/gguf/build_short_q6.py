"""Reuse four-column Q6_K matvec for short target verification blocks."""

from .build_decode_rows import DEVICE
from .build_prefill import HOST
from .build_moe import replace_once
from .build_verify_teams import HASHES as BASE
from .build_verify_routes import MV_PIPELINE

HEADER = "ggml-metal-device.h"
HASHES = {
    **BASE,
    HEADER: "e0d151c01dde4f5b3058ca499cfc93744d399bc6f3910242f9bb6d9767177124",
}


def apply(src):
    # Use the actual number of target outputs, determined by the graph builder.
    # Never infer a verification graph from the length of a prefill tail.
    name = "ggml_metal_library_get_pipeline_mul_mv"
    for file, signature in (
        (
            HEADER,
            name
            + "            (ggml_metal_library_t lib, const struct ggml_tensor * op)",
        ),
        (DEVICE, name + "(ggml_metal_library_t lib, const ggml_tensor * op)"),
    ):
        src[file] = replace_once(
            src[file], signature, signature[:-1] + ", int verify_width)"
        )
    src[HOST] = replace_once(
        src[HOST], name + "(lib, op);", name + "(lib, op, ctx->mp_verify_width);"
    )
    # Each lane keeps its original quantized K blocks. The vector shader
    # already preserves the 32-lane reduction independently per token.
    src[DEVICE] = replace_once(
        src[DEVICE],
        MV_PIPELINE,
        """
    if (verify_width == ne11 && (ne11 == 4 || ne11 == 8) &&
        op->op == GGML_OP_MUL_MAT && tsrc0 == GGML_TYPE_Q6_K && tsrc1 == GGML_TYPE_F32 &&
        ne00 % 256 == 0 && ne01 >= 256 && ne01 % (nr0*nsg) == 0 &&
        ne12 == 1 && ne13 == 1 && nr1 == 1 && strcmp(suffix,"") == 0 &&
        ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
        op->src[1]->nb[0] == sizeof(float) && op->src[1]->nb[1] % sizeof(float) == 0) {
        nr1 = 4;
        suffix = "_tokens";
    }
"""
        + MV_PIPELINE,
    )
    return src

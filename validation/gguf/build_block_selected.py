"""Compare the paired verifier to a complete routed block and pitched Q5 tiles."""

from .build_down_rows import HASHES, patch_sources as block
from .build_dense_pitch import pad
from .build_glu_attention import TRACE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

PITCH = 72
MODES = ("eight", "selected")

# Record one line per four-token down call in BOTH server builds. The
# per-fusion trace remains available to the untimed audit and the probe.
DOWN = r"""
        if (op->src[0]->type == GGML_TYPE_Q4_K && ne21 == 4 && ne20 == 8 &&
            std::getenv("MP_TRACE_VERIFY")) {
            std::fprintf(stderr, "MP_DOWN_STEP %d %d %d %d\n", ne00, ne01, nr0, int(ctx->mp_since_down));
            ctx->mp_since_down = false;
        }
"""

DENSE = r"""
        if (paired && std::getenv("MP_TRACE_VERIFY")) {
            std::fprintf(stderr, "MP_DENSE_STEP %d %d %d %zu\n", ne00, ne01, ne11, smem);
        }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return compose(raw, expert=mode == "selected", dense=mode == "selected")


def compose(raw, *, expert, dense):
    src = block(raw, "pair4" if expert else "eight")
    if dense:
        pad(src, PITCH)
    if expert:
        src[HOST] = replace_once(
            src[HOST],
            'if (std::getenv("MP_TRACE_VERIFY")) std::fprintf(stderr, "MP_SHORT_GLU',
            'ctx->mp_since_down = true;\n                if (!std::getenv("MP_TRACE_COPY") && std::getenv("MP_TRACE_VERIFY")) std::fprintf(stderr, "MP_SHORT_GLU',
        )
    host = replace_once(
        src[HOST],
        "    int mp_verify_width = 0;",
        "    bool mp_since_down = false;\n    int mp_verify_width = 0;",
    )
    for region, anchor, extra in (
        (
            "        const bool mp_packed = use_sparse",
            "        const int32_t ns10 = nb11_attn/nb10_attn;",
            TRACE,
        ),
        (
            "        const bool paired = props_dev->has_tensor",
            "        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);",
            DENSE,
        ),
        (
            "static int ggml_metal_op_mul_mat_id_impl(",
            "        ggml_metal_kargs_mul_mv_id args = {",
            DOWN,
        ),
    ):
        start = host.index(anchor, host.index(region))
        host = host[:start] + extra + host[start:]
    src[HOST] = host
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

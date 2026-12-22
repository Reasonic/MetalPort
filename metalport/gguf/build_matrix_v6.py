"""Build the b13044 fused control and paired dense and expert matrix kernels."""

from pathlib import Path
from textwrap import indent

from . import build_fusion_v5 as previous
from .build_moe import build_variants, replace_once
from .build_prefill import CONTEXT, HOST, instrument
from .build_prefill_v2 import MATMUL

HASHES = previous.HASHES


def patch_sources(original, mode):
    if mode not in ("fusion", "matrix", "diagnostic"):
        raise ValueError(mode)
    sources = previous.patch_sources(original, "fusion")
    if mode == "fusion":
        return sources

    # The extra 4 KiB is needed only for paired Q5_K tiles. The tensor
    # implementation has 64 weight rows, each containing 64 half values.
    anchor = "auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);"
    before, after = sources[HOST].split(anchor)
    start = "        const size_t smem = pipeline.smem;"
    pos = after.index(start)
    sources[HOST] = (
        before
        + anchor
        + after[:pos]
        + """        const bool paired = props_dev->has_tensor &&
                op->src[0]->type == GGML_TYPE_Q5_K && op->src[1]->type == GGML_TYPE_F32 &&
                ggml_prec_get_src(op, 1) != GGML_PREC_F32 && ne00 >= 512 && ne01 >= 128 && ne11 >= 256;
        const size_t smem = paired ? 64*64*sizeof(ggml_fp16_t) : pipeline.smem;"""
        + after[pos + len(start) :]
    )

    dense = Path(__file__).with_name("dense_pair.metal").read_text()
    expert = Path(__file__).with_name("expert_q4.metal").read_text()
    anchor = "    // Each lane produces 16 adjacent weights."
    shader = replace_once(
        sources[MATMUL], anchor, indent(dense, "    ") + "    else\n" + anchor
    )
    sources[MATMUL] = replace_once(
        shader,
        "            dequantize_func(src + k/256, (k%256)/16 + tiitg%2, pack);\n",
        indent(expert, "            "),
    )
    if mode == "diagnostic":
        sources[CONTEXT] = instrument(sources[CONTEXT])
    return sources


if __name__ == "__main__":
    build_variants(("fusion", "matrix", "diagnostic"), HASHES, patch_sources)

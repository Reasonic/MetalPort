"""Diagnosis only: the per-dispatch schedule check of build_t_prompt_order on profile's fastTileChain (candidate for the 15:45 freeze).

checkFast: no fault. The Break modes: Window (window attention beside the kernels that choose its rows), Streams (the INT8
projection and gate start without waiting for the residual update that writes their rows), Wait (every 200th wait is skipped).
"""
import hashlib
from pathlib import Path

from . import build_t_profile_final as fast
from . import build_t_prompt_order as order
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

SOURCES_SHA = "e7d815c16b53"
HASHES = {**fast.HASHES, **order.HASHES}
MODES = ("checkFast", "checkFastHead", "checkBreakWindow", "checkBreakStreams", "checkBreakWait")


def digest():
    names = fast.USED + ("build_t_profile_final.py", "build_t_prompt_order.py")
    return hashlib.sha256(b"".join(Path(__file__).with_name(f).read_bytes() for f in names)).hexdigest()[:12]


if SOURCES_SHA != digest():
    raise ImportError("A source changed: update SOURCES_SHA to " + digest())


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = fast.patch_sources(raw, "fastHeadChain" if mode == "checkFastHead" else "fastTileChain")
    host = src[HOST]
    if mode == "checkBreakWindow":
        host = order.cut(host, "    ggml_metal_encoder_set_pipeline(enc, pick);\n", "    ggml_metal_op_concurrency_reset(ctx);\n", "    ggml_metal_op_concurrency_reset(ctx); --mp_proof.epoch;   // hidden from the check only\n")
    if mode == "checkBreakStreams":
        mark = "        bool is_concurrent = ggml_metal_op_concurrency_check(ctx, node);\n"
        host = replace_once(host, mark, mark + "        if (node->op == GGML_OP_MUL_MAT && ctx->mp_eight_of(node->src[1])) is_concurrent = true;\n")
    src[HOST] = host
    return order.apply(src, "Wait" if mode == "checkBreakWait" else "")


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

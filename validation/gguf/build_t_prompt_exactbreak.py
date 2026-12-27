"""Diagnosis only: deliberate faults for the check of build_t_prompt_order in kernels that only finalExactChain runs.

Every wait stays on the GPU and is hidden from the check alone, so nothing can hang. The check must report what it protects:
List (experts beside the tile list and the FP16 inputs), Down (down product beside the gated product), Gate and Route (stage_gate
and stage_route_wide beside the kernels that unpack their weights). Wait really skips every 200th wait, as in the other builds.
"""
import hashlib
from pathlib import Path

from . import build_t_decode_final as final
from . import build_t_prompt_order as order
from .build_moe import build_variants
from .build_prefill import HOST

ORDER_SHA = "39a48ee4831b"   # the checker of the clean runs 132605 and 133108
HASHES = order.HASHES
RESET, BARRIER = "ggml_metal_op_concurrency_reset(ctx);\n", "ggml_metal_encoder_memory_barrier(enc);\n"
CUTS = {
    "exactBreakList": ("        // this barrier is always needed because the next kernel has to wait for the id maps to be computed\n", RESET),
    "exactBreakDown": ("                ctx->count_fusions(pair);\n                if (next_down) {\n", RESET),
    "exactBreakGate": ('auto expand = get("kernel_mp_stage_gate_expand")', BARRIER),
    "exactBreakRoute": ('auto expand = get("kernel_mp_stage_route_expand")', BARRIER),
}
MODES = (*CUTS, "exactBreakWait")
if hashlib.sha256(Path(order.__file__).read_bytes()).hexdigest()[:12] != ORDER_SHA:
    raise ImportError("The checker changed")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = final.patch_sources(raw, "finalExactChain")
    if mode in CUTS:
        start, wait = CUTS[mode]
        src[HOST] = order.cut(src[HOST], start, wait, wait.replace("\n", " --mp_proof.epoch;\n"))
    return order.apply(src, "Wait" if mode == "exactBreakWait" else "")


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Compute the final RMS reduction once per wide residual row."""
from . import build_proof
from .build_fusion_v5 import NORM
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES

MODES = ("control", "scaleBroadcast")
ORIGINAL = """    const float total = simd_sum(lane < width/32 ? partial[lane] : 0.0f);
    const float scale = 1.0f/sqrt(total/(4*width) + eps);"""
# Separate storage prevents any alias with the input to the reduction.
SHARED = """    threadgroup float shared_scale;
    float scale;
    if (width >= 256) {
        if (group == 0) {
            const float total = simd_sum(lane < width/32 ? partial[lane] : 0.0f);
            if (lane == 0) shared_scale = 1.0f/sqrt(total/(4*width) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scale = shared_scale;
    } else {
        const float total = simd_sum(lane < width/32 ? partial[lane] : 0.0f);
        scale = 1.0f/sqrt(total/(4*width) + eps);
    }"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "scaleBroadcast":
        src[NORM] = replace_once(src[NORM], ORIGINAL, SHARED)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

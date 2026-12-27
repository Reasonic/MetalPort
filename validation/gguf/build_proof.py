"""Independent structural tests on the measured long-block lab baseline."""

from . import build_long_gate, build_component_trace, build_attention_pipeline
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("control", "traceDiscovery", "proofKeyGather")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_long_gate.patch_sources(raw, "longGateLaunch")
    if mode == "traceDiscovery":
        return build_component_trace.instrument(src)
    if mode == "proofKeyGather":
        # Fetch distinct selected keys before reducing either. Preserve mask
        # order, dot products, softmax and the scalar tail for an odd count.
        return build_attention_pipeline.apply(src, "keypair")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

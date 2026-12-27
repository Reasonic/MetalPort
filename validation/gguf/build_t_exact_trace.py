"""Component trace on top of t_decode_final:finalExactChain (exactTrace) or t_exact_prompt:exactAllRelease (allTrace), sampling every prompt piece of the second pass. Diagnostic only."""
from . import build_component_trace as trace
from . import build_t_decode_final as final
from . import build_t_exact_prompt as exact
from .build_fusion_v5 import TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import CONTEXT

OWN = "\n// The first of these folds only.\nint mp_fusion_one("
MODES = ("exactTrace", "allTrace")
HASHES = exact.HASHES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = final.patch_sources(raw, "finalExactChain") if mode == "exactTrace" else exact.patch_sources(raw, "exactAllRelease")
    # prompt's own copy of the span function would confuse the patcher: put it back afterwards.
    src[TABLE], own, tail = src[TABLE].partition(OWN)
    src = trace.instrument(src)
    src[TABLE] += own + tail
    # First pass warms up pipelines: 4 pieces of 4,096 at 16K. Sample the next 4.
    src[CONTEXT] = replace_once(src[CONTEXT], "const bool sample=kind && index<=8 && index%2==0;",
                                "const bool sample=kind==3 && index>4 && index<=8;")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Component trace on top of t_expert_any:expertAny, sampling every prompt chunk of the second pass. Diagnostic only."""
from . import build_component_trace as trace
from . import build_t_expert_any as any_count
from .build_moe import build_variants, replace_once
from .build_prefill import CONTEXT

MODES = ("anyTrace",)
HASHES = any_count.HASHES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = trace.instrument(any_count.patch_sources(raw, "expertAny"))
    # First pass warms up pipelines and INT8 copies: 4 chunks of 4,096 at 16K. Sample the next 4.
    src[CONTEXT] = replace_once(src[CONTEXT], "const bool sample=kind && index<=8 && index%2==0;",
                                "const bool sample=kind==3 && index>4 && index<=8;")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

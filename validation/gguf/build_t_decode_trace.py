"""Component trace on top of exactStack, for draft steps and short verification graphs. Diagnostic only."""
from . import build_component_trace, build_exact_stack
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("decodeTrace",)


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return build_component_trace.instrument(build_exact_stack.patch_sources(raw, "exactStack"))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Component trace on top of t_expert_best:expertBestHalf. Diagnostic only: splitting changes the timing."""
from . import build_component_trace as trace
from . import build_t_expert_best as best
from .build_moe import build_variants

MODES = ("expertTrace",)
HASHES = best.HASHES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return trace.instrument(best.patch_sources(raw, "expertBestHalf"))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Component trace on top of t_decode_release:fastTileChain, sampling every prompt piece of the second pass. Diagnostic only, needs the matching untraced time beside it."""
from . import build_component_trace as trace
from . import build_t_decode_release as release
from .build_fusion_v5 import TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import CONTEXT

OWN = "\n// The first of these folds only.\nint mp_fusion_one("
MODES = ("fastTrace",)
HASHES = release.HASHES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = release.patch_sources(raw, "fastTileChain")
    src[TABLE], own, tail = src[TABLE].partition(OWN)
    src = trace.instrument(src)
    src[TABLE] += own + tail
    src[CONTEXT] = replace_once(src[CONTEXT], "const bool sample=kind && index<=8 && index%2==0;",
                                "const bool sample=kind==3 && index>4 && index<=8;")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Untuned probe: use the stock dense attention kernel on prompts up to MP_DENSE_KEYS cache rows."""
from . import build_exact_stack as parent
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

MODES = ("denseProbe",)
HASHES = parent.HASHES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = parent.patch_sources(raw, "exactStack")
    mark = "    // bound the size of the index lists\n"
    src[HOST] = replace_once(src[HOST], mark, """    static const int mp_dense = std::getenv("MP_DENSE_KEYS") ? atoi(std::getenv("MP_DENSE_KEYS")) : 0;
    if (op->src[0]->ne[1] >= 256 && op->src[1]->ne[1] <= mp_dense) {
        return 0;
    }

""" + mark)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

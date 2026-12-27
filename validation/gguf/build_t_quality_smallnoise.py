"""Rounding noise baseline for generation. NOT exact and not meant for use: exactStack with the
attention scale moved by one FP32 step in graphs of 1 to 8 tokens only. Prompts stay exact."""
from . import build_exact_stack as parent
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

MODES = ("noiseCheck",)
HASHES = parent.HASHES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = parent.patch_sources(raw, "exactStack")
    mark = "    memcpy(&scale,         ((const int32_t *) op->op_params) + 0, sizeof(scale));\n"
    src[HOST] = "#include <cmath>\n" + replace_once(src[HOST], mark, mark + "    if (op->src[0]->ne[1] <= 8) scale = std::nextafter(scale, 1.0f);\n")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Rounding noise baseline. NOT exact and not meant for use: exactStack with the prompt
attention scale moved by a hair, to see how far any harmless change moves the output.

noiseUlp moves it by one FP32 step (1.2e-7), noiseHalf by half a rounding step of
half precision (4.9e-4). Batches under 256 queries are untouched.
"""
from . import build_exact_stack as parent
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

STEPS = {"noiseUlp": "std::nextafter(scale, 1.0f)", "noiseHalf": "scale*(1 + 1/2048.0f)"}
MODES = tuple(STEPS)
HASHES = parent.HASHES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = parent.patch_sources(raw, "exactStack")
    mark = "    memcpy(&scale,         ((const int32_t *) op->op_params) + 0, sizeof(scale));\n"
    host = replace_once(src[HOST], mark, mark + f"    if (op->src[0]->ne[1] >= 256) scale = {STEPS[mode]};\n")
    src[HOST] = host if "#include <cmath>" in host else "#include <cmath>\n" + host
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

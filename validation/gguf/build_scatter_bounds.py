"""Portable coordinates for the compact down output on MPP without get_mask()."""
from . import build_register_scatter as original
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL

HASHES = original.HASHES
MODES = ("control", "scatterBounds")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return original.patch_sources(raw, mode)
    src = original.patch_sources(raw, "registerScatter")
    for i in range(4):
        old = original.scatter(i)
        new = replace_once(old, f"                if (!sum{i}.get_mask(slot)) continue;\n", "")
        new = replace_once(new, "if (r < count", "if (uint(xy[1]) < 16u && r < count")
        src[MATMUL] = replace_once(src[MATMUL], old, new)
    src[original.DEVICE] = src[original.DEVICE].replace("registerScatter-compile.txt", "scatterBounds-compile.txt")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

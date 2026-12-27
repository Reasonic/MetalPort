"""Repair the invalid unroll pragmas in mapOnce without altering route logic."""
from . import build_map_once as original
from .build_moe import build_variants, replace_once
from .build_register_check import DEVICE, ERROR, HASHES as DIAGNOSTIC

HASHES = {**original.HASHES, DEVICE: DIAGNOSTIC[DEVICE]}
MODES = ("control", "mapTickets")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return original.patch_sources(raw, mode)
    src = original.patch_sources(raw, "mapOnce")
    shader = original.SHADER.replace("#pragma unroll full", "#pragma unroll")
    src[original.MAP] = replace_once(src[original.MAP], original.SHADER, shader)
    for marker in ("lib = [device newLibraryWithSource:src options:options error:&error];",
                   "library = [device newLibraryWithSource:src options:options error:&error];"):
        src[DEVICE] = replace_once(src[DEVICE], marker, marker + ERROR.replace("registerCheck", mode))
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

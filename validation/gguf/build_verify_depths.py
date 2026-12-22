"""Compare baseline, single-block and general Q6_K verification."""

from .build_engine import patch_sources as original, short_q6_sources
from .build_decode_rows import DEVICE
from .build_short_q6 import HASHES
from .build_moe import replace_once, build_variants

MODES = ("baseline", "short", "all")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError("Unknown depth experiment")
    if mode == "baseline":
        return original(raw, "q5four")
    src = short_q6_sources(raw, "q5four")
    if mode == "short":
        src[DEVICE] = replace_once(
            src[DEVICE],
            "ne00 % 256 == 0 && ne01 >= 256 && ne01 % (nr0*nsg) == 0",
            "ne00 == 256 && ne01 >= 2048 && ne01 % (nr0*nsg) == 0",
        )
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

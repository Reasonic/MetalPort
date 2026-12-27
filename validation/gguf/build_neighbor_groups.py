"""Vary Q6 threadgroup width without changing the adjacent-lane shader."""

from . import build_neighbor_plan, build_q6_neighbors
from .build_decode_rows import DEVICE
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES

# Both source schedules used as controls tie row count to SIMD group count.
# Hold the row count at two and vary only the number of cooperating groups.
WIDTHS = {"pair2g1": 1, "pair2g4": 4, "plan2g1": 1, "plan2g4": 4}
MODES = ("control", *WIDTHS)


def change_width(host, groups):
    if groups not in (1, 4):
        raise ValueError(groups)
    marker = '        suffix = "_tokens_halves";'
    if host.count(marker) != 1:
        raise ValueError("Expected one single-block Q6 dispatch")
    end = host.index(marker)
    start = host.rindex("    if (verify_width == ne11", 0, end)
    guard = host[start:end]
    if "ne00 == 256 &&" not in guard or "tsrc0 == GGML_TYPE_Q6_K" not in guard:
        raise ValueError("Expected Q6_K single-block input")
    # Keep the old four-row minimum alignment even with one group. The
    # four-group variant must have a whole eight-row tile to avoid a tail.
    guard = replace_once(guard, "ne01 % 4 == 0", f"ne01 % {max(4, 2 * groups)} == 0")
    guard = replace_once(guard, "nr0 = 2;\n        nsg = 2;",
                         f"nr0 = 2;\n        nsg = {groups};")
    return host[:start] + guard + host[end:]


def patch_sources(raw, mode):
    if mode == "control":
        return build_q6_neighbors.patch_sources(raw, mode)
    if mode not in WIDTHS:
        raise ValueError(mode)
    if mode.startswith("plan"):
        src = build_neighbor_plan.patch_sources(raw, "neighborPlan2")
    else:
        src = build_q6_neighbors.patch_sources(raw, "neighborPair2")
    src[DEVICE] = change_width(src[DEVICE], WIDTHS[mode])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

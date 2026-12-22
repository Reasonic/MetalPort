"""Vary tile order and double-buffer Q5_K weights without changing dot products."""

from . import build_stage_v10 as staged
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

MODES = ("staged", "strip2", "strip4", "strip8", "strip16", "pingpong")
HASHES = staged.previous.HASHES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    s = staged.patch_sources(raw, "staged")
    if mode.startswith("strip"):
        width = int(mode[5:])
        # Keep a small stripe of token tiles resident while streaming weights.
        # The final stripe can be shorter. Each output tile has one writer.
        s[MATMUL] = replace_once(
            s[MATMUL],
            """            ra = (slot % mt)*NRA;
            rb = (slot / mt)*NRB;""",
            f"""            const uint stripe = min({width}u, nt);
            const uint first = (slot / mt / stripe)*stripe;
            const uint local = slot - first*mt;
            const uint span = min(stripe, nt - first);
            ra = (local / span)*NRA;
            rb = (first + local % span)*NRB;""",
        )
    if mode == "pingpong":
        # Each barrier also protects reads from the previous iteration,
        # because that buffer is not reused until the following iteration.
        s[HOST] = replace_once(
            s[HOST], "smem = paired ? 64*64*", "smem = paired ? 2*64*64*"
        )
        s[MATMUL] = replace_once(
            s[MATMUL],
            """                threadgroup_barrier(mem_flags::mem_threadgroup);
                *(threadgroup SA_4x4 *)(sa + pos) = tiles[0];
                *(threadgroup SA_4x4 *)(sa + pos + 32) = tiles[1];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto weights = tensor(sa, dextents<int, 2>(64, NRA));""",
            """                threadgroup SA * page = sa + (part64 & 1)*64*NRA;
                *(threadgroup SA_4x4 *)(page + pos) = tiles[0];
                *(threadgroup SA_4x4 *)(page + pos + 32) = tiles[1];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto weights = tensor(page, dextents<int, 2>(64, NRA));""",
        )
    return s


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

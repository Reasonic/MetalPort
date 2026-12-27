"""Coordinate Q5_K weight reads across adjacent token pairs in a verification graph."""

from .build_decode_rows import MV
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES
from .build_verify_q5 import schedule

MODES = (
    "control",
    "pair4",
    "sibling",
    "sibling2",
    "reorder",
    "reorder2",
    "reorder4",
    "bands",
)
EXPANDED = ("control", "reorder4", "eight", "quad1", "quad2", "quad4", "quad8")


def apply(src, mode):
    if mode not in MODES + EXPANDED:
        raise ValueError(mode)
    if mode == "control":
        return src
    rows = {"eight": 8, "sibling2": 2, "reorder2": 2}.get(mode, 4)
    if mode.startswith("quad"):
        rows = int(mode[-1])
    schedule(src, rows, 4 if mode.startswith("quad") else 2)
    if mode == "pair4":
        return src
    s = src[MV]
    start = s.index("void kernel_mul_mv_q5_K_f32_reuse_impl(")
    end = s.index("\n}", start)
    body = s[start:end]
    # Keep the original grid size. Pair adjacent SIMD groups on the same
    # weight rows. Each group computes a disjoint pair of output columns.
    if mode in ("sibling", "sibling2", "reorder", "reorder2", "bands"):
        body = replace_once(
            body, "const int r1 = tgpig.y*2;", "const int r1 = (tgpig.y/2)*4 + sgitg*2;"
        )
        body = replace_once(
            body, "(r0 * NSG + sgitg) * nr0", "(r0 * NSG + tgpig.y%2) * nr0"
        )
    if mode.startswith(("reorder", "quad")) or mode == "eight":
        # Coalesce consecutive segments of one K block. Undo the permutation
        # before simd_sum so the reduction tree sees the original lane order.
        body = replace_once(
            body, "const short tid = tiisg/4;", "const short tid = tiisg%8;"
        )
        body = replace_once(
            body, "const short ix  = tiisg%4;", "const short ix  = tiisg/8;"
        )
        body = replace_once(
            body,
            "simd_sum(sumf[row])",
            "simd_sum(simd_shuffle(sumf[row],ushort(tiisg/4 + 8*(tiisg%4))))",
        )
    if mode == "bands":
        # Distribute the block load over the nearest four lanes instead.
        body = replace_once(
            body,
            "const short tid = tiisg/4;",
            "const short tid = (tiisg/16)*4 + tiisg%4;",
        )
        body = replace_once(
            body, "const short ix  = tiisg%4;", "const short ix  = (tiisg/4)%4;"
        )
        body = replace_once(
            body,
            "simd_sum(sumf[row])",
            "simd_sum(simd_shuffle(sumf[row],ushort((tiisg/16)*16 + 4*(tiisg%4) + (tiisg/4)%4)))",
        )
    src[MV] = s[:start] + body + s[end:]
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants((*MODES, *EXPANDED[2:]), HASHES, patch_sources)

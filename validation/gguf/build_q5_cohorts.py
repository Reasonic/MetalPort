"""Place scalar Q5 verification columns on the same rows in a threadgroup."""

from .build_decode_rows import DEVICE, MV
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES
from .build_verify_q5 import schedule

GROUPS = {"cohort2": 2, "cohort4": 4}
MODES = ("control", *GROUPS)


def apply(src, mode):
    if mode not in GROUPS:
        raise ValueError(mode)
    groups = GROUPS[mode]
    # One output column per SIMD group, as in the default. Exchange the
    # low tile bits of the column with the group index. All SIMD groups now
    # read identical weight addresses without extra barriers or scratch.
    schedule(src, rows=4, cols=1)
    shader = src[MV]
    start = shader.index("void kernel_mul_mv_q5_K_f32_reuse_impl(")
    end = shader.index("\n}", start)
    body = shader[start:end]
    body = replace_once(body, "const int r1 = tgpig.y;",
                        "const int r1 = (tgpig.y / NSG) * NSG + sgitg;")
    body = replace_once(body, "(r0 * NSG + sgitg) * nr0",
                        "(r0 * NSG + int(tgpig.y % NSG)) * nr0")
    src[MV] = shader[:start] + body + shader[end:]
    # Only dispatch on complete row and column tiles. A miss retains the
    # engine's earlier selection, including its original four-row team.
    host = src[DEVICE]
    end = host.index('suffix = "_reuse";')
    start = host.rindex("    if (verify_width == ne11", 0, end)
    guard = replace_once(host[start:end], "ne01 % (4*2) == 0",
                         f"ne01 % (4*{groups}) == 0 && ne11 % {groups} == 0")
    guard = replace_once(guard, "nsg = 2;", f"nsg = {groups};")
    src[DEVICE] = host[:start] + guard + host[end:]
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    if mode not in MODES:
        raise ValueError(mode)
    src = shared_sources(raw, "q5four")
    return src if mode == "control" else apply(src, mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

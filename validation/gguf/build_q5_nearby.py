"""Pair independent scalar Q5 verification tokens without touching arithmetic."""
from . import build_impact
from .build_decode_rows import DEVICE, MV
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES

MODES = ("control", "np2nearTokens")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_impact.patch_sources(raw, "control")
    if mode == "control":
        return src
    # Require the pinned four-column, two-group host selection. Change only
    # the team wrapper. Every token keeps its original K path and lane order.
    host = src[DEVICE]
    end = host.index('suffix = "_team";')
    route = host[host.rindex("if (op->op == GGML_OP_MUL_MAT", 0, end):end]
    if not all(k in route for k in ("GGML_TYPE_Q5_K", "ne11 == 4", "nr1 == 1",
                                    "nr0 = 4;", "nsg = 2;", "ne01 % 8 == 0")):
        raise ValueError("Unexpected Q5 verification grid")
    shader = src[MV]
    a = shader.index("kernel void kernel_mul_mv_q5_K_f32_team(")
    b = shader.index("\n}", a)
    body = shader[a:b]
    marker = "    kernel_mul_mv_q5_K_f32_impl<4,"
    # Swap the low token bit and group index. Two groups within a workgroup
    # now consume the same four weight rows, each with a distinct activation.
    body = replace_once(body, marker, """    const ushort row_side = ushort(tgpig.y & 1u);
    const uint3 tile = uint3(tgpig.x, (tgpig.y & ~1u) + uint(sgitg), tgpig.z);
""" + marker)
    body = replace_once(body, "nullptr, tgpig, tiisg, sgitg);",
                        "nullptr, tile, tiisg, row_side);")
    src[MV] = shader[:a] + body + shader[b:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

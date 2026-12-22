"""Schedule short dense projections by shape, with unchanged per-lane reductions."""

from .build_engine import patch_sources as engine
from .build_decode_rows import DEVICE, MV
from .build_verify_teams import HASHES
from .build_moe import build_variants, replace_once
from .build_verify_routes import MV_PIPELINE

MODES = ("baseline", "adjacent", "quad", "pair", "narrow", "wide")


def q5(src, rows, groups, team):
    # Keep the grid size. Transpose the token coordinate into the fast
    # dimension so four simultaneous columns read the same weight rows.
    shader = src[MV]
    name = "kernel_mul_mv_q5_K_f32_team"
    start = shader.index(f'[[host_name("{name}")]]')
    end = shader.index("\n}", start)
    wrap = shader[start:end]
    anchor = "    kernel_mul_mv_q5_K_f32_impl<4,"
    remap = f"""
    const uint linear = tgpig.y*(args.ne01/{rows * groups}) + tgpig.x;
"""
    if team:
        remap += """
    tgpig.x = linear/4;
    tgpig.y = sgitg;
    sgitg = linear%4;
"""
    else:
        remap += """
    tgpig.x = linear/4;
    tgpig.y = linear%4;
"""
    wrap = replace_once(wrap, anchor, remap + anchor.replace("<4,", f"<{rows},"))
    src[MV] = shader[:start] + wrap + shader[end:]
    src[DEVICE] = replace_once(
        src[DEVICE],
        "ne01 % 8 == 0 && ne11 == 4 &&",
        f"ne01 % {rows * groups} == 0 && ne11 == 4 &&",
    )
    src[DEVICE] = replace_once(
        src[DEVICE],
        'nr0 = 4;\n        nsg = 2;\n        suffix = "_team";',
        f'nr0 = {rows};\n        nsg = {groups};\n        suffix = "_team";',
    )


def q6(src, rows, groups):
    shader = src[MV]
    name = "kernel_mul_mv_q6_K_f32_tokens"
    i = shader.index(f'[[host_name("{name}")]]')
    end = shader.index("\n}", i) + 2
    original = shader[i:end]
    wrap = original.replace(name + '"', name + '_short"').replace(
        name + "(", name + "_short("
    )
    wrap = replace_once(wrap, "<N_R0_Q6_K,", f"<{rows},")
    a = wrap.index("    if (args.mp_draft_rows > 0)")
    b = wrap.index("    kernel_mul_mv_q6_K_f32_tokens_impl", a)
    wrap = wrap[:a] + wrap[b:]
    src[MV] = shader[:end] + "\n" + wrap + shader[end:]
    src[DEVICE] = replace_once(
        src[DEVICE],
        MV_PIPELINE,
        f"""
    if (op->op == GGML_OP_MUL_MAT && tsrc0 == GGML_TYPE_Q6_K && tsrc1 == GGML_TYPE_F32 &&
        ne00 == 256 && ne01 >= 1024 && ne01 % {rows * groups} == 0 &&
        (ne11 == 4 || ne11 == 8) && ne12 == 1 && ne13 == 1 && nr1 == 1 &&
        ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
        op->src[1]->nb[1]%sizeof(float) == 0 && strcmp(suffix,"") == 0) {{
        nr0 = {rows};
        nsg = {groups};
        nr1 = 4;
        suffix = "_tokens_short";
    }}
"""
        + MV_PIPELINE,
    )


def patch_sources(raw, mode):
    src = engine(raw, "q5four")
    if mode == "baseline":
        return src
    if mode not in MODES:
        raise ValueError(mode)
    rows, groups, team, short, sg = {
        "adjacent": (4, 2, False, 2, 2),
        "quad": (4, 4, True, 1, 2),
        "pair": (2, 4, True, 2, 4),
        "narrow": (1, 4, True, 1, 4),
        "wide": (4, 4, False, 4, 2),
    }[mode]
    q5(src, rows, groups, team)
    q6(src, short, sg)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Change independent row counts and SIMD group counts on four-token verification."""

from .build_block_selected import HASHES, compose
from .build_decode_rows import DEVICE, MV
from .build_moe import build_variants, replace_once
from .build_verify_routes import MV_PIPELINE

# Keep the original per-lane K traversal, precision and SIMD reduction.
SCHEDULES = {
    "q5two": ("q5_K", 2, 2),
    "q5four": ("q5_K", 4, 2),
    "q5team": ("q5_K", 1, 4),
    "q6one": ("q6_K", 1, 2),
    "q6four": ("q6_K", 4, 2),
    "q6team": ("q6_K", 2, 4),
    "q6solo": ("q6_K", 2, 1),
}
MODES = ("expert", *SCHEDULES)


def apply(src, mode):
    kind, rows, groups = SCHEDULES[mode]
    q6 = kind == "q6_K"
    suffix = "_tokens" if q6 else ""
    name = f"kernel_mul_mv_{kind}_f32" + suffix
    shader = src[MV]
    start = shader.index(f'[[host_name("{name}")]]')
    wrapper = shader[start : shader.index("\n}", start) + 2]
    clone = wrapper.replace(name + '"', name + '_team"').replace(
        name + "(", name + "_team("
    )
    clone = replace_once(clone, f"<N_R0_{kind.upper()},", f"<{rows},")
    if q6:
        # The four-column target has no draft mask and cannot take the
        # single-column draft fast path.
        a = clone.index("    if (args.mp_draft_rows > 0)")
        b = clone.index("    kernel_mul_mv_q6_K_f32_tokens_impl", a)
        clone = clone[:a] + clone[b:]
    src[MV] = replace_once(shader, wrapper, wrapper + "\n" + clone)
    anchor = MV_PIPELINE
    src[DEVICE] = replace_once(
        src[DEVICE],
        anchor,
        f"""
    if (op->op == GGML_OP_MUL_MAT && tsrc0 == GGML_TYPE_{kind.upper()} && tsrc1 == GGML_TYPE_F32 &&
        ne00 >= 1024 && ne01 >= 8192 && ne01 % {rows * groups} == 0 && ne11 == 4 &&
        ne12 == 1 && ne13 == 1 && nr1 == {4 if q6 else 1} &&
        ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
        op->src[1]->nb[1]%sizeof(float) == 0 && strcmp(suffix,"{suffix}") == 0) {{
        nr0 = {rows};
        nsg = {groups};
        suffix = "{suffix}_team";
    }}
"""
        + anchor,
    )
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = compose(raw, expert=True, dense=False)
    return src if mode == "expert" else apply(src, mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

"""Vary independent rows per decode kernel without changing the K reductions."""

from .build_short_blocks import DEVICE, HASHES as BASE
from .build_moe import build_variants, replace_once
from . import build_vector

MV = "kernels/mul_mv.metal"
HASHES = {
    **BASE,
    MV: "5aea7772e52882485d0b5fe17ff5643419fbe8e703bda2c3e2e8ae4ac15c4036",
}
MODES = {
    "packed": {},
    "narrow": {"q6_K": 1, "q8_0": 1},
    "pair": {"q5_K": 2, "q6_K": 4, "q8_0": 4},
    "wide": {"q5_K": 4, "q6_K": 8, "q8_0": 8},
}


def tune(src, settings):
    anchor = '    snprintf(base, 256, "kernel_mul_mv_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);'
    for dtype, rows in settings.items():
        if dtype not in ("q5_K", "q6_K", "q8_0") or rows not in (1, 2, 4, 8):
            raise ValueError("Invalid row schedule")
        tag = dtype.upper()
        name = f"kernel_mul_mv_{dtype}_f32"
        shader = src[MV]
        start = shader.index(f'[[host_name("{name}")]]')
        wrapper = shader[start : shader.index("\n}", start) + 2]
        extra = wrapper.replace(name + '"', name + '_mp"').replace(
            name + "(", name + "_mp("
        )
        extra = replace_once(extra, f"<N_R0_{tag},", f"<{rows},")
        src[MV] = replace_once(shader, wrapper, wrapper + "\n" + extra)
        # Q8 shares the K reduction across the entire threadgroup. For K
        # quants each SIMD group writes an independent group of rows.
        tile = str(rows) if dtype == "q8_0" else f"({rows}*nsg)"
        alloc = "smem = 32*sizeof(float)*nr0;" if dtype == "q8_0" else ""
        change = f"""    if (tsrc0 == GGML_TYPE_{tag} && tsrc1 == GGML_TYPE_F32 &&
        ne11 == 1 && ne12 == 1 && ne13 == 1 && ne01 % {tile} == 0) {{
        nr0 = {rows};
        suffix = "_mp";
        {alloc}
    }}
"""
        src[DEVICE] = replace_once(src[DEVICE], anchor, change + anchor)
    return src


def patch_sources(raw, mode):
    return tune(build_vector.patch_sources(raw, "packed"), MODES[mode])


if __name__ == "__main__":
    build_variants(tuple(MODES), HASHES, patch_sources)

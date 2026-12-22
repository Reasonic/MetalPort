"""Keep both Q4_K half-warps occupied and share read-only down rows between tokens."""

from .build_decode_rows import DEVICE, MV
from .build_expert_banks import PAIR
from .build_gate_rows import HASHES, patch_sources as gates
from .build_moe import build_variants, replace_once
from .build_verify_routes import ID_PIPELINE

CONFIG = {
    f"{style}{n}": (style == "pair", n)
    for style in ("plain", "pair")
    for n in (2, 4, 8)
}
MODES = ("eight", "glu", *CONFIG)


def schedule(src, mode):
    paired, rows = CONFIG[mode]
    s = src[MV]
    start = s.index("kernel void kernel_mul_mv_id(")
    kernel = s[start : s.index("    disp_fn(", start)]
    kernel = replace_once(
        kernel,
        "kernel void kernel_mul_mv_id(",
        "kernel void kernel_mul_mv_id_q4_K_f32_down(",
    )
    if paired:
        anchor = "    const int iid1 = tgpig.z/args.nei0;"
        kernel = replace_once(kernel, anchor, PAIR + anchor)
    else:
        kernel = replace_once(
            kernel,
            "    const int iid1 =",
            "    const ushort lane_row = sgitg;\n    const int iid1 =",
        )
    # Unlike the general wrapper, clear a missing route only once.
    kernel = replace_once(
        kernel,
        "    if (i02 == -1) {",
        "    if (i02 == -1) {\n        if (tgpig.x != 0) return;",
    )
    src[MV] = (
        s
        + "\n"
        + kernel
        + f"""
    kernel_mul_mv_q4_K_f32_lanes<{rows}>(args0,src0_cur,src1_cur,dst_cur,shmem,tgpig,tiisg,lane_row);
}}
"""
    )
    src[DEVICE] = replace_once(
        src[DEVICE],
        ID_PIPELINE,
        f"""
    if (tsrc0 == GGML_TYPE_Q4_K && tsrc1 == GGML_TYPE_F32 && ne00 == 512 && nsg == 2 &&
        ne01 % {4 * rows} == 0 && ne11 == 8 && ne12 == 4 && ne13 == 1 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op) &&
        op->src[2]->type == GGML_TYPE_I32 && op->src[2]->ne[0] == 8 && op->src[2]->ne[1] == 4 &&
        op->src[2]->nb[0] == 4 && op->src[2]->nb[1]%4 == 0) {{
        nr0 = {2 * rows};
        suffix = "_down";
    }}
"""
        + ID_PIPELINE,
    )
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = gates(raw, "eight" if mode == "eight" else "interleave2")
    return schedule(src, mode) if mode in CONFIG else src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

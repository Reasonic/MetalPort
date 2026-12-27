"""Read a Q5_K block once for pairs of verification tokens."""

from .build_short_q6 import HASHES
from .build_decode_rows import DEVICE, MV
from .build_moe import replace_once, build_variants
from .build_verify_columns import vector_kernel
from .build_verify_routes import MV_PIPELINE

MODES = (
    "control",
    "pair1",
    "pair2",
    "pair4",
    "packed1",
    "packed2",
    "packed4",
    "scalar4",
)


def apply(src, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return src
    rows = int(mode[-1])
    cols = 1 if mode.startswith("scalar") else 2
    return schedule(src, rows, cols, packed=not mode.startswith("pair"))


def schedule(src, rows, cols, *, packed=False):
    if rows not in (1, 2, 4, 8) or cols not in (1, 2, 4) or (cols == 4 and packed):
        raise ValueError("Unsupported Q5 schedule")
    s = src[MV]
    name = "kernel_mul_mv_q5_K_f32"
    # A vector carries independent token accumulators. The weight
    # loop, per-token arithmetic and SIMD reduction come from b13044.
    if cols > 1:
        s = vector_kernel(s, "q5_K", cols)
        name += "_tokens"
    start = s.rindex("template<", 0, s.index("void " + name + "_impl("))
    end = s.index("\n}", s.index(f'[[host_name("{name}")]]')) + 2
    body = s[start:end].replace(name, "kernel_mul_mv_q5_K_f32_reuse")
    body = replace_once(body, "<N_R0_Q5_K,", f"<{rows},")
    if packed:
        # Negative controls only. Explicitly packed loads changed FP32
        # results on the M5. The engine builder never selects these modes.
        body = replace_once(
            body,
            "            float4 acc1 =" if cols == 1 else "            float2 acc1",
            """            const packed_uchar4 a0 = *(device const packed_uchar4 *)q1;
            const packed_uchar4 a1 = *(device const packed_uchar4 *)(q1+4);
            const packed_uchar4 b0 = *(device const packed_uchar4 *)q2;
            const packed_uchar4 b1 = *(device const packed_uchar4 *)(q2+4);
            const packed_uchar4 h0 = *(device const packed_uchar4 *)qh;
            const packed_uchar4 h1 = *(device const packed_uchar4 *)(qh+4);
            """
            + ("float4 acc1 =" if cols == 1 else "float2 acc1"),
        )
        for ptr, var in (("q1", "a"), ("q2", "b"), ("qh", "h")):
            body = body.replace(ptr + "[l]", f"(l<4 ? {var}0[l%4] : {var}1[l%4])")
    src[MV] = s[:end] + "\n" + body + s[end:]
    src[DEVICE] = replace_once(
        src[DEVICE],
        MV_PIPELINE,
        f"""
    if (verify_width == ne11 && (ne11 == 4 || ne11 == 8) &&
        op->op == GGML_OP_MUL_MAT && tsrc0 == GGML_TYPE_Q5_K && tsrc1 == GGML_TYPE_F32 &&
        ne00 >= 1024 && ne00 % 256 == 0 && ne01 >= 1024 && ne01 % ({rows}*2) == 0 &&
        ne12 == 1 && ne13 == 1 && nr1 == 1 &&
        (strcmp(suffix,"_team") == 0 || strcmp(suffix,"") == 0) &&
        ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
        op->src[1]->nb[0] == sizeof(float) && op->src[1]->nb[1] % sizeof(float) == 0) {{
        nr0 = {rows};
        nr1 = {cols};
        nsg = 2;
        suffix = "_reuse";
    }}
"""
        + MV_PIPELINE,
    )
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

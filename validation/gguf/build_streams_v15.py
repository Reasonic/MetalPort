"""Test activation reuse in the four-stream residual/RMS fusion."""

from . import build_stage_v10 as staged
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_fusion_v5 import NORM

MODES = ("staged", "pair", "quad", "pair_late", "quad_late")
HASHES = staged.previous.HASHES

STREAMS = """
    constexpr uint rows = ROWS;
    threadgroup float sums[rows][32];
    if (streams == 4) {
        // All streams belonging to a token share the projection. Keep
        // reduction order per row and never round the residual to half.
        const uint start = row*rows;
        const float4 shared_x = x[ulong(start/4)*width + col];
        float4 values[rows];
        FOR_UNROLL (short i = 0; i < rows; ++i) {
            const ulong dst = ulong(start+i)*width + col;
            const float4 v = shared_x*coefficients[start+i] + residual[dst];
            values[i] = v;
            EARLY_STORE
            const float part = simd_sum(dot(v,v));
            if (lane == 0) sums[i][group] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short i = 0; i < rows; ++i) {
            const float total = simd_sum(lane < width/32 ? sums[i][lane] : 0.0f);
            const float factor = 1.0f/sqrt(total/(4*width) + eps);
            const ulong dst = ulong(start+i)*width + col;
            LATE_STORE
            const uint j = (start+i)&(weight_rows-1);
            normalized[dst] = (values[i]*factor)*weight[j*width+col];
        }
        return;
    }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    s = staged.patch_sources(raw, "staged")
    if mode == "staged":
        return s
    rows = "2" if mode.startswith("pair") else "4"
    late = mode.endswith("late")
    statement = "updated[dst] = values[i];"
    shader = (
        STREAMS.replace("ROWS", rows)
        .replace("EARLY_STORE", "" if late else statement)
        .replace("LATE_STORE", statement if late else "")
    )
    key = "    const ulong pos = ulong(row)*width + col;"
    s[NORM] = replace_once(s[NORM], key, shader + key)
    grid = "enc, ggml_nrows(update), 1, 1, width, 1, 1);"
    s[HOST] = replace_once(
        s[HOST],
        grid,
        grid.replace(
            "ggml_nrows(update)", f"ggml_nrows(update)/(streams == 4 ? {rows} : 1)"
        ),
    )
    return s


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

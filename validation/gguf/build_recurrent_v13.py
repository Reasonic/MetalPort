"""Compare recurrent Metal schedules with the b13044 staged control."""

from . import build_vector as vector
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import DELTA

MODES = ("staged", "rows2", "rows8", "vector", "unroll", "prefetch")
HASHES = vector.HASHES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    s = vector.patch_sources(
        raw, "vector" if mode in ("vector", "unroll", "prefetch") else "staged"
    )
    if mode.startswith("rows"):
        width = int(mode[-1])
        tag = "ggml_get_op_params_i32(op, 0) == 1 && op->src[6] == nullptr ? 4 : 1;"
        s[HOST] = replace_once(s[HOST], tag, tag.replace("? 4", f"? {width}"))
        s[DELTA] = replace_once(
            s[DELTA], "constexpr int rows = 4;", f"constexpr int rows = {width};"
        )
    elif mode in ("unroll", "prefetch"):
        body = s[DELTA]
        loop = "        for (int t = 0; t < args.ne22; ++t) {"
        if mode == "unroll":
            body = replace_once(body, loop, "        #pragma unroll 2\n" + loop)
        if mode == "prefetch":
            a = body.index(loop)
            b = body.index("            float4 projections;", a)
            body = (
                body[:a]
                + """        float4 next_k = *(device const packed_float4 *)key;
        float4 next_q = *(device const packed_float4 *)query;
        float4 next_v = *(device const packed_float4 *)val;
        for (int t = 0; t < args.ne22; ++t) {
            const uint p = base + t*args.ne21;
            const float decay = exp(((device const float *)g)[p]);
            const float beta = ((device const float *)b)[p];
            const float4 kt = next_k, qt = next_q, values = next_v;
            if (t+1 < args.ne22) {
                next_k = *(device const packed_float4 *)(key + (t+1)*args.ns12);
                next_q = *(device const packed_float4 *)(query + (t+1)*args.ns02);
                next_v = *(device const packed_float4 *)(val + (t+1)*args.ns22);
            }
"""
                + body[b:]
            )
        s[DELTA] = body
    return s


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

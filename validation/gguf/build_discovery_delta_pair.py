"""Pair current score and next key reductions on long recurrent prompts."""

from . import build_long_gate
from .build_delta_broadcast import DELTA
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("control", "deltaTimePair")

PAIR = """        // Seed the first projection from the incoming (possibly replayed) state.
        float4 kt = *(device const packed_float4 *)key;
        float beta = ((device const float *)b)[base];
        const float decay0 = exp(((device const float *)g)[base]);
        float projected[rows];
        FOR_UNROLL (short r = 0; r < rows; ++r) {
            acc[r] *= decay0;
            float proj = 0;
            FOR_UNROLL (short j = 0; j < 4; ++j) proj += acc[r][j]*kt[j];
            projected[r] = simd_sum(proj);
        }
        for (int t = 0; t < args.ne22; ++t) {
            const bool more = t+1 < args.ne22;
            float4 kn = float4(0.0f);
            float decay = 0, bn = 0;
            if (more) {
                const uint p = base + (t+1)*args.ne21;
                decay = exp(((device const float *)g)[p]);
                bn = ((device const float *)b)[p];
                kn = *(device const packed_float4 *)(key + (t+1)*args.ns12);
            }
            const float4 qt = *(device const packed_float4 *)(query + t*args.ns02);
            FOR_UNROLL (short r = 0; r < rows; ++r) {
                const float residual = (val[t*args.ns22 + r] - projected[r])*beta;
                acc[r] += kt*residual;
                float score = 0;
                FOR_UNROLL (short j = 0; j < 4; ++j) score += acc[r][j]*qt[j];
                // Consume the current state before advancing. Leave the final
                // state untouched for the caller even when the tail is odd.
                float proj = 0;
                if (more) {
                    acc[r] *= decay;
                    FOR_UNROLL (short j = 0; j < 4; ++j) proj += acc[r][j]*kn[j];
                }
                const float2 pair = simd_sum(float2(score, proj));
                projected[r] = pair.y;
                if (tx == 0) y[t*args.ne21*S_v + r] = pair.x*scale;
            }
            beta = bn;
            kt = kn;
        }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_long_gate.patch_sources(raw, "longGateLaunch")
    if mode == "control":
        return src
    shader = src[DELTA]
    begin = shader.index(
        "        float next_decay=", shader.index("if (args.ne22 >= 1024)")
    )
    end = shader.index(
        "        } else {\n        for (int t = 0; t < args.ne22;", begin
    )
    if shader[begin:end].count("simd_sum(") != 2:
        raise ValueError("Unexpected long recurrent reduction")
    src[DELTA] = shader[:begin] + PAIR + shader[end:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

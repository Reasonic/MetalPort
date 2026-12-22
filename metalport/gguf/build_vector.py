"""Four-row recurrent updates with packed loads and stores on Metal."""

from . import build_stage_v10 as staged
from .build_prefill_v2 import DELTA

VARIANTS = ("packed", "staged", "vector")
HASHES = staged.previous.HASHES

# Preserve the scalar reduction and K order. Load all four adjacent
# residuals together and publish the scores with one packed vector store.
VECTOR = """            const float4 values = *(device const packed_float4 *)(val + t*args.ns22);
            float4 projections;
            FOR_UNROLL (short r = 0; r < rows; ++r) {
                acc[r] *= decay;
                float proj = 0;
                FOR_UNROLL (short j = 0; j < 4; ++j) proj += acc[r][j]*kt[j];
                projections[r] = simd_sum(proj);
            }
            const float4 residuals = (values - projections)*beta;
            float4 scores;
            FOR_UNROLL (short r = 0; r < rows; ++r) {
                acc[r] += kt*residuals[r];
                float score = 0;
                FOR_UNROLL (short j = 0; j < 4; ++j) score += acc[r][j]*qt[j];
                scores[r] = simd_sum(score);
            }
            if (tx == 0) *(device packed_float4 *)(y + t*args.ne21*S_v) = scores*scale;
"""


def patch_sources(raw, mode):
    if mode not in VARIANTS:
        raise ValueError(mode)
    if mode != "vector":
        return staged.patch_sources(raw, mode)
    sources = staged.patch_sources(raw, "staged")
    body = sources[DELTA]
    start = body.index(
        "            FOR_UNROLL (short r", body.index("const float4 qt =")
    )
    stop = body.index("        }\n        device float * final_state", start)
    body = body[:start] + VECTOR + body[stop:]
    sources[DELTA] = body
    return sources

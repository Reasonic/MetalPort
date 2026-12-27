"""Skip identity rescaling in streaming sparse attention when the maximum holds."""
from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill import VEC
from .build_short_q6 import HASHES

MODES = ("control", "stableMax")
RESCALE = """                        const float scale = exp(prev - M[h]);
                        prob[h] = exp(x - M[h]);
                        S[h] = S[h]*scale + simd_sum(prob[h]);
                        // Round the rescale before adding the next block, like the shared-memory path.
                        FOR_UNROLL (short j = 0; j < 2; ++j) {
                            result[h][j] = fma(result[h][j], float4(scale), float4(0));
                        }"""
SKIP = """                        prob[h] = exp(x - M[h]);
                        const float mass = simd_sum(prob[h]);
                        // Both running maxima are uniform across the SIMD group.
                        if (prev == M[h] && isfinite(prev)) {
                            S[h] += mass;
                        } else {
                            const float scale = exp(prev - M[h]);
                            S[h] = S[h]*scale + mass;
                            FOR_UNROLL (short j = 0; j < 2; ++j) {
                                result[h][j] = fma(result[h][j], float4(scale), float4(0));
                            }
                        }"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "stableMax":
        shader = src[VEC]
        start = shader.index("// One sparse mask row")
        end = shader.index("// Reuse the same slots", start)
        body = replace_once(shader[start:end], RESCALE, SKIP)
        src[VEC] = shader[:start]+body+shader[end:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

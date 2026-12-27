"""Write the four-token verification subtotals as vectors and share final reduction."""
from . import build_proof
from .build_decode_rows import MV, DEVICE
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("control", "q8Handoff")
STAGE = """    // The original 4 x NR0 x 4 float allocation holds NR0 x 4 vectors.
    threadgroup float4 * partial = (threadgroup float4 *)shmem;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float4 sums = simd_sum(float4(sumf[0][row], sumf[1][row],
                                            sumf[2][row], sumf[3][row]));
        if (tiisg == 0) partial[row*4 + sgitg] = sums;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each group owns one token. Keep lanes 4..31 zero and preserve the tree.
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float x = tiisg < 4 ? partial[row*4 + tiisg][sgitg] : 0.f;
        const float sum = simd_sum(x);
        if (tiisg == 0) dst_f32[sgitg*args.ne0 + r0 + row] = sum;
    }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "q8Handoff":
        shader = src[MV]
        name = "void kernel_mul_mv_q8_0_f32_columns_sync_impl("
        start = shader.index("    // Each SIMD group publishes", shader.index(name))
        end = shader.index("\n}", start)
        gate = src[DEVICE].split('suffix = "_columns_sync";')[0].rsplit("if (verify_width ==", 1)[1]
        if "nsg == 4" not in gate or "nr1 = 4;" not in gate or "nr0 = 2;" not in gate:
            raise ValueError("Unexpected verifier launch")
        src[MV] = shader[:start]+STAGE+shader[end:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

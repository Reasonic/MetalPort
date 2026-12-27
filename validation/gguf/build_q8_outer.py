"""Share decoded Q8 weights across four tokens using a small outer product."""
from . import build_proof
from .build_decode_rows import MV, DEVICE
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("control", "q8Outer")

# Each token retains its own scalar reduction in increasing K order. A Q8_0
# block spans 34 bytes. Its payload supports two-byte, not four-byte loads.
OUTER = """        float4 sums[NR0] = {};
        FOR_UNROLL (short j = 0; j < NQ; j += 2) {
            const float4 a = float4(yb[j], yb[j+pitch], yb[j+2*pitch], yb[j+3*pitch]);
            const float4 b = float4(yb[j+1], yb[j+1+pitch], yb[j+1+2*pitch], yb[j+1+3*pitch]);
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                const device int8_t * bytes = ax[row][ib].qs + il*NQ + j;
                const char2 q = *(const device char2 *)bytes;
                sums[row] += float(q.x)*a;
                sums[row] += float(q.y)*b;
            }
        }
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float d = float(ax[row][ib].d);
            FOR_UNROLL (short c = 0; c < 4; ++c)
                sumf[c][row] += sums[row][c]*d;
        }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    gate = src[DEVICE].split('suffix = "_columns_sync";')[0].rsplit("if (verify_width ==", 1)[1]
    if "nr1 = 4;" not in gate or "nr0 = 2;" not in gate:
        raise ValueError("Unexpected Q8 dispatch")
    s = src[MV]
    start = s.index("void kernel_mul_mv_q8_0_f32_columns_sync_impl(")
    drop = s.index("    float yl[NQ];", start)
    a = s.index("        FOR_UNROLL (short c = 0; c < 4; ++c)", drop)
    b = s.index("        yb += NSG*NQ*QK8_0;", a)
    if "constexpr short NQ = 8;" not in s[start:drop] or "sumq += qs[i] * yl[i];" not in s[a:b]:
        raise ValueError("Unexpected Q8 product")
    src[MV] = s[:drop] + s[drop + len("    float yl[NQ];"):a] + OUTER + s[b:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

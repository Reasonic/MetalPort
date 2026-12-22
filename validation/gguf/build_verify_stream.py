"""Test shorter activation lifetimes and packed loads for four-column Q6_K."""

from .build_decode_rows import MV
from .build_short_q6 import HASHES
from .build_moe import build_variants, replace_once

MODES = ("control", "words", "stream", "both", "lanes")


def apply(src, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return src
    s = src[MV]
    a = s.index("void kernel_mul_mv_q6_K_f32_tokens_impl(")
    b = s.index("\n}", a)
    f = s[a:b]
    if mode == "lanes":
        # Read consecutive four-byte units in neighboring lanes. Map each
        # subtotal back before simd_sum to retain the original reduction.
        f = replace_once(f, "const short tid = tiisg/2;", "const short tid = tiisg%16;")
        f = replace_once(f, "const short ix  = tiisg%2;", "const short ix  = tiisg/16;")
        f = replace_once(
            f,
            "simd_sum(sumf[row])",
            "simd_sum(simd_shuffle(sumf[row],ushort(tiisg/2 + 16*(tiisg%2))))",
        )
    if mode in ("stream", "both"):
        # Work on a group of four K elements at a time. Use each FP32
        # activation immediately for all rows, then release it.
        f = replace_once(f, "    float4 yl[16];", "")
        i = f.index("        for (short l = 0; l < 4; ++l)")
        j = f.index("            sumf[row] +=", i)
        f = (
            f[:i]
            + """        float4 partial[nr0][4]={};
        FOR_UNROLL (short g=0; g<4; ++g) {
            FOR_UNROLL (short l=0; l<4; ++l) {
                const device float * v = y+32*g+l;
                const float4 activation=float4(v[0],v[pitch],v[2*pitch],v[3*pitch]);
                FOR_UNROLL (short row=0; row<nr0; ++row) {
                    const ulong offset=row*args.nb01;
                    const uchar lo=(g%2 ? q2 : q1)[offset+l];
                    const uchar hi=qh[offset+l];
                    const int q=int(((lo >> (4*(g/2)))&15) | (((hi >> (2*g))&3)<<4))-32;
                    partial[row][g]+=activation*q;
                }
            }
        }
        for (short row=0; row<nr0; ++row) {
            thread float4 * sums=partial[row];
"""
            + f[j:]
        )
        if mode == "both":
            f = replace_once(
                f,
                "            FOR_UNROLL (short l=0;",
                """            packed_uchar4 low[nr0], high[nr0];
            FOR_UNROLL (short r=0; r<nr0; ++r) {
                low[r]=*(device const packed_uchar4 *)((g%2 ? q2 : q1) + r*args.nb01);
                high[r]=*(device const packed_uchar4 *)(qh + r*args.nb01);
            }
            FOR_UNROLL (short l=0;""",
            )
            f = f.replace("(g%2 ? q2 : q1)[offset+l]", "low[row][l]").replace(
                "qh[offset+l]", "high[row][l]"
            )
    if mode == "words":
        for p in ("q1", "q2", "qh"):
            f = replace_once(
                f,
                "            float4 sums[4]",
                f"            const packed_uchar4 w{p}=*(device const packed_uchar4 *){p};\n            float4 sums[4]",
            )
            f = f.replace(p + "[l]", "w" + p + "[l]")
    src[MV] = s[:a] + f + s[b:]
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

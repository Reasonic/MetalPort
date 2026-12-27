"""Share Q6_K weight addresses between two token pairs per SIMD group."""

from .build_decode_rows import MV
from .build_moe import build_variants, replace_once
from .build_q6_halves import patch_sources as row_halves
from .build_short_q6 import HASHES

SCHEDULES = {"tokenhalf4": ("halves2x4", 4), "tokenhalf2": ("halves1", 2)}
MODES = ("control", *SCHEDULES)


def token_halves(shader, rows):
    """Both halves read the same quant block and accumulate disjoint columns."""
    if rows not in (2, 4):
        raise ValueError("Unsupported row count")
    name = "kernel_mul_mv_q6_K_f32_tokens_halves"
    start = shader.index("void " + name + "_impl(")
    end = shader.index("\n}", shader.index(f'[[host_name("{name}")]]', start)) + 2
    body = shader[start:end]
    for anchor in ("const short tid = tiisg%16;", "const short ix  = 0;",
                   "const ushort side = tiisg/16;", "const ushort source = tiisg/2;",
                   "const int r1 = tgpig.y*4;"):
        if body.count(anchor) != 1:
            raise ValueError(f"Unexpected Q6_K lane layout near {anchor}")
    # The launch still produces the same number of rows per group. Each lane
    # works on twice as many rows with half the previous token accumulator width.
    body = replace_once(body, f"<{rows//2},", f"<{rows},")
    body = replace_once(body, "(r0 * NSG + sgitg) * (2*nr0)", "(r0 * NSG + sgitg) * nr0")
    body = replace_once(body, "first_row = base_row + side*nr0;", "first_row = base_row;")
    for var in ("sumf[nr0]", "yl[16]", "sums[4]"):
        body = replace_once(body, "float4 " + var, "float2 " + var)
    load = body.index("        for (short l = 0; l < 4; ++l) {")
    stop = body.index("        for (short row = 0; row < nr0; ++row)", load)
    if body[load:stop].count("pitch]") != 16:
        raise ValueError("Unexpected activation layout")
    body = body[:load] + """        const device float * pair = y + 2*side*pitch;
        FOR_UNROLL (short l = 0; l < 4; ++l) {
            FOR_UNROLL (short g = 0; g < 4; ++g) {
                const uint k = 32*g + l;
                yl[4*l + g] = float2(pair[k], pair[k + pitch]);
            }
        }

""" + body[stop:]
    # Route both partials back to the original even lanes for simd_sum.
    # Odd lanes have positive zero as in the original single-block kernel.
    begin = body.index("        const float4 low = simd_shuffle(")
    finish = body.index("\n    }", begin)
    body = body[:begin] + """        const float2 left = simd_shuffle(sumf[row], source);
        const float2 right = simd_shuffle(sumf[row], ushort(source + 16));
        const float4 lanes = float4(left, right);
        const float4 total = simd_sum(tiisg%2 ? float4(0.f) : lanes);
        if (tiisg == 0) {
            FOR_UNROLL (short c = 0; c < 4; ++c)
                dst_f32[base_row + row + c*args.ne0] = total[c];
        }""" + body[finish:]
    return shader[:start] + body + shader[end:]


def patch_sources(raw, mode):
    if mode == "control":
        return row_halves(raw, mode)
    if mode not in SCHEDULES:
        raise ValueError(mode)
    parent, rows = SCHEDULES[mode]
    src = row_halves(raw, parent)
    src[MV] = token_halves(src[MV], rows)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

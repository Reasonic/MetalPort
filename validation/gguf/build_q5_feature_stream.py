"""Consume Q5_K verification inputs as they arrive, sharing each across rows."""

from .build_decode_rows import DEVICE, MV
from .build_moe import build_variants, replace_once
from .build_q5_lanes import patch_sources as lanes
from .build_short_q6 import HASHES

SCHEDULES = {"featurepair": ("reorder2", 2), "featurequad": ("quad2", 4)}
MODES = ("control", *SCHEDULES)


def stream(shader, columns):
    """Interchange the row and feature loops without changing dot product order."""
    if columns not in (2, 4):
        raise ValueError("Expected two or four verification columns")
    vector = f"float{columns}"
    start = shader.index("void kernel_mul_mv_q5_K_f32_reuse_impl(")
    end = shader.index("\n}", start)
    body = shader[start:end]
    token_start = "(tgpig.y/2)*4 + sgitg*2" if columns == 2 else "tgpig.y*4"
    for anchor in (f"const int r1 = {token_start};", "const short tid = tiisg%8;",
                   f"{vector} acc1[4] = {{}};", f"{vector} acc2[4] = {{}};",
                   "simd_sum(simd_shuffle(sumf[row]"):
        if body.count(anchor) != 1:
            raise ValueError(f"Unexpected Q5_K schedule near {anchor}")
    body = replace_once(body, f"    {vector} yl[16], yh[16];\n", "")
    begin = body.index("        device const uint8_t * q1 = x[i].qs + q_offset;")
    load = body.index("        device const float * y2 =", begin)
    loop = body.index("        for (short l = 0; l < 8; ++l) {", load)
    inputs = body[body.index("\n", loop) + 1:body.index("\n        }", loop)]
    dot = body.index("            FOR_UNROLL (short l = 0; l < 8; ++l) {", loop)
    update = body[body.index("\n", dot) + 1:body.index("\n            }", dot)]
    # Four activation vectors are live per feature instead of 32 per block.
    # Keep separate low and high accumulators for each output row.
    for j, name in enumerate(("yl[l+0]", "yl[l+8]", "yh[l+0]", "yh[l+8]")):
        inputs = replace_once(inputs, name + " =", f"const {vector} v{j} =")
        inputs = replace_once(inputs, f"sumy[{j}] += {name};", f"sumy[{j}] += v{j};")
        if update.count(name) != 2:
            raise ValueError("Expected separate low and high contributions")
        update = update.replace(name, f"v{j}")
    for acc in ("acc1", "acc2"):
        if update.count(acc + "[") != 4:
            raise ValueError("Unexpected accumulator width")
        update = update.replace(acc + "[", acc + "[row][")
    scales = body[body.index("            sc16[0] =", loop):body.index(f"            {vector} acc1", loop)]
    reduce = body[body.index("            sumf[row] +=", dot):body.index("            q1 +=", dot)]
    reduce = reduce.replace("acc1[", "acc1[row][").replace("acc2[", "acc2[row][")
    stop = body.index("        y1 += 4 * QK_K;", dot)
    # The existing dispatch requires contiguous weights, so row stride is nb.
    # Avoid advancing a pointer beyond the final block on the last iteration.
    replacement = body[load:loop] + f"""        {vector} acc1[nr0][4] = {{}};
        {vector} acc2[nr0][4] = {{}};
        #pragma clang loop unroll_count(2)
        for (short l = 0; l < 8; ++l) {{
{inputs}
            FOR_UNROLL (short row = 0; row < nr0; ++row) {{
                const device block_q5_K * block = x + uint64_t(row)*nb + i;
                const device uint8_t * q1 = block->qs + q_offset;
                const device uint8_t * q2 = q1 + 64;
                const device uint8_t * qh = block->qh + l0;
{update}
            }}
        }}
        FOR_UNROLL (short row = 0; row < nr0; ++row) {{
            const device block_q5_K * block = x + uint64_t(row)*nb + i;
            const device half * dh = &block->d;
            const device uint16_t * a = (const device uint16_t *)block->scales + iq;
{scales}{reduce}        }}
"""
    body = body[:begin] + replacement + body[stop:]
    body = replace_once(body, "        y1 += 4 * QK_K;", "        if (i+4 < nb) y1 += 4 * QK_K;")
    return shader[:start] + body + shader[end:]


def patch_sources(raw, mode):
    if mode == "control":
        return lanes(raw, mode)
    if mode not in SCHEDULES:
        raise ValueError(mode)
    schedule, columns = SCHEDULES[mode]
    src = lanes(raw, schedule)
    dispatch = src[DEVICE].split('suffix = "_reuse";')
    if len(dispatch) != 2 or "ggml_is_contiguous(op->src[0])" not in dispatch[0].rsplit("if (verify_width", 1)[-1]:
        raise ValueError("Expected contiguous Q5_K weights")
    src[MV] = stream(src[MV], columns)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

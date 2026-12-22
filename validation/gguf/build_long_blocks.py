"""Screen larger K slices on b13044 without changing quantization or accumulating partial sums off chip."""

from textwrap import indent
from . import build_vector
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

MODES = ("packed", "q8_64", "q8_128", "q5_128")


def q8_slice(width):
    # One lane unpacks the same half of each successive 32-element block.
    return f"""    if (is_same<T1, float>::value && is_same<block_q, block_q8_0>::value &&
            K >= 512 && K%{width} == 0 && M >= 128 && N >= 256) {{
        constexpr int depth = {width};
        static_assert(NRA == 64 && NUM_THREADS == 128, "Expected two threads per row");
        const int r = min(ra + int(tiitg/2), M - 1);
        const device block_q * row = (const device block_q *)(srcA + args.nb01*r + offset0);
        const int pos = int(tiitg/2)*depth + int(tiitg%2)*16;
        for (int base = 0; base < K; base += depth) {{
            SA_4x4 values[depth/32];
            FOR_UNROLL (short i = 0; i < depth/32; ++i) {{
                dequantize_func(row + base/32 + i, tiitg%2, values[i]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (short i = 0; i < depth/32; ++i) {{
                *(threadgroup SA_4x4 *)(sa + pos + i*32) = values[i];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto weights = tensor(sa, dextents<int, 2>(depth, NRA));
            auto inputs = tensor(ptrB + base + uint64_t(rb)*strideB,
                dextents<int, 2>(depth, N - rb), array<int, 2>({{1, strideB}}));
            mm.run(inputs, weights, cT);
        }}
    }} else
"""


def widen_q5(shader):
    start = shader.index(
        "            FOR_UNROLL (short part64 = 0; part64 < 4; ++part64)"
    )
    end = shader.index("                threadgroup_barrier", start)
    tail = shader.index("                mm.run(inputs, weights, cT);", end)
    unpack = shader[
        shader.index("                const device block_q5_K * p", start) : end
    ]
    unpack = replace_once(unpack, "                SA_4x4 tiles[2];\n", "")
    unpack = replace_once(unpack, "tiles[part][v]", "tiles[2*pair + part][v]")
    # Two pairs of groups are adjacent in the same 256-weight superblock.
    body = (
        """            FOR_UNROLL (short chunk = 0; chunk < 2; ++chunk) {
                SA_4x4 tiles[4];
                FOR_UNROLL (short pair = 0; pair < 2; ++pair) {
                    const int k = base + chunk*128 + pair*64;
"""
        + indent(unpack, "    ")
        + """                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                FOR_UNROLL (short i = 0; i < 4; ++i) {
                    *(threadgroup SA_4x4 *)(sa + pos + i*32) = tiles[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto weights = tensor(sa, dextents<int, 2>(128, NRA));
                auto inputs = tensor(ptrB + base + chunk*128 + uint64_t(rb)*strideB,
                    dextents<int, 2>(128, N - rb), array<int, 2>({1, strideB}));
"""
    )
    return replace_once(
        shader[:start] + body + shader[tail:],
        "const int pos = (tiitg/2)*64 + offset;",
        "const int pos = (tiitg/2)*128 + offset;",
    )


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_vector.patch_sources(raw, "packed")
    if mode == "packed":
        return src
    if mode == "q5_128":
        src[MATMUL] = widen_q5(src[MATMUL])
        src[HOST] = replace_once(
            src[HOST], "smem = paired ? 64*64*", "smem = paired ? 128*64*"
        )
        return src
    width = int(mode.split("_")[1])
    return extend_q8(src, width)


def extend_q8(src, width, *, narrow=False):
    if width not in (64, 128):
        raise ValueError("Unsupported Q8 slice")
    predicate = "K >= 2048 && M <= 512 && N >= 512 && N%128 == 0" if narrow else "true"
    host = predicate.replace("K", "ne00").replace("M", "ne01").replace("N", "ne11")
    anchor = "    // Two adjacent Q5_K groups share their low-bit bytes."
    branch = replace_once(q8_slice(width), "K >= 512", f"({predicate}) && K >= 512")
    src[MATMUL] = replace_once(src[MATMUL], anchor, branch + anchor)
    src[HOST] = replace_once(
        src[HOST],
        "        const size_t smem = paired ?",
        f"""        const bool mp_q8 = props_dev->has_tensor && ({host}) &&
                op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32 &&
                ggml_prec_get_src(op, 1) != GGML_PREC_F32 && ne00 >= 512 && ne00%{width} == 0 &&
                ne01 >= 128 && ne11 >= 256;
        const size_t smem = mp_q8 ? {width}*64*sizeof(ggml_fp16_t) : paired ?""",
    )
    return src


if __name__ == "__main__":
    build_variants(MODES, build_vector.HASHES, patch_sources)

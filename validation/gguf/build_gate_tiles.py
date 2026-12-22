"""Screen Q6_K gated projections with fewer threadgroup barriers on long prompts."""

from .build_short_q6 import HASHES
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL

MODES = ("control", "double", "k64", "k128", "k64double")


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


def apply(src, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return src
    shader = src[MATMUL]
    start = shader.index("kernel void kernel_mp_gated_projection(")
    end = shader.index("\n}", start)
    kernel = shader[start:end]
    step = 128 if mode == "k128" else 64 if mode.startswith("k64") else 32
    pingpong = mode.endswith("double")
    # A 64x64 float gate tile occupies 16 KiB. Reuse that memory for one
    # 128x64 or two 64x64 half tiles. Never extend the K or row bounds.
    kernel = replace_once(
        kernel, "dextents<int, 2>(32, 64)", f"dextents<int, 2>({step}, 64)"
    )
    a = kernel.index("        for (int k = 0; k < kdim;")
    b = kernel.index("            mm.run(x, w, acc);", a)
    kernel = (
        kernel[:a]
        + f"""
        constexpr int step = {step};
        for (int k = 0; k < kdim; k += step) {{
            half4x4 pack[step/32];
            FOR_UNROLL (short i=0; i<step/32; ++i) {{
                dequantize_q6_K(row + k/256, k/16%16 + 2*i + lane%2, pack[i]);
            }}
            // With alternating buffers the previous publish barrier already
            // protects the older tile. The first tile must wait for gate reads.
            {"if (k == 0) " if pingpong else ""}threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half * tile_w = unpacked{" + ((k/step)&1)*step*64" if pingpong else ""};
            FOR_UNROLL (short i=0; i<step/32; ++i) {{
                *(threadgroup half4x4 *)(tile_w + step*(lane/2) + 32*i + 16*(lane%2)) = pack[i];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tile_weights = tensor(tile_w, dextents<int, 2>(step, 64));
            auto x = tensor(tokens + ulong(start)*kdim + k, dextents<int, 2>(step, count-start),
                            array<int, 2>({{1, kdim}}));
"""
        + replace_once(
            kernel[b:], "mm.run(x, w, acc);", "mm.run(x, tile_weights, acc);"
        )
    )
    src[MATMUL] = shader[:start] + kernel + shader[end:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

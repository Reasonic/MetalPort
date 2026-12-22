"""Fuse two routed IQ4 projections and SwiGLU without materializing either output."""

from pathlib import Path
from .build_expert_banks import HASHES, patch_sources as banks
from .build_decode_rows import MV
from .build_moe import build_variants, replace_once
from .build_fusion_v5 import TABLE
from .build_prefill import HOST

CONFIG = {
    "p2": (2, 1),
    "p4": (4, 1),
    "p8": (8, 1),
    "p16": (16, 1),
    "paired4": (4, 2),
    "paired8": (8, 2),
}
MODES = ("eight", *CONFIG)

ENCODE = r"""
        if (ne21 == 4 && ctx->use_fusion()) {
            int n = 1;
            const auto * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
            if (fusion && n == 3 && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_EXPERT) {
                const char * name = "kernel_mp_short_swiglu";
                auto p = ggml_metal_library_get_pipeline(lib, name);
                if (!p.pipeline) p = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
                ggml_metal_encoder_set_pipeline(enc, p);
                ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, bid_src0, 1);
                ggml_metal_encoder_set_buffer(enc, bid_src1, 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(ctx->node(idx+2)), 3);
                ggml_metal_encoder_set_buffer(enc, bid_src2, 4);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(ctx->node(idx+1)->src[0]), 5);
                constexpr int tile = MP_TILE_ROWS;
                ggml_metal_encoder_set_threadgroup_memory_size(enc, (32+2*tile)*sizeof(float), 0);
                ggml_metal_encoder_dispatch_threadgroups(enc, ne01/tile, 1, ne20*ne21, 32, MP_GROUPS, 1);
                if (std::getenv("MP_TRACE_VERIFY")) std::fprintf(stderr, "MP_SHORT_GLU %d %d %d %d\n", ne00, ne01, ne20, ne21);
                ctx->count_fusions(fusion);
                return n;
            }
        }
"""


def kernel(shader, rows, batch):
    start = shader.index("void kernel_mul_mv_iq4_xs_f32_impl(")
    start = shader.index("    const int nb   =", start)
    end = shader.index("    device float * dst_f32", start)
    core = shader[start:end]
    core = replace_once(
        core,
        "    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];\n    threadgroup_barrier(mem_flags::mem_threadgroup);",
        "",
    )
    return (
        """
template<int NR0>
inline void mp_short_product(constant ggml_metal_kargs_mul_mv_id & args,
        device const block_iq4_xs * x, device const float * y, threadgroup const float * shmem_f32,
        threadgroup float * dst, ushort tiisg) {
"""
        + core
        + """
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        const float v = simd_sum(sumf[r]);
        if (tiisg == 0) dst[r] = v;
    }
}
"""
        + Path(__file__)
        .with_name("short_swiglu.metal")
        .read_text()
        .replace("MP_SHORT_ROWS", str(rows))
        .replace("MP_SHORT_BATCH", str(batch))
    )


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "eight":
        return banks(raw, "eight")
    return build_projection(raw, *CONFIG[mode])


def build_projection(raw, rows, batch):
    if rows not in (2, 4, 8, 16) or batch not in (1, 2) or rows * batch > 16:
        raise ValueError("Unsupported output tile")
    src = banks(raw, "eight")
    src[MV] += kernel(src[MV], rows, batch)
    anchor = "if (ids->ne[1] < 256 || ggml_nelements(ids) > INT32_MAX"
    src[TABLE] = replace_once(
        src[TABLE],
        anchor,
        f"""const bool short_pair = ids->ne[0] == 8 && ids->ne[1] == 4 &&
            w->type == GGML_TYPE_IQ4_XS && w->ne[0] <= 2048 && w->ne[1]%{rows * batch} == 0 &&
            x->ne[1] == 1 && ggml_is_contiguous(x) && ggml_is_contiguous(up);
        if ((!short_pair && ids->ne[1] < 256) || ggml_nelements(ids) > INT32_MAX""",
    )
    anchor = "        if (ggml_is_quantized(op->src[0]->type)) {\n            GGML_ASSERT(ne00 >= nsg*nr0);"
    start = src[HOST].index(
        anchor, src[HOST].index("static int ggml_metal_op_mul_mat_id_impl(")
    )
    src[HOST] = (
        src[HOST][:start]
        + ENCODE.replace("MP_TILE_ROWS", str(rows * batch)).replace(
            "MP_GROUPS", str(2 * batch)
        )
        + src[HOST][start:]
    )
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

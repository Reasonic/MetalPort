"""Opt-in tile transpose on top of the packed b13044 backend."""

from pathlib import Path
from . import build_vector
from .build_moe import replace_once
from .build_prefill import HOST

VARIANTS = (*build_vector.VARIANTS, "tiled")
COPY = "kernels/quantize.metal"
HASHES = {
    **build_vector.HASHES,
    COPY: "01f6f648632d65de7f795be088a6b55fbd05067b90e23a6997c149c165a12c76",
}
TRACE = r"""            if (std::getenv("MP_TRACE_COPY")) {
                std::fprintf(stderr, "MP_TILE_COPY %d %d %d %d\n", ne00, ne01, ne02, ne03);
            }
"""
DISPATCH = r"""
    // Only a pure transpose of two inner axes, with an independent output.
    if (op->op == GGML_OP_CONT && op->type == GGML_TYPE_F32 &&
        op->src[0]->type == GGML_TYPE_F32 && ggml_are_same_shape(op->src[0], op) &&
        ggml_is_contiguous(op) && ne00 >= 64 && ne01 >= 64 &&
        nb01 == sizeof(float) && nb00 >= uint64_t(ne01)*sizeof(float) &&
        nb00%4 == 0 && nb02%4 == 0 && nb03%4 == 0 &&
        int64_t(ne02)*ne03 <= 65535) {
        const char * name = "kernel_mp_tile_copy";
        auto tiled = ggml_metal_library_get_pipeline(lib, name);
        if (!tiled.pipeline) tiled = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        if (tiled.pipeline) {
MP_COPY_TRACE            constexpr int tile = MP_TILE;
            ggml_metal_encoder_set_pipeline(enc, tiled);
            ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 2);
            ggml_metal_encoder_dispatch_threadgroups(enc,
                (ne01-1)/tile+1, (ne00-1)/tile+1, ne02*ne03, tile, 8, 1);
            return 1;
        }
    }
"""


def tile_copy(src, tile, *, trace=False):
    if tile not in (16, 32):
        raise ValueError("Unsupported tile")
    src[COPY] += (
        Path(__file__)
        .with_name("tile_copy.metal")
        .read_text()
        .replace("MP_TILE", str(tile))
    )
    anchor = "    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;"
    dispatch = DISPATCH.replace("MP_COPY_TRACE", TRACE if trace else "")
    i = src[HOST].index("int ggml_metal_op_cpy(")
    end = src[HOST].index("\n}", i)
    src[HOST] = (
        src[HOST][:i]
        + replace_once(
            src[HOST][i:end],
            anchor,
            dispatch.replace("= MP_TILE;", f"= {tile};") + anchor,
        )
        + src[HOST][end:]
    )
    return src


def patch_sources(raw, mode):
    if mode == "tiled":
        return tile_copy(build_vector.patch_sources(raw, "packed"), 16)
    return build_vector.patch_sources(raw, mode)

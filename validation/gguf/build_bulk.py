"""Reuse expanded weights across all tokens in a contiguous dense projection."""

from pathlib import Path
from . import build_stage_v10 as staged
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

SIZES = {
    "bulk": (64, 64, 4),
    "wide": (128, 64, 4),
    "tall": (64, 128, 4),
    "square": (128, 128, 8),
}
ALLOC = "ggml-metal.cpp"
HEADER = "ggml-metal-ops.h"
HASHES = {
    **staged.previous.HASHES,
    ALLOC: "d49a37498738bafdb580b4b3dad537966973909f762f97b96e02e2dad38d2a2a",
    HEADER: "03998d5b179adb1da1b0d9f285da0f82a694d1f61dea4f2a07050b21d2f6cccc",
}
GUARD = """
size_t mp_expansion_size(const ggml_tensor * op) {
    const auto * w = op->src[0];
    const auto * x = op->src[1];
    if (!w || !x || op->view_src || op->type != GGML_TYPE_F32 ||
        (w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q8_0) ||
        x->type != GGML_TYPE_F32 || !ggml_is_matrix(w) || !ggml_is_matrix(x) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
        w->ne[0] < 512 || w->ne[0] > 16384 || w->ne[0]%256 ||
        w->ne[1] < 256 || w->ne[1]%MP_COLS || w->ne[1] > 32768 ||
        x->ne[1] < 512 || x->ne[1]%MP_TOKENS || x->ne[1] > 16384 ||
        ggml_nelements(w) > 32*1024*1024) return 0;
    return ggml_nelements(w)*sizeof(ggml_fp16_t);
}
"""
ENCODE = """
        const size_t extra_bytes = mp_expansion_size(op);
        if (extra_bytes && props_dev->has_tensor && ggml_prec_get_src(op, 1) != GGML_PREC_F32 &&
            op->buffer && ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(op->buffer), op)
                >= ggml_nbytes(op) + extra_bytes &&
            uintptr_t(op->data)%16 == 0 && uintptr_t(op->src[0]->data)%4 == 0 &&
            uintptr_t(op->src[1]->data)%16 == 0) {
            const auto select_pipe = [&](const char * name) {
                auto p = ggml_metal_library_get_pipeline(lib, name);
                if (!p.pipeline) p = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
                return p;
            };
            auto expand = select_pipe(op->src[0]->type == GGML_TYPE_Q5_K ?
                                      "kernel_mp_expand5" : "kernel_mp_expand8");
            auto multiply = select_pipe("kernel_mp_bulk");
            if (expand.pipeline && multiply.pipeline) {
                auto temp = ggml_metal_get_buffer_id(op);
                temp.offs += ggml_nbytes(op);
                ggml_metal_encoder_set_pipeline(enc, expand);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 0);
                ggml_metal_encoder_set_buffer(enc, temp, 1);
                ggml_metal_encoder_dispatch_threadgroups(enc, (ne00*ne01)/(16*128), 1, 1, 128, 1, 1);
                ggml_metal_op_concurrency_reset(ctx);
                uint32_t dims[4] = {uint32_t(ne00), uint32_t(ne01), uint32_t(ne11), 0};
                ggml_metal_encoder_set_pipeline(enc, multiply);
                ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
                ggml_metal_encoder_set_buffer(enc, temp, 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
                ggml_metal_encoder_dispatch_threadgroups(enc, ne01/MP_COLS, ne11/MP_TOKENS, 1, 32, MP_GROUPS, 1);
                return 1;
            }
        }
"""


def patch_sources(raw, mode):
    s = staged.patch_sources(raw, "staged")
    if mode == "staged":
        return s
    cols, tokens, groups = SIZES[mode]
    macros = f"#define MP_COLS {cols}\n#define MP_TOKENS {tokens}\n#define MP_GROUPS {groups}\n"
    s[HEADER] += "\nsize_t mp_expansion_size(const struct ggml_tensor * op);\n"
    key = "    // some operations require additional memory for fleeting data:"
    s[ALLOC] = replace_once(
        s[ALLOC],
        key,
        "    if (tensor->op == GGML_OP_MUL_MAT) res += mp_expansion_size(tensor);\n"
        + key,
    )
    key = "        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);"
    s[HOST] = macros + replace_once(s[HOST], key, ENCODE + key) + GUARD
    metal = Path(__file__).with_name("bulk.metal").read_text()
    s[MATMUL] += "\n#ifdef GGML_METAL_HAS_TENSOR\n" + macros + metal + "\n#endif\n"
    return s


if __name__ == "__main__":
    build_variants(("staged", *SIZES), HASHES, patch_sources)

"""Stage contiguous activations in tensor-multiply order for wide Q5 and Q8 layers."""

from pathlib import Path
from . import build_stage_v10 as staged
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

ALLOC = "ggml-metal.cpp"
HEADER = "ggml-metal-ops.h"
HASHES = {
    **staged.previous.HASHES,
    ALLOC: "d49a37498738bafdb580b4b3dad537966973909f762f97b96e02e2dad38d2a2a",
    HEADER: "03998d5b179adb1da1b0d9f285da0f82a694d1f61dea4f2a07050b21d2f6cccc",
}
GUARD = """
size_t mp_tile_bytes(const ggml_tensor * op) {
    const auto * w = op->src[0];
    const auto * x = op->src[1];
    if (!w || !x || op->view_src || op->type != GGML_TYPE_F32 ||
        (w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q8_0) ||
        x->type != GGML_TYPE_F32 || !ggml_is_matrix(w) || !ggml_is_matrix(x) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
        w->ne[0] < 512 || w->ne[0] > 16384 || w->ne[0]%256 ||
        w->ne[1] < 256 || x->ne[1] < 512 || x->ne[1]%128 ||
        ggml_nelements(x) > 16*1024*1024) return 0;
    return ggml_nelements(x)*MP_BYTES;
}
"""
STAGE = """
        auto input_tile = ggml_metal_get_buffer_id(op->src[1]);
        const size_t bytes = mp_tile_bytes(op);
        if (bytes && props_dev->has_tensor && ggml_prec_get_src(op,1) != GGML_PREC_F32 &&
            pipeline.nr1 == 128 && op->buffer &&
            ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(op->buffer), op)
                >= ggml_nbytes(op) + bytes &&
            uintptr_t(op->data)%16 == 0 && uintptr_t(op->src[1]->data)%16 == 0) {
            const char * name = "kernel_mp_reorder";
            auto cast = ggml_metal_library_get_pipeline(lib, name);
            if (!cast.pipeline) cast = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
            if (cast.pipeline) {
                uint32_t layout[2] = {uint32_t(ne00/4), op->src[0]->type == GGML_TYPE_Q5_K ? 16u : 8u};
                ggml_metal_encoder_set_pipeline(enc, cast);
                ggml_metal_encoder_set_bytes(enc, layout, sizeof(layout), 0);
                ggml_metal_encoder_set_buffer(enc, input_tile, 1);
                input_tile = ggml_metal_get_buffer_id(op);
                input_tile.offs += ggml_nbytes(op);
                ggml_metal_encoder_set_buffer(enc, input_tile, 2);
                ggml_metal_encoder_dispatch_threadgroups(enc, ne00*ne11/(4*128), 1, 1, 128, 1, 1);
                ggml_metal_op_concurrency_reset(ctx);
                args.mp_layout = 1;
            }
        }
"""


def patch_sources(raw, mode):
    s = staged.patch_sources(raw, "staged")
    if mode == "staged":
        return s
    if mode not in ("reorder", "cast"):
        raise ValueError(mode)
    kind = "float" if mode == "reorder" else "half"
    s[HEADER] += "\nsize_t mp_tile_bytes(const struct ggml_tensor * op);\n"
    key = "    // some operations require additional memory for fleeting data:"
    s[ALLOC] = replace_once(
        s[ALLOC],
        key,
        "    if (tensor->op == GGML_OP_MUL_MAT) res += mp_tile_bytes(tensor);\n" + key,
    )
    key = "} ggml_metal_kargs_mul_mm;"
    s["ggml-metal-impl.h"] = replace_once(
        s["ggml-metal-impl.h"], key, "    int32_t mp_layout;\n" + key
    )
    host = s[HOST]
    i = host.index(
        "        ggml_metal_encoder_set_pipeline(enc, pipeline);",
        host.index(
            "        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);"
        ),
    )
    j = host.index("        const bool paired", i)
    s[HOST] = (
        host[:i]
        + STAGE
        + replace_once(host[i:j], "ggml_metal_get_buffer_id(op->src[1])", "input_tile")
        + host[j:]
        + GUARD.replace("MP_BYTES", "4" if kind == "float" else "2")
    )
    original = s[MATMUL]
    a = original.index("    // Two adjacent Q5_K")
    b = original.index("    else {\n        // Accumulate partial results", a)
    shader = original[a:b]
    for length, stamp in [
        (64, "// Two adjacent Q5_K"),
        (32, "// Each lane produces 16 adjacent"),
    ]:
        start = shader.index("auto inputs = tensor(ptrB", shader.index(stamp))
        end = shader.index("mm.run(inputs, weights, cT);", start) + len(
            "mm.run(inputs, weights, cT);"
        )
        code = f"""auto tile_x = tensor((device {kind} *)srcB + ulong(rb)*K + k*NRB,
                                         dextents<int,2>({length}, NRB));
                    mm.run(tile_x, weights, cT);"""
        shader = shader[:start] + code + shader[end:]
    shader = (
        original[:a]
        + f"""
    if constexpr (is_same<T1, float>::value && (is_same<block_q,block_q5_K>::value ||
            is_same<block_q,block_q8_0>::value)) {{
        if (args.mp_layout) {{
            static_assert(NRB == 128, "Expected 128 rows");
            auto input_shape = tensor((device {kind} *)srcB, dextents<int,2>(K, N));
            auto cT = mm.get_destination_cooperative_tensor<decltype(input_shape), decltype(tA), float>();
            {shader}
            auto out = tensor((device float *)dst + ulong(rb)*M + ra,
                              dextents<int, 2>(min(NRA, M-ra), NRB), array<int,2>({{1,M}}));
            cT.store(out);
            return;
        }}
    }}
"""
        + original[a:]
    )
    metal = (
        Path(__file__)
        .with_name("reorder.metal")
        .read_text()
        .replace("MP_VEC", kind + "4")
    )
    s[MATMUL] = shader + "\n#ifdef GGML_METAL_HAS_TENSOR\n" + metal + "\n#endif\n"
    return s


if __name__ == "__main__":
    build_variants(("staged", "reorder", "cast"), HASHES, patch_sources)

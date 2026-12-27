"""Stage dense prompt weights once per product, with graph-owned scratch."""

from pathlib import Path

from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES as BASE

BUFFER = "ggml-metal.cpp"
HASHES = {
    **BASE,
    BUFFER: "d49a37498738bafdb580b4b3dad537966973909f762f97b96e02e2dad38d2a2a",
}
MODES = ("control", "stage64", "stage128", "stagewide", "stageband")
LOCAL = ("control", "local64", "local128", "localwide", "localband")
CODES = ("control", "codes64", "codes128", "codeswide", "codesslim")
SLABS = ("control", "slab64", "slab128", "slabwide", "slabband")

ELIGIBLE = """
static size_t mp_stage_bytes(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT || op->view_src || op->type != GGML_TYPE_F32 ||
        !op->src[0] || !op->src[1] || op->src[2] || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED) return 0;
    const auto * w = op->src[0];
    const auto * x = op->src[1];
    const int64_t k = w->ne[0], m = w->ne[1], n = x->ne[1];
    if ((w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q8_0) ||
        x->type != GGML_TYPE_F32 || !ggml_is_matrix(w) || !ggml_is_matrix(x) ||
        !ggml_is_matrix(op) || k != x->ne[0] || m != op->ne[0] || n != op->ne[1] ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
        k < 512 || k > 65536 || k % 256 || m < 256 || m > 65536 ||
        n < 512 || n > 65536 || k*m > 32*1024*1024) return 0;
    return k*m*sizeof(ggml_fp16_t);
}
"""

LAUNCH = r"""
        if (props_dev->has_tensor && props_dev->max_theadgroup_memory_size >= @ROWS@*64*2 && mp_stage_bytes(op) && op->buffer &&
            ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(op->buffer), op)
                >= ggml_nbytes(op) + mp_stage_bytes(op) &&
            uintptr_t(op->src[0]->data)%4 == 0 && uintptr_t(op->src[1]->data)%16 == 0) {
            const char * expand = op->src[0]->type == GGML_TYPE_Q5_K ? "kernel_mp_expand5" : "kernel_mp_expand8";
            auto lookup = [&](const char * name) {
                auto p = ggml_metal_library_get_pipeline(lib, name);
                return p.pipeline ? p : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
            };
            auto unpack = lookup(expand);
            auto product = lookup("kernel_mp_staged");
            auto scratch = ggml_metal_get_buffer_id(op);
            scratch.offs += ggml_nbytes(op);
            if (unpack.pipeline && product.pipeline && !(scratch.offs % 16) &&
                ggml_metal_pipeline_max_theads_per_threadgroup(unpack) >= 128 &&
                ggml_metal_pipeline_max_theads_per_threadgroup(product) >= @GROUPS@*32) {
                int shape[4] = {int(ne00),int(ne01),int(ne11),0};
                ggml_metal_encoder_set_pipeline(enc, unpack);
                ggml_metal_encoder_set_bytes(enc, shape, sizeof(shape), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
                ggml_metal_encoder_set_buffer(enc, scratch, 2);
                ggml_metal_encoder_dispatch_threadgroups(enc, (ne00*ne01+2047)/2048, 1, 1, 128, 1, 1);
                ggml_metal_encoder_memory_barrier(enc);
                ggml_metal_encoder_set_pipeline(enc, product);
                ggml_metal_encoder_set_bytes(enc, shape, sizeof(shape), 0);
                ggml_metal_encoder_set_buffer(enc, scratch, 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
                ggml_metal_encoder_dispatch_threadgroups(enc, (ne01+@ROWS@-1)/@ROWS@, (ne11+@COLS@-1)/@COLS@, 1, 32, @GROUPS@, 1);
                if (std::getenv("MP_TRACE_VERIFY"))
                    std::fprintf(stderr, "MP_STAGE %d %d %d %zu\n", int(ne00),int(ne01),int(ne11),mp_stage_bytes(op));
                return 1;
            }
        }
"""


def apply(src, mode):
    if mode not in MODES + SLABS + LOCAL + CODES:
        raise ValueError(mode)
    if mode == "control":
        return src
    codes = mode in CODES
    local = mode in LOCAL or codes
    slab = local or mode in SLABS
    eligible = (
        ELIGIBLE.replace("k*m*sizeof(ggml_fp16_t)", "k*m/32*40") if codes else ELIGIBLE
    )
    rows = 128
    if mode == "codesslim":
        rows = 32
    elif mode.endswith("64") or (local and mode.endswith(("128", "band"))):
        rows = 64
    cols = 128 if mode.endswith("128") or (local and mode.endswith("band")) else 64

    def subst(code):
        values = dict(
            LOCAL=local,
            SLAB=slab,
            ROWS=rows,
            COLS=cols,
            GROUPS=rows // 16,
            BAND=mode.endswith("band"),
        )
        for key, value in values.items():
            code = code.replace("@" + key + "@", str(value).lower())
        return code

    marker = "static size_t ggml_backend_metal_buffer_type_get_alloc_size("
    src[BUFFER] = replace_once(src[BUFFER], marker, eligible + marker)
    marker = "    // some operations require additional memory for fleeting data:"
    src[BUFFER] = replace_once(
        src[BUFFER], marker, marker + "\n    res += mp_stage_bytes(tensor);"
    )
    marker = "static int ggml_metal_op_mul_mat_impl("
    src[HOST] = replace_once(src[HOST], marker, eligible + marker)
    marker = "        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);"
    src[HOST] = replace_once(src[HOST], marker, subst(LAUNCH) + marker)
    marker = "#ifdef GGML_METAL_HAS_TENSOR\n"
    shader = subst(
        Path(__file__)
        .with_name("projection_codes.metal" if codes else "projection_stage.metal")
        .read_text()
    )
    src[MATMUL] = src[MATMUL].replace(marker, marker + shader, 1)
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants((*MODES, *SLABS[1:], *LOCAL[1:], *CODES[1:]), HASHES, patch_sources)

"""Stream Q8_0 panels straight from compressed weights with bounded on-chip storage."""

from pathlib import Path

from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

# Rows, tokens, K depth, on-chip buffers.
LAYOUTS = {
    "stream64": (64, 128, 64, 1),
    "stream2": (64, 128, 64, 2),
    "stream32": (32, 128, 64, 2),
    "streamdeep": (32, 128, 128, 2),
    "streamthin": (32, 64, 64, 2),
    "stream16": (16, 128, 128, 2),
}
MODES = ("control", *LAYOUTS)
LAYOUTS.update(
    {
        "select8": (64, 128, 64, 2),
        "deep128": (64, 128, 128, 1),
        "deepdual": (64, 128, 128, 2),
        "deep64": (64, 64, 128, 1),
        "deep64dual": (64, 64, 128, 2),
        "deep32": (64, 32, 128, 1),
    }
)
DEPTHS = ("control", "stream64", *(key for key in LAYOUTS if key.startswith("deep")))

HOST_CODE = r"""
        if (props_dev->has_tensor && props_dev->max_theadgroup_memory_size >= @BYTES@ &&
            op->src[0]->type==GGML_TYPE_Q8_0 && op->src[1]->type==GGML_TYPE_F32 &&
            op->type==GGML_TYPE_F32 && ggml_prec_get_src(op,1)==GGML_PREC_UNDEFINED &&
            ggml_is_matrix(op->src[0]) && ggml_is_matrix(op->src[1]) && ggml_is_matrix(op) &&
            ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op) &&
            ne00>=512 && ne00%128==0 && ne01>=128 && ne11>=256 &&
            ne00<=65536 && ne01<=65536 && ne11<=65536 &&
            uintptr_t(op->src[0]->data)%2==0 && uintptr_t(op->src[1]->data)%16==0 &&
            uintptr_t(op->data)%16==0 && ne01%4==0 && @GUARD@) {
            const char * name="kernel_mp_stream8";
            auto product=ggml_metal_library_get_pipeline(lib,name);
            if (!product.pipeline) product=ggml_metal_library_compile_pipeline(lib,name,name,nullptr);
            if (product.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(product)>=@GROUPS@*32) {
                int dims[4]={int(ne00),int(ne01),int(ne11),0};
                ggml_metal_encoder_set_pipeline(enc,product);
                ggml_metal_encoder_set_bytes(enc,dims,sizeof(dims),0);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op->src[0]),1);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op->src[1]),2);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),3);
                ggml_metal_encoder_dispatch_threadgroups(enc,(ne01+@ROWS@-1)/@ROWS@,(ne11+@COLS@-1)/@COLS@,1,32,@GROUPS@,1);
                if (std::getenv("MP_TRACE_VERIFY"))
                    std::fprintf(stderr,"MP_STREAM8 %d %d %d %d\n",int(ne00),int(ne01),int(ne11),@BYTES@);
                return 1;
            }
        }
"""


def apply(src, mode):
    if mode == "control":
        return src
    if mode not in LAYOUTS:
        raise ValueError(mode)
    rows, cols, depth, copies = LAYOUTS[mode]

    def subst(code):
        for key, value in dict(
            ROWS=rows,
            COLS=cols,
            DEPTH=depth,
            COPIES=copies,
            GROUPS=rows // 16,
            BYTES=rows * depth * copies * 2,
            GUARD="ne00>=3072 && ne01<512 && ne11>=2048 && ne11%128==0"
            if mode == "select8"
            else "true",
        ).items():
            code = code.replace("@" + key + "@", str(value))
        return code

    marker = "        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);"
    src[HOST] = replace_once(src[HOST], marker, subst(HOST_CODE) + marker)
    marker = "#ifdef GGML_METAL_HAS_TENSOR\n"
    shader = subst(Path(__file__).with_name("projection_stream.metal").read_text())
    src[MATMUL] = src[MATMUL].replace(marker, marker + shader, 1)
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants(("control", *LAYOUTS), HASHES, patch_sources)

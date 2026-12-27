"""Prepare IQ4_XS prompt inputs once in the unused tail of the compact GLU."""
from .build_stage_v10 import CAST
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_moe import replace_once, build_variants
from . import build_long_gate
from .build_short_q6 import HASHES

MODES = ("control", "proofCompactInput")
STAGE = """
        // Compact GLU storage is already guarded against overlap with the
        // active weights, input, routes and output. Start from the end so
        // neither the descriptors nor the id array can be overwritten.
        bool prepared = false;
        if (next_down && ne11 == 1 && op->src[0]->type == GGML_TYPE_IQ4_XS &&
            ggml_is_contiguous(op->src[1]) && ne00%256 == 0 &&
            ggml_nelements(op->src[1]) <= INT32_MAX) {
            const size_t room = ggml_nbytes(ctx->node(idx+2))/2;
            const size_t desc = ggml_metal_op_mul_mat_id_extra_tpe(op);
            const size_t ids_size = ggml_metal_op_mul_mat_id_extra_ids(op);
            const size_t bytes = ggml_nbytes(op->src[1])/2;
            if (desc <= room && ids_size <= room-desc && bytes <= room-desc-ids_size &&
                (room*2 - bytes)%16 == 0 && bytes > 0 && bytes%256 == 0) {
                const char * name = "kernel_mp_stage";
                auto cast = ggml_metal_library_get_pipeline(lib, name);
                if (!cast.pipeline) cast = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
                ggml_metal_encoder_set_pipeline(enc, cast);
                ggml_metal_encoder_set_buffer(enc, bid_src1, 0);
                bid_src1 = bid_dst;
                bid_src1.offs += room*2 - bytes;
                ggml_metal_encoder_set_buffer(enc, bid_src1, 1);
                ggml_metal_encoder_dispatch_threadgroups(enc, bytes/256, 1, 1, 32, 1, 1);
                prepared = true;
            }
        }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_long_gate.patch_sources(raw, "longGateLaunch")
    if mode == "control":
        return src
    host = src[HOST]
    anchor = 'const char * name = next_down ? "kernel_mp_compact_glu" :'
    barrier = host.rindex("        // this barrier is always needed", 0, host.index(anchor))
    src[HOST] = replace_once(host[:barrier]+STAGE+host[barrier:], anchor,
        'const char * name = prepared ? "kernel_mp_compact_prepared" : next_down ? "kernel_mp_compact_glu" :')
    s = src[MATMUL]
    a = s.index("kernel void kernel_mp_compact_glu(")
    b = s.index("\n}", a)+2
    if "kernel void kernel_mp_stage(" in s:
        raise ValueError("Stage already present")
    branch = replace_once(s[a:b], "kernel_mp_compact_glu", "kernel_mp_compact_prepared")
    branch = replace_once(branch, "const device float * act[2]", "const device half * act[2]")
    branch = replace_once(branch, "(const device float *)(src1 + (entry/args.ne20)*args.nb12 + slot*args.nb11)",
                          "(const device half *)src1 + ((entry/args.ne20)*args.nb12 + slot*args.nb11)/sizeof(float)")
    if branch.count("const device float2x4") != 2:
        raise ValueError("Unexpected GLU layout")
    src[MATMUL] = s[:b]+CAST+branch.replace("const device float2x4", "const device half2x4")+s[b:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

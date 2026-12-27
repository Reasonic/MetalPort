"""Batch the missing-route check in the compact down projection."""
from . import build_long_gate
from .build_short_q6 import HASHES
from .build_prefill import HOST
from .build_moe import build_variants, replace_once

MODES = ("control", "proofRouteHoles")
FILE = "kernels/mul_mm.metal"
CHECK = """
kernel void kernel_mp_route_holes(
        constant ggml_metal_kargs_mul_mm_id_zero & args,
        device const char * ids,
        device char * dst,
        constant uint2 & shape,
        uint row [[thread_position_in_grid]]) {
    const uint token = row / shape.x;
    if (token >= shape.y) return;
    const uint slot = row % shape.x;
    const int id = ((device const int *)(ids + ulong(token)*args.nb21))[slot];
    if (id != -1) return;
    device float * target = (device float *)(dst + ulong(slot)*args.nb1 + ulong(token)*args.nb2);
    // A single owner for each missing slot. Live slots never touch the output.
    for (int i = 0; i < args.ne0; ++i) target[i] = 0.0f;
}

"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_long_gate.patch_sources(raw, "longGateLaunch")
    if mode == "control":
        return src
    marker = "kernel void kernel_mul_mm_id_zero("
    src[FILE] = replace_once(src[FILE], marker, CHECK + marker)
    host = src[HOST]
    stop = host.index('const char * name = "kernel_mp_compact_down";')
    start = host.rindex("const auto * zero = next_down ?", 0, stop)
    body = host[start:stop]
    body = replace_once(body, "auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);",
        """const char * symbol = "kernel_mp_route_holes";
            const bool batch = ne20 > 0 && ne21 >= 256 && ne20 <= 32 && ne21 <= INT32_MAX/32;
            auto pipeline = batch ? ggml_metal_library_get_pipeline(lib, symbol) :
                ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);
            if (batch && !pipeline.pipeline)
                pipeline = ggml_metal_library_compile_pipeline(lib, symbol, symbol, nullptr);""")
    call = "ggml_metal_encoder_dispatch_threadgroups(enc, ne20, ne21, 1, 32, 1, 1);"
    body = replace_once(body, call, """if (batch) {
                uint32_t shape[2] = {uint32_t(ne20), uint32_t(ne21)};
                ggml_metal_encoder_set_bytes(enc, shape, sizeof(shape), 3);
                ggml_metal_encoder_dispatch_threadgroups(enc, (ne20*ne21+31)/32, 1, 1, 32, 1, 1);
            } else {
                """ + call + """
            }""")
    src[HOST] = host[:start] + body + host[stop:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

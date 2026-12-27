"""Keep a complete RMS row in one SIMD group through the existing epilogue."""

from . import build_proof
from .build_fusion_v5 import NORM
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "rmsOnce")
KERNEL = "kernel void kernel_rms_norm_fuse_impl("
SIGNATURE = "        ushort3   ntg[[threads_per_threadgroup]]) {"
WIDTH = "        ushort  groups[[simdgroups_per_threadgroup]],\n"
CLEAR = "    if (sgitg == 0) {"
CHECK = """    const bool single_row = groups == 1 && ntg.x == 32 && ntg.y == 1 && ntg.z == 1 &&
        args.ne00 == 128 && args.ne00_t == 32 && args.nef2[0] >= 256;
    if (!single_row && sgitg == 0) {"""
LOCAL = """    if (single_row) {
        const int i00 = tpitg.x;
        const T value = x[i00];
        float sumf = 0.0f;
        sumf += dot(value, value);
        sumf = simd_sum(sumf);
        // Match the second, zero-padded reduction, including its lane order.
        sumf = tiisg == 0 ? sumf : 0.0f;
        sumf = simd_sum(sumf);
"""
TRACE = r"""    if (op->op == GGML_OP_RMS_NORM && nth == 32 && args.ne00 == 128 &&
        args.ne00_t == 32 && args.nef2[0] >= 256 && std::getenv("MP_TRACE_VERIFY")) {
        std::fprintf(stderr, "MP_RMS_ONCE %d %d %d %d %d\n",
                     ne01, ne02, ne03, n_fuse, int(fused_norm_scale));
    }
"""


def fast_path(kernel):
    # Reuse the original normalization, stride and SCALE/MUL/ADD expressions.
    # Keep the general multi-group loop intact for every other geometry.
    start = kernel.index("    const float mean  = sumf/args.ne00;")
    loop = kernel.index("    for (int i00 = tpitg.x;", start)
    calculate = kernel[start:loop]
    store = kernel[kernel.index("        if (F == 1)", loop) : kernel.rindex("\n    }")]
    if store.count("x[i00]") != 4 or "if (FC_norm_use_scale)" not in store:
        raise ValueError("Unexpected RMS epilogue")
    return (
        LOCAL
        + "".join(
            "    " + line if line.strip() else line
            for line in calculate.splitlines(True)
        )
        + store.replace("x[i00]", "value")
        + "\n        return;\n    }\n"
    )


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    shader = src[NORM]
    start = shader.index(KERNEL)
    end = shader.index("\n}", start)
    original = shader[start:end]
    kernel = replace_once(original, SIGNATURE, WIDTH + SIGNATURE)
    kernel = replace_once(kernel, CLEAR, CHECK)
    marker = "    float sumf = 0.0f;"
    kernel = replace_once(kernel, marker, fast_path(original) + marker)
    src[NORM] = shader[:start] + kernel + shader[end:]

    host = src[HOST]
    start = host.index("int ggml_metal_op_norm(ggml_metal_op_t ctx, int idx) {")
    end = host.index("\n}", start)
    dispatch = "    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);"
    src[HOST] = (
        host[:start]
        + replace_once(host[start:end], dispatch, TRACE + dispatch)
        + host[end:]
    )
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

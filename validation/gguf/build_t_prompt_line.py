"""Diagnosis only: when each command buffer was encoded and when the GPU ran it. Prints MPLINE lines in seconds of one clock."""
from . import build_t_prompt_more as more
from .build_moe import build_variants, replace_once

CONTEXT = "ggml-metal-context.m"
HASHES = more.HASHES
ARMS = {"lineBase": "moreBase", "lineAll": "moreAll"}
MODES = tuple(ARMS)


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = {**raw, **more.patch_sources(raw, ARMS[mode])}
    text = src[CONTEXT]
    text = replace_once(text, "                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,\n",
                        "                const double mp_began = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;\n                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,\n")
    text = replace_once(text, "                [cmd_buf commit];\n\n                // checked and released by ggml_metal_synchronize\n", """                const double mp_ended = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;
                const int mp_first = i0, mp_last = i1;
                [cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                    fprintf(stderr, "MPLINE %d %d %.7f %.7f %.7f %.7f\\n", mp_first, mp_last, mp_began, mp_ended, cb.GPUStartTime, cb.GPUEndTime);
                }];
                [cmd_buf commit];

                // checked and released by ggml_metal_synchronize
""")
    text = "#include <time.h>\n" + text
    src[CONTEXT] = text
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)

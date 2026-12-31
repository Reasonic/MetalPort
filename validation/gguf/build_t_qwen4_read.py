"""Reading Qwen4 prompts faster in fast mode, for Macs without a GPU matrix unit. On top of build_t_m2_together.

1. steps(): exact mode's kernels for the gated delta net, the sparse attention and its index (build_t_exact_prompt). Fast mode was built before
   them and read Qwen4 4% slower than exact mode for that reason. Same rounded operations as exact mode.
MP_M2_NO=DELTA,HEADS,INDEX turns them off one by one.
"""
from . import build_t_exact_prompt as exact
from .build_moe import replace_once
from .build_prefill import HOST

PART = """// Parts of build_t_qwen4_read. MP_M2_NO=NAME turns one off. A chip with a matrix unit has other kernels for them.
static bool mp_read_part(ggml_metal_op_t ctx, const char * name) {
    static const char * off = std::getenv("MP_M2_NO");
    return !ggml_metal_device_get_props(ctx->dev)->has_tensor && (!off || !std::strstr(off, name));
}
"""
SWITCHES = {"HEADS": "        if (mp_packed && has_mask && nsg == 4 && nwg == 1 && cfg.NE == 1) {\n            auto fast = mp_late_pipeline(ctx, \"kernel_mp_exact_attention\");",
            "DELTA": "    if (ne20 == 128 && ne22 >= 1024 && ",
            "INDEX": "    if (q->ne[1] == 4 && k->type == GGML_TYPE_F32 && q->nb[1] % 16 == 0"}


def steps(src):
    src = exact.apply(src, ("attention", "delta", "index"))
    host = src[HOST]
    for name, mark in SWITCHES.items():
        host = replace_once(host, mark, mark.replace("if (", f'if (mp_read_part(ctx, "{name}") && ', 1))
    mark = "#include <cstring>\nstatic bool mp_m2_part("
    host = replace_once(host, "struct ggml_metal_op {\n", "static bool mp_read_part(ggml_metal_op_t ctx, const char * name);\nstruct ggml_metal_op {\n")
    mark = "static int mp_m2_encode_part(ggml_metal_op_t ctx, int idx, int part, mp_m2_state & state) {"
    host = replace_once(host, mark, PART + mark)
    return {**src, HOST: host}


def apply(src):
    return steps(src)

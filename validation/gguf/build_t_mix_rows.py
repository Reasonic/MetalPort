"""The mixing weights of Qwen4's four streams for checks of 5 to 8 rows: kernel_mp_few_mix4 with more columns, so the weights are read once for all rows.

Before, 4 rows had that kernel, and 5 to 8 rows read the weights again for every row. Same order of sums, so the same bits. For both modes.
"""
from . import build_t_prompt_few as few
from .build_moe import replace_once
from .build_prefill import HOST
from .build_t_qwen4_check import MATVEC

ROWS = (5, 6, 7, 8)
RUN = """    if (out->ne[1] >= 5 && out->ne[1] <= 8 && w->ne[1] % 2 == 0) {
        ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(out->ne[1]*2*N_SG_Q8_0*sizeof(float), 16), 0);
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, ("kernel_mp_few_mix" + std::to_string(out->ne[1])).c_str()));
        ggml_metal_encoder_dispatch_threadgroups(enc, args.ne01/2, 1, 1, 32, N_SG_Q8_0, 1);
    } else
"""


def shader():
    """The 4-row kernel as a template, and one kernel for each number of rows."""
    text = few.MIX4_SHADER
    start = text.index("kernel void kernel_mp_few_mix4(")
    body = replace_once(text[start:], "kernel void kernel_mp_few_mix4(", "template<short M>\nkernel void kernel_mp_few_mix_rows(")
    body = replace_once(body, "float sumf[4][NR0]", "float sumf[M][NR0]")
    if body.count("c < 4;") != 3:
        raise ValueError("kernel_mp_few_mix4 changed")
    body = body.replace("c < 4;", "c < M;")
    return ("\n// kernel_mp_few_mix4 for 5 to 8 tokens.\n" + body + "\ntypedef decltype(kernel_mp_few_mix_rows<8>) mp_few_mix_rows_t;\n"
            + "".join(f'template [[host_name("kernel_mp_few_mix{m}")]] kernel mp_few_mix_rows_t kernel_mp_few_mix_rows<{m}>;\n' for m in ROWS))


def apply(src):
    return {**src, HOST: replace_once(src[HOST], few.MIX4_RUN, RUN + few.MIX4_RUN), MATVEC: src[MATVEC] + shader()}

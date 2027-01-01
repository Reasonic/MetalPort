"""The mixing weights of Qwen4's four streams for checks of 5 to 8 rows: kernel_mp_few_mix4 with more columns, or twice side by side, so the weights are
read once or twice instead of once for every row.

Same order of sums, so the same bits. For both modes. MP_M2_NO=STREAMMIX turns it off.

Measured in real checks of two texts, every row bit-equal with and without it, in fast and exact mode (build t-join-draft-11, slices off):
M4 Max, fast mode, 5 / 6 / 7 / 8 rows: 20.8 / 22.3 / 24.4 / 26.2 -> 20.6 / 22.1 / 24.1 / 26.0 ms (second of two rounds). M5, 8 rows: 51.2 -> 49.5 ms.
"""
from . import build_t_prompt_few as few
from .build_moe import replace_once
from .build_prefill import HOST
from .build_t_qwen4_check import MATVEC

ROWS = (3, 5, 6)
RUN = """    static const bool mp_mix_rows = [] { const char * no = std::getenv("MP_M2_NO"); return !no || !std::strstr(no, "STREAMMIX"); }();
    if (mp_mix_rows && out->ne[1] >= 5 && out->ne[1] <= 8 && w->ne[1] % 2 == 0) {
        // 5 or 6 rows at once, 7 or 8 in two parts side by side
        for (int from = 0, rows = int(out->ne[1]); from < rows; from += 4) {
            const int part = rows < 7 ? rows : std::min(4, rows - from);
            auto input = ggml_metal_get_buffer_id(x), tail = ggml_metal_get_buffer_id(scale), active = ggml_metal_get_buffer_id(out);
            input.offs += from*args.nb11; tail.offs += size_t(from)*args.ne0*sizeof(float); active.offs += size_t(from)*first*sizeof(float);
            ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, ("kernel_mp_few_mix" + std::to_string(part)).c_str()));
            ggml_metal_encoder_set_buffer(enc, input, 2);
            ggml_metal_encoder_set_buffer(enc, tail, 3);
            ggml_metal_encoder_set_buffer(enc, active, 4);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, 256, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, args.ne01/2, 1, 1, 32, N_SG_Q8_0, 1);
            if (part > 4) break;
        }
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
    return ("\n// kernel_mp_few_mix4 for 3, 5 and 6 tokens.\n" + body + "\ntypedef decltype(kernel_mp_few_mix_rows<6>) mp_few_mix_rows_t;\n"
            + "".join(f'template [[host_name("kernel_mp_few_mix{m}")]] kernel mp_few_mix_rows_t kernel_mp_few_mix_rows<{m}>;\n' for m in ROWS))


def include(host):
    for name in ("cstdlib", "cstring", "string"):
        host = (f"#include <{name}>\n" if f"#include <{name}>" not in host else "") + host
    return host


def apply(src):
    return {**src, HOST: include(replace_once(src[HOST], few.MIX4_RUN, RUN + few.MIX4_RUN)), MATVEC: src[MATVEC] + shader()}

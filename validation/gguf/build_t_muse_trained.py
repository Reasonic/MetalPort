"""Muse Glimmer with the input rounding that its INT4 file was trained with. NOT bit-exact, fast mode only.

Meta's recipe for the file: weights of 4 bits with one scale and offset for 256 values, inputs as INT8 with one scale per token.
Both builds round inputs like that and differ in the weights. They are on top of fastTileChain:

  museToken   museWideWalk with one input scale per token instead of one for every 256 columns. Weights keep their exact
              values, so this is the recipe itself.
  museFlat    the flat kernels of build_t_muse_flat without its list of large inputs. Weights are rounded once more, to one
              INT8 scale per row, which is not part of the recipe.

Comparing the two on whole answers tells which rounding costs what. museFlat1 has the arithmetic of museFlat, but it still
looks for large inputs, so its speed is not that of the flat kernels.
"Audit" at the end adds one MPTRACE MUSE line for each product that uses the new path.
"""
from . import build_t_muse as muse
from . import build_t_muse_flat as flat
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

BASES = "museToken", "museFlat"
MODES = tuple(name + end for end in ("", "Audit") for name in BASES)
HASHES = muse.HASHES

LOOP = "    for (int b = 0; b < blocks; ++b, x += 256, out += 128) {\n"
WHOLE = """    // One scale for the whole token.
    float2 most = 0;
    for (int g = 0; g < 4*blocks; ++g) most = max(most, abs(float2(x[64*g + lane], x[64*g + 32 + lane])));
    const float whole = simd_max(max(most.x, most.y));
"""
LIMIT = "const float limit = simd_max(max(top.x, top.y));"

PLAN = "struct mp_muse_plan { size_t inputs, steps, scales, total; };\n"
AREAS = """    plan.steps = plan.inputs + GGML_PAD(size_t(ggml_nelements(x)), 256);
    plan.scales = plan.steps + GGML_PAD(size_t(x->ne[1])*sizeof(float), 256);
    plan.total = plan.scales + size_t(w->ne[1])*sizeof(float);
"""


def cut(text, start, end):
    """text without the part from start up to end, which must both be there once."""
    if text.count(start) != 1 or text.count(end) < 1:
        raise ValueError(start)
    first = text.index(start)
    return text[:first] + text[text.index(end, first):]


def host_code(audit):
    """The host side of museFlat8 without the list."""
    code = replace_once(muse.HOST_CODE, "struct mp_muse_plan { size_t inputs, steps, total; };\n", PLAN)
    first, last = code.index("    plan.steps = "), code.index("    return true;\n}\nstatic size_t mp_muse_extra")
    encode = replace_once(flat.ENCODE, "kernel_mp_spike_inputs", "kernel_mp_flat_inputs_1")
    encode = replace_once(encode, "kernel_mp_spike_matmul", "kernel_mp_flat_matmul_1")
    encode = replace_once(encode, '\n         list = mp_late_pipeline(ctx, "kernel_mp_spike_list"), matmul', "\n         matmul")
    encode = replace_once(encode, " || !list.pipeline", "")
    encode = cut(encode, "    start(list, ", "    start(matmul, ")
    encode = replace_once(encode, ", at(plan.starts), at(plan.list)});", "});")
    encode = replace_once(encode, "@LIMIT@", "0")
    code = code[:first] + AREAS + code[last:code.index("static bool mp_muse_encode(")] + encode
    return code.replace("@TRACE@", r'std::fprintf(stderr, "MPTRACE MUSE %d %d %d\n", dims[0], dims[1], dims[2]);' if audit else "")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = mode.endswith("Audit")
    if mode.startswith("museToken"):
        src = muse.patch_sources(raw, "museWide" + "Audit"*audit)
        src = muse.walk_wide(src)
        src[MATMUL] = replace_once(replace_once(src[MATMUL], LOOP, WHOLE + LOOP), LIMIT, "const float limit = whole;")
        return src
    src = flat.flat(muse.repair(muse.release.patch_sources(raw, "fastTileChain")))
    host = replace_once(src[HOST], muse.EXTRA_HEAD, host_code(audit) + muse.EXTRA_HEAD)
    host = replace_once(host, muse.EXTRA_BODY, muse.EXTRA_BODY.replace(" : 0;", " : mp_muse_extra(op);"))
    host = replace_once(host, muse.CALL, "    if (mp_muse_encode(ctx, op)) return 1;\n" + muse.CALL)
    src[HOST] = "#include <atomic>\n#include <initializer_list>\n#include <map>\n#include <mutex>\n#include <thread>\n#include <vector>\n" + host
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
